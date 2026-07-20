"""
Parses `recode` / `rename` / `replace` / plain-copy `gen` statements out of a
compat_censoXX.ado harmonization file and follows the resulting chains of
variable transformations, starting from a set of raw census variables.

Each raw variable begins as a "dict" node (referencing a variable defined in
a dictionaries/{year}_dictionary.py file, e.g. v209_1). Every later stage a
value passes through - via `recode ..., gen(new)`, a real Stata `rename`, or
a bare `gen new = old` copy - becomes either a "harmonized" node (referencing
a variable defined in harmonized_dictionary.py, e.g. cond_ocup_1, when that
file has a matching entry) or, when it doesn't, a "plain" node (e.g.
'cond_ocup.1', a bare string with no descriptive text). Values recoded to
Stata missing (.) are represented with "." as the value component (e.g.
'cond_ocup..' matching the existing hand-written test.py convention).

In-place recodes (no rename, no gen()/g() option) update a variable's current
value map without introducing a new node - only a rename/gen/copy hop
produces a graph edge. This composes multiple sequential in-place recodes on
the same variable into a single edge into whatever comes next.

Two extra "hub" layers are added on top of the chain-following result (see
_raw_hub_edges/_harmonized_hub_edges): a raw-variable hub (e.g. "v198") at
the start of the graph, with an edge to every one of its own values (even
variables the .ado never touches at all); and a harmonized-variable hub
(e.g. "cond_ocup") at the end, with an edge FROM every one of its values
actually used in this .ado - but only for variables that do appear here,
since harmonized_dictionary.py is shared across all years and an "always
present" hub would mix in empty hubs for variables that only exist in
other years.

Um terceiro tipo de nó, "undocumented", cobre variáveis brutas referenciadas
por um `rename`/`recode`/`gen` cópia simples que não existem no dicionário do
ano (uma lacuna da biblioteca `dzai`/CensusBR, não um bug do `.ado`) - em vez
de desaparecerem em silêncio, viram um nó só com o nome da variável (sem
valores individuais, já que o domínio real é desconhecido). Se depois, na
mesma cadeia, um `recode` com regras explícitas operar sobre essa variável,
os valores de DESTINO das regras já são conhecidos (mesmo sem saber a origem)
e viram nós de verdade - a partir daí a cadeia recupera precisão total. Ver
node_tag() e link() para os detalhes.

This module only does the parsing/analysis - it never writes a graph script
or a notes report itself. Those are separate, independent scripts
(generate_graph.py and parser_notes.py) that both call build_chains() and
each only write their own artifact.

Usage:
    python stata_parser.py <ano> <caminho_do_dicionario> <caminho_do_ado> <caminho_do_load_censo> <caminho_do_harmonized_dictionary> <caminho_de_saida.json>

Todos os seis argumentos são obrigatórios - este script nunca tenta
descobrir sozinho qual ano, dicionário, .ado, load_censo.ado ou dicionário
harmonizado usar.
"""

import itertools
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import generate_dictionary

# Um "Tag" identifica um nó do grafo de duas formas possíveis:
#   ("dict", "v209_1")   -> nó que referencia uma variável de um dicionário
#                           por ano (ex: v209_1 = '1980.v209.1\n...')
#   ("plain", "cond_ocup.1") -> nó "solto", representado por uma string
#                           literal, usado para variáveis harmonizadas que
#                           não têm texto descritivo próprio no dicionário.
Tag = tuple[str, str]  # ("dict", "v209_1") ou ("plain", "cond_ocup.1")
# Uma "Edge" (aresta) do grafo é simplesmente um par (origem, destino), cada
# lado sendo um Tag como definido acima.
Edge = tuple[Tag, Tag]

# Expressão regular que encontra qualquer trecho entre parênteses SEM
# parênteses aninhados dentro - usada para extrair cada "regra" de um
# comando `recode`, como "(3=2)" ou "(5 7 = 2)".
_RULE_RE = re.compile(r"\(([^()]*)\)")
# Expressão regular que encontra a opção `g(nome)`, `gen(nome)` ou
# `generate(nome)` dentro da parte de opções de um `recode` (o trecho depois
# da vírgula), capturando o nome da nova variável criada.
_GEN_OPTION_RE = re.compile(r"\bg(?:en|enerate)?\(\s*(\w+)\s*\)")
# Expressão regular que reconhece uma linha inteira do tipo
# "gen novavar = variavelantiga" (uma cópia simples, sem condição nem
# expressão aritmética) - âncoras ^ e $ garantem que a linha inteira precisa
# bater com este padrão, e não apenas um trecho dela. O Stata aceita "g" como
# abreviação válida de "generate" (mesma lógica já usada em _GEN_OPTION_RE
# logo acima, replicada aqui: "g(?:en|enerate)?" aceita "g", "gen" ou
# "generate").
_GEN_COPY_RE = re.compile(r"^g(?:en|enerate)?\s+(\w+)\s*=\s*(\w+)\s*$")
# Expressão regular que reconhece uma linha inteira do tipo "gen VAR = ALVO
# if COND" - uma variável nova criada com um valor CONSTANTE (ou um
# deslocamento aritmético simples, ver _parse_target_spec), condicionado a
# uma expressão sobre outra(s) variável(is) (ex: "gen medidor_el = 1 if
# v217 == 2", "gen hrs_oc_habB = v048 - 4 if (v048>=5 & v048<=8)"). Isso é,
# na prática, um "recode manual" espalhado em várias linhas de
# gen/replace - ver _parse_condition/apply_condition_rule. O grupo do alvo
# é propositalmente amplo (".+?", não-guloso) - _parse_target_spec decide
# depois se o texto capturado é algo que sabemos resolver.
_GEN_IF_RE = re.compile(r"^g(?:en|enerate)?\s+(\w+)\s*=\s*(.+?)\s+if\s+(.+)$")
# Expressão regular que reconhece um alvo em forma de deslocamento
# aritmético simples, ex: "v048 - 4" ou "v031 + 1" - usada por
# _parse_target_spec para reconhecer o Sub-caso A do Padrão Novo #3
# (PARSER_IMPROVEMENT_PLAN.md): o valor atribuído não é uma constante fixa,
# é "outra variável rastreada, mais ou menos uma quantidade fixa".
_TARGET_SHIFT_RE = re.compile(r"^(\w+)\s*([+-])\s*(\d+)$")
# Expressão regular que reconhece uma linha inteira "egen VAR =
# rowtotal(A B ...)" - soma linha-a-linha de várias variáveis (Sub-caso B
# do Padrão Novo #3), sem nenhuma condição "if" (é sempre calculada, para
# toda combinação de valores das variáveis somadas).
_EGEN_ROWTOTAL_RE = re.compile(r"^egen\s+(\w+)\s*=\s*rowtotal\(([^)]*)\)\s*$")
# Expressão regular que reconhece uma linha "by ... : gen/egen VAR = ..."
# ou "bys ... : ..." / "bysort ... : ..." - qualquer geração de variável
# dependente da ordem/composição das linhas dentro de um grupo (ex: um
# índice sequencial via sum(), ou um total por grupo via total()) - Sub-
# caso C do Padrão Novo #3: não dá para calcular isso estaticamente (não
# temos os microdados de verdade, só o texto do .ado), então essas
# variáveis viram um nó "unsupported" em vez de silêncio. O nome da
# variável pode vir precedido de um tipo de armazenamento do Stata (ex:
# "gen int num_fam = ..."), por isso o grupo opcional "(?:\w+\s+)?".
_BY_GEN_RE = re.compile(r"^(?:by|bys|bysort)\b.*?:\s*e?gen\s+(?:\w+\s+)?(\w+)\s*=")
# Expressão regular que reconhece uma linha "replace VAR = VAR + N" ou
# "replace VAR = VAR - N" (um deslocamento constante, sem condição "if").
_REPLACE_SHIFT_RE = re.compile(r"^replace\s+(\w+)\s*=\s*(\w+)\s*([+-])\s*(\d+)\s*$")
# Expressão regular que reconhece uma linha "replace VAR = <expressão> if
# <condição>" genérica, separando a variável, a expressão atribuída e a
# condição em três grupos capturados.
_REPLACE_COND_RE = re.compile(r"^replace\s+(\w+)\s*=\s*(.+?)\s+if\s+(.+)$")
# Expressão regular que testa se um texto é uma constante simples: um
# número inteiro (positivo ou negativo) ou o símbolo "." (código Stata para
# valor ausente/missing).
_CONST_RE = re.compile(r"^-?\d+$|^\.$")
# Expressão regular que encontra qualquer identificador Stata (nome de
# variável): uma letra ou "_" seguida de letras, números ou "_".
_IDENTIFIER_RE = re.compile(r"[A-Za-z_]\w*")
# Expressão regular que encontra um rótulo de valor entre aspas duplas no
# FINAL de uma string, ex: ` "sim"` em `1 "sim"` - sintaxe opcional do
# Stata que permite dar um rótulo textual ao valor de destino de uma regra
# de `recode` (ex: "(1 2=1 "sim") (3 4=0 "nao")"). Esse rótulo não faz
# parte do valor em si e precisa ser removido antes de comparar/normalizar
# o valor de destino, senão o valor "vaza" como "1 \"sim\"" em vez de "1".
_VALUE_LABEL_RE = re.compile(r'\s*"[^"]*"\s*$')


def _normalize_value(value: str) -> str:
    # O Stata trata valores como números de verdade, não texto: "01" e "1"
    # são exatamente o MESMO valor para fins de recode/rename/replace,
    # mesmo que o rótulo do dicionário mostre "01" com zero à esquerda
    # (comum em variáveis de dois dígitos, como código de série/curso).
    # Sem essa normalização, um valor bruto como "01" nunca bateria com
    # uma regra escrita como "(1=...)" (comparação seria só de texto:
    # "01" != "1"), e o valor vazaria sem ser recodificado, criando um nó
    # como "var.01" que não existe nem no .ado nem em
    # harmonized_dictionary.py (que usa sempre a forma sem zeros).
    # "." (ausente/missing) e qualquer coisa não puramente numérica (ex:
    # "else") ficam inalteradas.
    sign = ""
    digits = value
    if digits.startswith("-"):
        sign, digits = "-", digits[1:]
    if digits.isdigit():
        return sign + str(int(digits))
    return value


# Um "alvo" (o lado direito de um "gen VAR = ALVO if COND"/"replace VAR =
# ALVO if COND") pode ser:
#   ("const", "1")           -> um valor constante fixo
#   ("shift", "v048", -4)    -> outra variável rastreada, mais/menos uma
#                                quantidade fixa (Sub-caso A do Padrão Novo
#                                #3 - ex: "v048 - 4")
TargetSpec = tuple


def _parse_target_spec(target_text: str) -> Optional[TargetSpec]:
    # Interpreta o texto do alvo de um gen/replace-if, devolvendo um
    # TargetSpec reconhecido, ou None se o texto não bate com nenhum dos
    # formatos que este parser sabe resolver (ex: uma expressão aritmética
    # mais complexa, ou uma referência a uma variável sem deslocamento).
    text = target_text.strip()
    if _CONST_RE.match(text):
        return ("const", _normalize_value(text))
    m = _TARGET_SHIFT_RE.match(text)
    if m:
        base_var, sign, amount = m.groups()
        delta = int(amount) if sign == "+" else -int(amount)
        return ("shift", base_var, delta)
    return None


# --- Parser/avaliador de condições booleanas (usado pelo padrão "gen VAR =
# CONST if COND" / "replace VAR = CONST if COND", ver apply_condition_rule
# em build_chains) ---
#
# Uma condição vira uma árvore de tuplas aninhadas:
#   ("and", esquerda, direita)
#   ("or", esquerda, direita)
#   ("cmp", nome_da_variavel, operador, valor)
# onde "esquerda"/"direita" são, recursivamente, o mesmo tipo de tupla.
CondNode = tuple  # ("and"|"or", CondNode, CondNode) ou ("cmp", str, str, str)

# Tokens reconhecidos dentro de uma condição: parênteses, "&"/"|", os
# operadores de comparação (mais longos primeiro, para "<=" não ser
# confundido com "<" seguido de "="), números (com sinal opcional), "." e
# identificadores. re.findall aplica as alternativas na ordem escrita.
_COND_TOKEN_RE = re.compile(r"\(|\)|&|\||==|~=|!=|<=|>=|<|>|-?\d+|\.|[A-Za-z_]\w*")


class _CondParseError(Exception):
    """Levantado quando uma condição não bate com a gramática suportada
    (&, |, parênteses, comparações simples VAR OP VALOR) - quem chama trata
    isso como "não dá para resolver esta linha com segurança"."""


def _parse_condition(cond: str) -> CondNode:
    # Parser recursivo-descendente simples, com a precedência usual (& mais
    # forte que |), sobre a lista de tokens da condição inteira.
    tokens = _COND_TOKEN_RE.findall(cond)
    pos = [0]

    def peek() -> Optional[str]:
        return tokens[pos[0]] if pos[0] < len(tokens) else None

    def advance() -> str:
        tok = tokens[pos[0]]
        pos[0] += 1
        return tok

    def parse_or() -> CondNode:
        node = parse_and()
        while peek() == "|":
            advance()
            node = ("or", node, parse_and())
        return node

    def parse_and() -> CondNode:
        node = parse_atom()
        while peek() == "&":
            advance()
            node = ("and", node, parse_atom())
        return node

    def parse_atom() -> CondNode:
        if peek() == "(":
            advance()
            node = parse_or()
            if peek() != ")":
                raise _CondParseError(f"esperava ')' em {cond!r}")
            advance()
            return node
        return parse_comparison()

    def parse_comparison() -> CondNode:
        var = advance()
        if not _IDENTIFIER_RE.fullmatch(var):
            raise _CondParseError(f"esperava um identificador em {cond!r}, achei {var!r}")
        op = advance()
        if op not in ("==", "~=", "!=", "<=", ">=", "<", ">"):
            raise _CondParseError(f"operador de comparação inesperado {op!r} em {cond!r}")
        value = advance()
        return ("cmp", var, op, _normalize_value(value))

    if not tokens:
        raise _CondParseError(f"condição vazia: {cond!r}")
    tree = parse_or()
    if pos[0] != len(tokens):
        raise _CondParseError(f"sobrou texto não reconhecido em {cond!r}")
    return tree


def _cond_vars(node: CondNode) -> set[str]:
    # Devolve o conjunto de nomes de variável referenciados em qualquer
    # ponto da árvore da condição (percorrendo and/or recursivamente).
    if node[0] in ("and", "or"):
        return _cond_vars(node[1]) | _cond_vars(node[2])
    return {node[1]}  # ("cmp", var, op, value)


def _cond_eval(node: CondNode, assignment: dict[str, str]) -> bool:
    # Avalia a árvore da condição para uma atribuição concreta de valores
    # (uma combinação específica do produto cartesiano dos domínios das
    # variáveis envolvidas - ver apply_condition_rule).
    if node[0] == "and":
        return _cond_eval(node[1], assignment) and _cond_eval(node[2], assignment)
    if node[0] == "or":
        return _cond_eval(node[1], assignment) or _cond_eval(node[2], assignment)
    _, var, op, value = node
    cur = assignment[var]
    if cur == "." or value == ".":
        # "." (ausente) só faz sentido comparado por igualdade/diferença -
        # comparações de ordem (<, <=, >, >=) contra um valor ausente nunca
        # batem (não existe "menor que ausente").
        if op == "==":
            return cur == value
        if op in ("~=", "!="):
            return cur != value
        return False
    cur_n, value_n = int(cur), int(value)
    if op == "==":
        return cur_n == value_n
    if op in ("~=", "!="):
        return cur_n != value_n
    if op == "<":
        return cur_n < value_n
    if op == "<=":
        return cur_n <= value_n
    if op == ">":
        return cur_n > value_n
    return cur_n >= value_n  # op == ">="


@dataclass
class Note:
    """Representa uma anotação/achado sobre uma linha do .ado que o parser
    não conseguiu seguir com 100% de certeza - usada por parser_notes.py
    para gerar o arquivo PARSER_NOTES.md."""
    kind: str  # "excluded" (valor descartado) ou "caveat" (valor mantido, mas com ressalva)
    var: str  # nome da variável Stata afetada
    value: Optional[str]  # o valor específico (bruto ou atual) afetado, se for possível saber
    statement: str  # o texto original da linha do .ado que gerou esta nota
    reason: str  # explicação em texto do motivo da nota


def _strip_comment(line: str) -> str:
    # Remove comentários Stata de fim de linha, que começam com "//".
    # line.split("//", 1) divide a linha em, no máximo, duas partes na
    # primeira ocorrência de "//"; pegamos só a parte antes ([0]).
    # .rstrip() remove espaços em branco sobrando no final (que ficariam
    # entre o código e o "//" removido).
    return line.split("//", 1)[0].rstrip()


def _expand_side(tokens: list[str], domain: set[str]) -> set[str]:
    # Converte os "tokens" do lado esquerdo de uma regra de recode (ex:
    # ["5", "7"] ou ["5/7"] ou ["min/3"]) no conjunto real de valores que
    # eles representam, considerando o domínio (domain) de valores possíveis
    # atualmente existentes na variável.

    # Calcula a lista de valores numéricos do domínio, em ordem crescente,
    # ignorando o valor "." (que representa "ausente"/missing e não entra em
    # comparações de min/max).
    domain_ints = sorted(int(v) for v in domain if v != ".")
    # Conjunto que vai acumular todos os valores individuais representados
    # pelos tokens.
    values: set[str] = set()
    for tok in tokens:
        if "/" in tok:
            # Token é uma faixa, ex: "5/7" ou "min/3" ou "15/max".
            # Divide o token em limite inferior (lo) e superior (hi) na
            # primeira ocorrência de "/".
            lo, hi = tok.split("/", 1)
            # Se o limite inferior for a palavra especial "min", usa o menor
            # valor do domínio; caso contrário, converte o texto para inteiro.
            lo = domain_ints[0] if lo == "min" else int(lo)
            # Mesma lógica para o limite superior, mas com "max".
            hi = domain_ints[-1] if hi == "max" else int(hi)
            # Adiciona ao conjunto de valores todos os inteiros entre lo e hi
            # (incluindo os dois extremos), já convertidos de volta para
            # texto (pois todos os valores são representados como string
            # neste módulo).
            values.update(str(v) for v in range(lo, hi + 1))
        else:
            # Token é um valor único (ex: "5", ou "05" com zero à
            # esquerda) - normaliza antes de adicionar, para bater
            # corretamente com os valores (já normalizados) do domínio.
            values.add(_normalize_value(tok))
    return values


def _apply_rules(domain: set[str], rules: list[tuple[list[str], str]]) -> dict[str, str]:
    # Aplica a lista de regras de um `recode` (cada uma no formato
    # (lista_de_tokens_do_lado_esquerdo, valor_de_destino)) a cada valor
    # possível do domínio atual, devolvendo um dicionário
    # {valor_atual: valor_recodificado}.

    # Procura, dentre as regras, se existe uma regra "else" (catch-all, que
    # captura qualquer valor não coberto pelas outras regras). `next(...)`
    # devolve o primeiro valor de destino encontrado para lhs == ["else"],
    # ou None se não houver nenhuma regra "else".
    else_target = next((target for lhs, target in rules if lhs == ["else"]), None)
    # Dicionário de resultado: valor original -> valor após esta recodificação.
    resolved: dict[str, str] = {}
    # Percorre cada valor possível do domínio atual.
    for value in domain:
        # matched vai guardar o valor de destino encontrado para este valor,
        # ou None se nenhuma regra explícita bater.
        matched = None
        # Percorre as regras na ordem em que aparecem no comando `recode`.
        for lhs, target in rules:
            if lhs == ["else"]:
                # A regra "else" é tratada à parte (depois do loop), não
                # deve ser comparada normalmente aqui.
                continue
            # Expande o lado esquerdo desta regra (lista de tokens) no
            # conjunto de valores que ela cobre, e verifica se o valor atual
            # está nesse conjunto.
            if value in _expand_side(lhs, domain):
                matched = target
                # Para na primeira regra que bater (regras são avaliadas na
                # ordem declarada, como no Stata real).
                break
        if matched is None:
            # Nenhuma regra explícita bateu: se existir uma regra "else",
            # usa o destino dela; caso contrário, o valor permanece igual a
            # si mesmo (identidade) - é assim que o `recode` do Stata se
            # comporta por padrão para valores não mencionados.
            matched = else_target if else_target is not None else value
        resolved[value] = matched
    return resolved


def _split_at_top_level_comma(s: str) -> tuple[str, str]:
    # Divide a string `s` em duas partes na primeira vírgula que esteja
    # "no nível mais externo" (ou seja, fora de qualquer parênteses aberto).
    # Isso é necessário porque um comando `recode` pode ter opções como
    # ", copy g(cond_ocup_B)" no final, e essa vírgula não deve ser
    # confundida com vírgulas que porventura apareçam dentro das regras
    # entre parênteses (não é o caso aqui, mas a função é genérica).

    # `depth` conta quantos parênteses estão abertos no ponto atual da
    # varredura (0 = fora de qualquer parêntese).
    depth = 0
    for i, ch in enumerate(s):
        if ch == "(":
            depth += 1
        elif ch == ")":
            depth -= 1
        elif ch == "," and depth == 0:
            # Encontrou uma vírgula fora de parênteses: tudo antes dela é a
            # primeira parte, tudo depois (sem espaços nas pontas) é a
            # segunda parte.
            return s[:i], s[i + 1:].strip()
    # Não há vírgula de nível mais externo: devolve a string inteira como
    # primeira parte, e uma string vazia como segunda parte (sem opções).
    return s, ""


def _parse_recode(stripped: str) -> tuple[list[str], list[tuple[list[str], str]], str]:
    # Extrai, de uma linha `recode ...` já sem comentários e sem espaços nas
    # pontas, três informações: a lista de variáveis afetadas, a lista de
    # regras de recodificação, e o texto de opções (depois da vírgula, se
    # houver).

    # Remove a palavra "recode" do início da linha e os espaços seguintes,
    # sobrando só o restante do comando (variáveis + regras + opções).
    rest = stripped[len("recode"):].strip()
    # As opções (ex: ", copy g(newvar)") são introduzidas pela primeira
    # vírgula que esteja fora de qualquer parênteses de regra. Dividir aqui
    # primeiro evita que parênteses dentro das opções (como "g(cond_ocup_B)")
    # sejam confundidos com uma regra de recodificação.
    rules_part, options = _split_at_top_level_comma(rest)

    # Encontra todos os trechos entre parênteses na parte de regras (cada
    # um é uma regra individual, ex: "(3=2)").
    rule_matches = list(_RULE_RE.finditer(rules_part))
    # A lista de variáveis afetadas pelo `recode` é o texto ANTES do
    # primeiro parêntese de regra (ex: em "recode v212 v213 (99=.)", seria
    # "v212 v213"). Se não houver nenhuma regra (rule_matches vazio), o
    # texto inteiro é considerado a lista de variáveis (caso improvável,
    # mas evita erro).
    varlist_str = rules_part[: rule_matches[0].start()] if rule_matches else rules_part
    # Separa a lista de variáveis pelos espaços em branco, obtendo uma lista
    # de nomes individuais.
    varlist = varlist_str.split()

    # Lista de regras, cada uma no formato (lista_de_tokens_do_lado_esquerdo,
    # valor_de_destino).
    rules = []
    for m in rule_matches:
        # m.group(1) é o conteúdo dentro dos parênteses desta regra, ex:
        # "5 7 = 2". partition("=") divide em três partes na primeira
        # ocorrência de "=": antes, o próprio "=", e depois.
        lhs_str, _, target = m.group(1).partition("=")
        # Remove um eventual rótulo textual entre aspas no final do valor de
        # destino (ex: "1 \"sim\"" vira "1"), já que esse texto não faz
        # parte do valor em si - é só um rótulo Stata opcional.
        target_value = _VALUE_LABEL_RE.sub("", target.strip()).strip()
        # Separa o lado esquerdo pelos espaços (pode ter vários valores,
        # ex: ["5", "7"]), e guarda o valor de destino já sem espaços nas
        # pontas. _normalize_value remove zeros à esquerda (ex: "05" vira
        # "5"), já que o Stata compara/atribui valores como números, não
        # como texto.
        rules.append((lhs_str.split(), _normalize_value(target_value)))

    return varlist, rules, options


def _gen_target(options: str) -> Optional[str]:
    # Procura, dentro do texto de opções de um `recode` (ex:
    # "copy g(cond_ocup_B)"), a opção que cria uma nova variável
    # (g(...), gen(...) ou generate(...)), e devolve o nome dessa nova
    # variável. Se a opção não existir, devolve None.
    m = _GEN_OPTION_RE.search(options)
    return m.group(1) if m else None


# Expressão regular que encontra a abertura de um bloco "if `ano' ==
# {ano} {" (ou "else if `ano' == {ano} {") dentro de load_censo.ado - o
# programa inteiro é organizado como um único `if`/`else if` por ano,
# então cada ano usa só uma fatia do arquivo, não o arquivo inteiro.
_YEAR_BLOCK_RE = re.compile(r"if\s+`ano'\s*==\s*(\d+)\s*\{")


def _extract_year_block(load_censo_path: Path, year: int) -> list[str]:
    # Lê load_censo.ado inteiro e devolve só as linhas do bloco `if
    # \`ano' == {year} { ... }` correspondente (sem a linha de abertura
    # nem a de fechamento em si) - rastreando a profundidade de chaves
    # para encontrar o "}" que fecha exatamente esse bloco, do mesmo jeito
    # que _split_at_top_level_comma rastreia parênteses. Comentários "//"
    # são removidos de cada linha ANTES de contar chaves, para não confundir
    # uma chave dentro de um comentário com uma chave de verdade do código.
    # Devolve uma lista vazia se o ano não for encontrado no arquivo.
    lines = [_strip_comment(line) for line in load_censo_path.read_text(encoding="utf-8", errors="replace").splitlines()]

    start_idx = None
    for i, line in enumerate(lines):
        m = _YEAR_BLOCK_RE.search(line)
        if m and int(m.group(1)) == year:
            start_idx = i
            break
    if start_idx is None:
        return []

    block_lines: list[str] = []
    depth = 0
    for offset, line in enumerate(lines[start_idx:]):
        for ch in line:
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
        if offset > 0 and depth > 0:
            # Não inclui a própria linha de abertura "if ... {" (offset
            # == 0, só instrução Stata de controle de fluxo, sem
            # recode/rename/replace/gen a processar) nem a linha final que
            # só fecha o bloco (depth chega a 0 justamente nela).
            block_lines.append(line)
        if depth == 0:
            break
    return block_lines


def _handle_replace(
    stripped: str, value_map: dict[str, dict[str, str]], kind: dict[str, str], notes: list[Note]
) -> None:
    """Follows `replace VAR = ...` statements touching a tracked variable, to
    the extent that's possible from the statement's text alone:

    - `replace VAR = VAR + N` / `replace VAR = VAR - N` (no condition): a
      uniform shift, applied to every value of VAR.
    - `replace VAR = <expr> if (... VAR == K ...)`, where <expr> references
      another variable (so the result isn't a fixed constant): there's no
      single correct target value, so K is dropped from VAR's mapping
      entirely rather than left showing its old (definitely wrong) value.
    - Anything else referencing another variable (a condition that can't be
      evaluated from VAR's value alone, or an unconditional-looking VAR==K
      that can't be resolved to one constant): left unchanged and recorded as
      a caveat, since we can't tell which fraction of records are affected.
    """
    # Primeiro, tenta casar com o padrão mais simples: um deslocamento
    # constante sem condição, ex: "replace v031 = v031 - 1".
    shift_match = _REPLACE_SHIFT_RE.match(stripped)
    if shift_match:
        # Desempacota os 4 grupos capturados pela regex: a variável do lado
        # esquerdo, a variável referenciada do lado direito (deveria ser a
        # mesma), o sinal (+ ou -) e a quantidade do deslocamento.
        var, self_ref, sign, amount = shift_match.groups()
        # Só aplica o deslocamento se a variável do lado direito for
        # realmente a mesma do lado esquerdo (auto-referência, como em
        # "v031 = v031 - 1"), se essa variável estiver entre as que estamos
        # rastreando (value_map), e se ela não estiver no estado
        # "undocumented"/"unsupported" (sem domínio conhecido, nada a
        # deslocar).
        if var == self_ref and var in value_map and kind.get(var) not in ("undocumented", "unsupported"):
            # Calcula o delta (variação) a aplicar: positivo se o sinal for
            # "+", negativo se for "-".
            delta = int(amount) if sign == "+" else -int(amount)
            # Reconstrói o mapa de valores desta variável, somando `delta`
            # a cada valor atual (exceto ao valor "." - ausente/missing -
            # que permanece inalterado, já que não é um número).
            value_map[var] = {
                orig: (cur if cur == "." else str(int(cur) + delta))
                for orig, cur in value_map[var].items()
            }
        # Já tratamos esta linha (era um deslocamento); não há mais nada a
        # fazer com ela.
        return

    # Não era um deslocamento simples: tenta casar com o padrão geral
    # "replace VAR = <expressão> if <condição>".
    cond_match = _REPLACE_COND_RE.match(stripped)
    if not cond_match:
        # Não é nem deslocamento nem "replace ... if ...": ignora a linha
        # (não é um padrão que sabemos processar).
        return
    # Desempacota os três grupos: variável, expressão atribuída (lado
    # direito do "="), e texto da condição (depois do "if").
    var, rhs, cond = cond_match.groups()
    if var not in value_map or kind.get(var) in ("undocumented", "unsupported"):
        # A variável afetada não é uma das que estamos rastreando, ou está
        # no estado "undocumented"/"unsupported" (sem domínio conhecido -
        # um `replace` sozinho, sem as regras explícitas de um `recode`,
        # não revela nenhum valor novo, então não há nada a fazer aqui):
        # nada a fazer.
        return

    # Verifica se a expressão do lado direito é uma constante simples
    # (número inteiro ou "."), e não uma referência a outra variável ou uma
    # expressão mais complexa.
    rhs_is_constant = bool(_CONST_RE.match(rhs.strip()))
    # Procura, dentro da condição, todas as ocorrências de "VAR == K" (onde
    # VAR é exatamente o nome desta variável), capturando os valores K
    # comparados. `\b` garante que estamos comparando a palavra inteira (e
    # não, por exemplo, "v516" dentro de "v5160"). re.escape evita que
    # caracteres especiais no nome da variável quebrem a regex.
    # _normalize_value garante que valores como "08" batam com o "8" já
    # normalizado dentro de value_map (ver build_chains).
    self_eq_values = {
        _normalize_value(v) for v in re.findall(rf"\b{re.escape(var)}\s*==\s*(-?\d+|\.)", cond)
    }
    # Lista (ordenada) de todos os identificadores (nomes de variável) que
    # aparecem na condição, exceto a própria variável `var` - ou seja, as
    # variáveis "externas" das quais esta condição depende.
    external_vars = sorted(set(_IDENTIFIER_RE.findall(cond)) - {var})

    if not rhs_is_constant and self_eq_values:
        # Caso 1: o valor atribuído depende de outra variável (não é uma
        # constante fixa) E a condição faz referência a valores específicos
        # da própria variável (ex: "v516 == 8"). Como o resultado não é uma
        # constante única, não há uma resposta correta para descrever esse
        # valor - por isso, ao invés de manter um mapeamento identidade
        # (certamente errado), removemos esse valor do rastreamento por
        # completo.
        for k in self_eq_values:
            # Encontra todas as entradas do mapa de valores desta variável
            # cujo valor ATUAL seja igual a k (o valor bruto original que
            # está sendo comparado nesta condição).
            affected = [orig for orig, cur in value_map[var].items() if cur == k]
            for orig in affected:
                # Remove cada entrada afetada do dicionário de valores -
                # esse valor original deixa de ser rastreado a partir daqui.
                del value_map[var][orig]
            if affected:
                # Registra uma nota explicando por que este valor foi
                # excluído (só se realmente havia alguma entrada afetada).
                notes.append(Note(
                    "excluded", var, k, stripped,
                    f"target is '{rhs.strip()}' (not a fixed constant) - no single correct value, so this "
                    "raw value is dropped instead of kept as an incorrect identity mapping",
                ))
    elif external_vars:
        # Caso 2: a condição depende de alguma variável externa (que não
        # está sendo rastreada), mas não caiu no caso 1 acima (ou porque o
        # valor atribuído É uma constante, ou porque a condição não faz
        # referência explícita a um valor específico da própria variável).
        # Não temos como saber, sem essa variável externa, qual fração dos
        # registros é realmente afetada - então mantemos o valor como está
        # (sem alterar value_map) e apenas registramos uma ressalva.

        # Conjunto de valores atualmente presentes no mapa desta variável.
        current_values = set(value_map[var].values())
        # Filtra os valores K (encontrados via auto-referência "VAR == K")
        # para manter apenas os que ainda existem no mapa - ou seja, evita
        # registrar uma ressalva sobre um valor que já foi completamente
        # excluído por uma linha anterior (ex: as linhas de v516==8
        # dependentes de idade, depois que a primeira já excluiu o valor 8).
        still_present = [k for k in sorted(self_eq_values) if k in current_values]
        # Se não havia nenhuma auto-referência "VAR == K" na condição (ou
        # seja, self_eq_values está vazio - a condição só depende de
        # variáveis externas, sem mencionar VAR), registra uma única nota
        # genérica (valor = None, "afeta possivelmente qualquer valor
        # atual"). Caso contrário, registra uma nota para cada valor K ainda
        # presente.
        for k in (still_present if self_eq_values else [None]):
            notes.append(Note(
                "caveat", var, k, stripped,
                f"condition depends on external variable(s) {external_vars} the parser doesn't track - "
                "current value kept as-is, which may be wrong for the subset of records this statement affects",
            ))


def build_chains(
    ado_path: Path,
    year: int,
    dict_vars: dict[str, list[str]],
    harmonized_names: frozenset[str] = frozenset(),
    load_censo_path: Optional[Path] = None,
) -> tuple[list[Edge], list[str], list[str], list[str], list[str], set[str], list[Note]]:
    # Função principal de análise: lê o arquivo .ado linha por linha e
    # constrói a lista de arestas (edges) do grafo de harmonização, a lista
    # de nós "soltos" (plain_nodes) que precisam ser declarados no script
    # gerado, e a lista de notas/ressalvas encontradas durante a análise.
    #
    # `load_censo_path`, se informado, aponta pro load_censo.ado
    # compartilhado - o bloco de código específico deste `year` é extraído
    # (ver _extract_year_block) e varrido ANTES do `ado_path` principal,
    # alimentando o mesmo value_map/kind, para cobrir variáveis criadas
    # nesse pré-processamento comum (ex: "num_fam" em 1970) que o
    # `compat_censoXX.ado` do ano nunca recria sozinho. Diferente do
    # `ado_path` principal, essa pré-varredura NÃO cria nós
    # "undocumented" para variáveis desconhecidas (ver suppress_undocumented
    # em _scan_lines) - a maior parte do load_censo.ado é só renomeação de
    # nomes de coluna do arquivo bruto original pros códigos `vNNN`, sem
    # relação com o que este grafo rastreia, e criar um nó pra cada uma
    # inundaria o grafo com informação irrelevante.
    #
    # `year` só é usado para rotular os nós "undocumented" (ex:
    # "1991.v0317") - o resto da lógica não depende do ano.
    #
    # `harmonized_names` é o conjunto de nomes já definidos em
    # harmonized_dictionary.py (ex: {"cond_ocup_1", "cond_ocup_2", ...}).
    # Quando um nó harmonizado (var.valor) tem uma entrada correspondente
    # nesse conjunto, ele vira um nó do tipo "harmonized" (referência de
    # variável, igual aos nós "dict") em vez de um nó "plain" (string
    # solta) - só passando a existir texto descritivo para ele quando
    # harmonized_dictionary.py realmente o cobre. O padrão (conjunto vazio)
    # mantém o comportamento anterior: tudo vira "plain".

    # value_map guarda, para cada variável rastreada, um dicionário que
    # mapeia "valor original bruto" -> "valor atual" (à medida que a
    # variável passa por recodificações). No início, cada variável bruta
    # (uma das chaves de dict_vars) começa com um mapeamento de identidade:
    # cada valor mapeia para si mesmo.
    # A chave (orig) fica como está no dicionário bruto (ex: "01", para
    # bater com o nome real da variável Python, ex: "v0302_01"), mas o
    # valor (cur) já nasce normalizado (ex: "1"), porque é contra ele que
    # as regras de recode/replace (já normalizadas por _normalize_value)
    # vão ser comparadas daqui pra frente.
    value_map: dict[str, dict[str, str]] = {
        var: {v: _normalize_value(v) for v in values} for var, values in dict_vars.items()
    }
    # kind guarda, para cada variável rastreada, se ela ainda é uma variável
    # "dict" (uma das variáveis brutas originais, nunca renomeada) ou já
    # virou "plain" (um nome resultante de rename/gen/cópia). Isso decide
    # como o nó correspondente deve ser representado no grafo (ver
    # node_tag abaixo). No início, todas as variáveis rastreadas são "dict".
    kind: dict[str, str] = {var: "dict" for var in dict_vars}
    # Conjunto das variáveis criadas pelo padrão "gen VAR = CONST if COND"
    # (ver apply_condition_rule) - permite que uma linha "replace VAR =
    # CONST if COND" subsequente saiba que deve continuar contribuindo
    # regras para essa mesma construção, em vez de cair na lógica de
    # _handle_replace (que trata um padrão diferente: condições que
    # referenciam a PRÓPRIA variável, não outras).
    gen_if_vars: set[str] = set()
    # Lista de notas (achados) coletadas durante a análise, preenchida por
    # _handle_replace.
    notes: list[Note] = []

    # Lista de arestas (edges) do grafo final. A maioria é preenchida no
    # final da varredura, a partir de `pending` (ver abaixo) - mas as
    # arestas envolvendo uma variável "undocumented" são adicionadas aqui
    # diretamente, na hora, porque não dependem de nenhuma recodificação
    # futura (o nó "undocumented" é sempre o mesmo, não importa quando é
    # referenciado - ver node_tag/link).
    edges: list[Edge] = []
    # (from_tag, to_var, orig) - the "to" side is resolved lazily, once the whole
    # file has been scanned, so that any later in-place recodes applied directly
    # to `to_var` (with no further rename/gen) are reflected in the edge. The
    # "from" side is captured immediately: a rename retires the old name outright,
    # and a copy (`gen`/`, gen()`) snapshots the source's value at that moment,
    # exactly like Stata itself would.
    # `pending` acumula os "saltos" (hops) encontrados durante a varredura,
    # cada um como (tag_de_origem, nome_da_variavel_de_destino,
    # valor_original_bruto). O lado de destino só é resolvido no final
    # (depois do loop principal), para já refletir eventuais recodificações
    # posteriores aplicadas diretamente à variável de destino.
    pending: list[tuple[Tag, str, str]] = []
    # Lista (ordenada, sem repetição) dos nós "soltos" (plain) que precisam
    # ser declarados (G.add_node(...)) no script gerado - só os que NÃO
    # têm entrada correspondente em harmonized_dictionary.py.
    plain_nodes: list[str] = []
    # Lista (ordenada, sem repetição) dos nós harmonizados que TÊM entrada
    # em harmonized_dictionary.py - guardamos o nome da variável Python
    # (ex: "cond_ocup_1"), não o rótulo, já que esse nó vira uma referência
    # (como os nós "dict"), não uma string solta.
    harmonized_nodes: list[str] = []
    # Lista (ordenada, sem repetição) dos nós "undocumented" - variáveis
    # brutas referenciadas pelo .ado (via rename/recode/gen cópia) que não
    # existem no dicionário do ano (lacuna da biblioteca dzai/CensusBR).
    # Cada um é uma string solta no formato "{ano}.{variavel}" (sem valor
    # específico, já que o domínio real é desconhecido).
    undocumented_nodes: list[str] = []
    # Lista (ordenada, sem repetição) dos nós "unsupported" - variáveis
    # cuja construção depende da ordem/composição das linhas dentro de um
    # grupo (ex: "bys id_dom: gen num_fam = sum(...)") e por isso não dá
    # para calcular estaticamente, só a partir do texto do .ado (Sub-caso
    # C do Padrão Novo #3) - mesma ideia de "undocumented" (um nó único,
    # sem valores individuais), mas por um motivo diferente: aqui o dado
    # de origem existe, é a LÓGICA que não é representável neste grafo.
    unsupported_nodes: list[str] = []
    # Conjuntos auxiliares para verificar rapidamente se um nó já foi
    # adicionado a plain_nodes/harmonized_nodes/undocumented_nodes/
    # unsupported_nodes (evita duplicatas).
    seen_plain: set[str] = set()
    seen_harmonized: set[str] = set()
    seen_undocumented: set[str] = set()
    seen_unsupported: set[str] = set()

    def node_tag(var: str, var_kind: str, orig: Optional[str], cur_val: Optional[str]) -> Tag:
        # "dict" nodes only exist for a variable's original (never-yet-recoded)
        # values, so they must be addressed by the original value (`orig`),
        # not by whatever the value has since been recoded to (`cur_val`).
        # Constrói o Tag (identificador) do nó do grafo correspondente a um
        # valor específico de uma variável, no estágio atual da cadeia de
        # harmonização.
        if var_kind == "dict":
            # Nós do tipo "dict" só existem para os valores ORIGINAIS
            # (nunca recodificados) de uma variável bruta do censo - por
            # isso usamos sempre `orig` (o valor bruto original) e não
            # `cur_val` (que pode já ter sido alterado por um `recode`
            # anterior, mas que ainda não gerou uma renomeação/cópia).
            return ("dict", f"{var}_{orig}")
        if var_kind == "undocumented":
            # Variável sem entrada no dicionário do ano: um único nó por
            # variável (não por valor, já que não sabemos os valores
            # possíveis), rotulado só com ano+nome. orig/cur_val não são
            # usados aqui (por isso podem ser None).
            label = f"{year}.{var}"
            if label not in seen_undocumented:
                seen_undocumented.add(label)
                undocumented_nodes.append(label)
            return ("undocumented", label)
        if var_kind == "unsupported":
            # Variável cuja construção depende da ordem/composição de
            # linhas dentro de um grupo (ex: "bys id_dom: gen num_fam =
            # sum(...)") - mesma ideia de nó único que "undocumented",
            # rotulado do mesmo jeito, só que por um motivo diferente (ver
            # unsupported_nodes acima).
            label = f"{year}.{var}"
            if label not in seen_unsupported:
                seen_unsupported.add(label)
                unsupported_nodes.append(label)
            return ("unsupported", label)
        # Variável já renomeada/copiada: o nome que harmonized_dictionary.py
        # usaria para este valor seria "{var}_{sufixo}", com sufixo "NA"
        # para o valor ausente/missing (".") - mesma convenção usada pelos
        # dicionários por ano.
        suffix = "NA" if cur_val == "." else cur_val
        harmonized_name = f"{var}_{suffix}"
        if harmonized_name in harmonized_names:
            # Existe uma entrada com texto descritivo para este valor: o
            # nó vira uma referência de variável (kind "harmonized"), igual
            # aos nós "dict".
            if harmonized_name not in seen_harmonized:
                seen_harmonized.add(harmonized_name)
                harmonized_nodes.append(harmonized_name)
            return ("harmonized", harmonized_name)
        # Sem entrada correspondente: mantém o comportamento antigo - nó
        # representado por uma string literal "nome_da_variavel.valor".
        label = f"{var}.{cur_val}"
        if label not in seen_plain:
            # Primeira vez que este nó aparece: registra no conjunto de
            # controle e adiciona à lista ordenada de nós a declarar.
            seen_plain.add(label)
            plain_nodes.append(label)
        return ("plain", label)

    def link(oldvar: str, newvar: str, new_values: dict[str, str]) -> None:
        # Registra a transição (salto) de uma variável `oldvar` para uma
        # nova variável `newvar` (seja por rename, por `recode ..., gen()`,
        # ou por uma cópia simples via `gen novavar = velhavar`).

        if kind[oldvar] in ("undocumented", "unsupported"):
            # oldvar não tem domínio de valores conhecido (nó único, seja
            # por falta de dado na biblioteca dzai, seja por depender de
            # lógica de grupo/ordem de linhas incalculável): o estado só
            # se propaga adiante, preservando qual dos dois motivos era.
            # Diferente do caso normal (abaixo), essa aresta não depende
            # de nenhuma recodificação futura de newvar - o nó de origem é
            # sempre o mesmo, então a aresta é resolvida e adicionada na
            # hora, sem passar pela fila `pending`.
            from_tag = node_tag(oldvar, kind[oldvar], None, None)
            to_tag = node_tag(newvar, kind[oldvar], None, None)
            edges.append((from_tag, to_tag))
            kind[newvar] = kind[oldvar]
            value_map[newvar] = {}
            return

        # Para cada valor bruto original rastreado em oldvar, cria uma
        # entrada pendente que, futuramente, vai gerar uma aresta no grafo:
        # do nó atual de oldvar (nesse valor original) até o nó de newvar
        # (ainda a ser resolvido).
        for orig, cur_val in value_map[oldvar].items():
            from_tag = node_tag(oldvar, kind[oldvar], orig, cur_val)
            pending.append((from_tag, newvar, orig))
        # A nova variável passa a ter o mapa de valores calculado
        # (new_values), e é do tipo "plain" (já que é resultado de uma
        # renomeação/cópia, não é mais a variável bruta original) - ou
        # "recovered", se oldvar já era "recovered" (ver mais abaixo): o
        # estado "contaminado" também se propaga adiante, já que newvar
        # herda os mesmos valores aproximados de oldvar.
        value_map[newvar] = new_values
        kind[newvar] = "recovered" if kind[oldvar] == "recovered" else "plain"

    def apply_condition_rule(var: str, target_spec: TargetSpec, cond: str, suppress_undocumented: bool) -> bool:
        # Tenta resolver uma regra "var = alvo if cond" (seja a linha
        # "gen" que abre a variável, seja um "replace" seguinte) - um
        # recode manual espalhado em várias linhas, condicionado a
        # OUTRA(S) variável(is) (não `var` em si). `target_spec` é
        # ("const", valor) ou ("shift", variavel_base, delta) - ver
        # _parse_target_spec. Devolve True se conseguiu resolver (e já
        # atualizou value_map[var] e `edges` diretamente), ou False se a
        # condição não pôde ser calculada com segurança (sintaxe não
        # suportada, ou depende de uma variável sem domínio conhecido) -
        # quem chama registra uma nota de caveat nesse caso.
        try:
            tree = _parse_condition(cond)
        except _CondParseError:
            return False

        # Conjunto de variáveis que precisam ter seu domínio enumerado: as
        # citadas na condição, mais (Sub-caso A) a variável-base de um
        # alvo em forma de deslocamento aritmético, se houver.
        cond_vars = set(_cond_vars(tree))
        if target_spec[0] == "shift":
            cond_vars.add(target_spec[1])
        cond_vars = sorted(cond_vars)

        for v in cond_vars:
            if v not in kind:
                if suppress_undocumented:
                    # Pré-varredura do load_censo.ado: não cria nó
                    # "undocumented" para uma variável desconhecida - a
                    # regra inteira fica sem resolver, igual a antes do
                    # Padrão Novo #1 existir.
                    return False
                # Variável nunca vista antes: semeia como "undocumented",
                # igual a qualquer outro rename/recode/gen-cópia - mesmo
                # que isso torne esta regra específica não resolvível
                # agora (ver checagem abaixo), a variável ainda passa a
                # existir como nó no grafo.
                kind[v] = "undocumented"
                value_map[v] = {}
        if any(kind[v] in ("undocumented", "unsupported") for v in cond_vars):
            # Pelo menos uma variável citada não tem domínio de valores
            # conhecido - não dá para calcular as combinações possíveis
            # (não sabemos que valores ela pode assumir).
            return False
        if any(kind[v] == "recovered" for v in cond_vars):
            # Pelo menos uma variável citada já é "recovered" (seu próprio
            # histórico passou por undocumented/unsupported em algum ponto
            # anterior) - o resultado herda essa contaminação, mesmo que
            # calculado com precisão a partir daqui.
            kind[var] = "recovered"

        # Produto cartesiano dos pares (valor_original, valor_atual) de
        # cada variável envolvida - percorre toda combinação possível dos
        # domínios atuais dessas variáveis.
        domains = [list(value_map[v].items()) for v in cond_vars]
        for combo in itertools.product(*domains):
            assignment = {v: cur for v, (_orig, cur) in zip(cond_vars, combo)}
            if not _cond_eval(tree, assignment):
                continue
            # Esta combinação satisfaz a condição: calcula o valor de
            # destino (constante fixa, ou variável-base +/- delta desta
            # combinação específica).
            if target_spec[0] == "const":
                target = target_spec[1]
            else:
                _kind, base_var, delta = target_spec
                base_cur = assignment[base_var]
                if base_cur == ".":
                    # Não dá para somar/subtrair de um valor ausente -
                    # esta combinação específica não produz um alvo.
                    continue
                target = str(int(base_cur) + delta)
            # Adiciona uma aresta de CADA variável envolvida (no valor
            # desta combinação específica) até o nó de destino - várias
            # arestas convergindo é esperado quando a condição cita mais
            # de uma variável (ver PARSER_IMPROVEMENT_PLAN.md, decisão
            # "(a) aresta direta").
            to_tag = node_tag(var, "plain", target, target)
            for v, (orig, cur) in zip(cond_vars, combo):
                from_tag = node_tag(v, kind[v], orig, cur)
                edges.append((from_tag, to_tag))
            # Registra `target` como um valor alcançável por `var` -
            # value_map[var] vai acumulando, ao longo de várias chamadas
            # (uma por linha gen/replace) e combinações, o conjunto de
            # valores que `var` pode assumir.
            value_map[var][target] = target
        return True

    def apply_rowtotal_rule(var: str, source_vars: list[str], suppress_undocumented: bool) -> bool:
        # Resolve "egen VAR = rowtotal(A B ...)" (Sub-caso B do Padrão
        # Novo #3): soma linha-a-linha das variáveis citadas, sem nenhuma
        # condição - toda combinação de valores das variáveis somadas
        # produz um resultado. Mesma semântica do rowtotal de verdade:
        # valores ausentes (".") contam como 0 na soma, em vez de tornarem
        # o resultado ausente.
        for v in source_vars:
            if v not in kind:
                if suppress_undocumented:
                    # Pré-varredura do load_censo.ado: não cria nó
                    # "undocumented" - a soma inteira fica sem resolver.
                    return False
                kind[v] = "undocumented"
                value_map[v] = {}
        if any(kind[v] in ("undocumented", "unsupported") for v in source_vars):
            return False

        domains = [list(value_map[v].items()) for v in source_vars]
        value_map[var] = {}
        for combo in itertools.product(*domains):
            total = sum(0 if cur == "." else int(cur) for _v, (_orig, cur) in zip(source_vars, combo))
            target = str(total)
            to_tag = node_tag(var, "plain", target, target)
            for v, (orig, cur) in zip(source_vars, combo):
                from_tag = node_tag(v, kind[v], orig, cur)
                edges.append((from_tag, to_tag))
            value_map[var][target] = target
        # "recovered" se alguma variável somada já era "recovered" (ver
        # apply_condition_rule), senão "plain" normal.
        kind[var] = "recovered" if any(kind[v] == "recovered" for v in source_vars) else "plain"
        return True

    def _scan_lines(lines: list[str], suppress_undocumented: bool) -> None:
        # Varre uma lista de linhas (o arquivo .ado principal inteiro, ou
        # só o bloco do ano extraído de load_censo.ado), atualizando
        # value_map/kind/edges/pending/gen_if_vars - o mesmo estado
        # continua acumulando entre chamadas (ver as duas chamadas logo
        # abaixo desta função). `suppress_undocumented` decide o que
        # acontece quando uma linha referencia uma variável nunca vista:
        # se True, a referência é simplesmente ignorada (mesmo
        # comportamento de antes do Padrão Novo #1 existir) em vez de
        # virar um nó "undocumented" - usado para a pré-varredura do
        # load_censo.ado, ver build_chains.
        for raw_line in lines:
            # Remove comentários "//" e espaços em branco nas pontas da linha.
            stripped = _strip_comment(raw_line).strip()
            if not stripped:
                # Linha vazia (ou que só continha um comentário): ignora.
                continue
            # Versão em minúsculas da linha, usada só para verificar com qual
            # comando ela começa (recode/rename/replace), já que os comandos
            # Stata não diferenciam maiúsculas de minúsculas neste contexto.
            low = stripped.lower()

            if low.startswith("recode "):
                # Linha é um comando `recode`: extrai a lista de variáveis
                # afetadas, as regras de recodificação, e o texto de opções.
                varlist, rules, options = _parse_recode(stripped)
                # Verifica se as opções incluem uma criação de nova variável
                # (g()/gen()/generate()); se sim, gen_target guarda o nome
                # dela, senão fica None.
                gen_target = _gen_target(options)
                # Um único `recode` pode afetar várias variáveis de uma vez
                # (ex: "recode v212 v213 (99=.)"), então a mesma lógica é
                # aplicada a cada uma delas.
                for var in varlist:
                    if var not in kind:
                        if suppress_undocumented:
                            # Pré-varredura do load_censo.ado: ignora em
                            # silêncio, sem criar nó (mesmo comportamento
                            # de antes do Padrão Novo #1 existir).
                            continue
                        # Variável nunca vista antes (nem uma das variáveis
                        # brutas do dicionário, nem resultado de um salto
                        # anterior): em vez de ignorar em silêncio, semeia como
                        # "undocumented" - ela ainda participa da cadeia, só
                        # sem um domínio de valores conhecido.
                        kind[var] = "undocumented"
                        value_map[var] = {}

                    if kind[var] in ("undocumented", "unsupported"):
                        # Não sabemos o domínio real de valores de `var` (seja
                        # por falta de dado na biblioteca dzai, seja por
                        # depender de lógica de grupo/ordem de linhas), mas as
                        # próprias regras do recode já revelam quais valores
                        # de DESTINO existem (ex: "(7/9=6)(10/max=7)" menciona
                        # os destinos 6 e 7) - cria uma aresta genérica do nó
                        # de origem para cada um desses destinos, sem tentar
                        # adivinhar qual valor bruto específico gerou qual
                        # (não dá para expandir min/max sem conhecer o
                        # domínio real, então nem tentamos - usamos os alvos
                        # das regras diretamente, já normalizados por
                        # _parse_recode).
                        from_tag = node_tag(var, kind[var], None, None)
                        targets = {target for _lhs, target in rules}
                        # `recode ..., gen(novavar)` cria uma variável nova
                        # (var permanece intacta, ainda undocumented); um
                        # recode in-place resolve a própria `var`.
                        target_var = gen_target if gen_target else var
                        for target in targets:
                            to_tag = node_tag(target_var, "plain", target, target)
                            edges.append((from_tag, to_tag))
                        # A variável de destino passa a ter um domínio
                        # CONHECIDO = os valores de destino mencionados nas
                        # regras (orig e cur são o próprio valor, já que não
                        # existe mais um "código bruto original" de verdade) -
                        # a partir daqui ela deixa de ser undocumented/
                        # unsupported e o resto da cadeia volta a rastrear
                        # valores normalmente. Mas o resultado ainda é só uma
                        # APROXIMAÇÃO (só sabemos os alvos possíveis das
                        # regras, não qual valor bruto específico gerou
                        # qual) - por isso o kind vira "recovered", não
                        # "plain" puro: isso marca a variável como "não
                        # 100% confiável", usado por _harmonized_hub_edges
                        # pra decidir se cria um hub "final" pra ela (só
                        # variáveis nunca contaminadas por undocumented/
                        # unsupported recebem hub quando não documentadas
                        # em harmonized_dictionary.py).
                        kind[target_var] = "recovered"
                        value_map[target_var] = {t: t for t in targets}
                        continue

                    # Calcula o conjunto de valores atualmente possíveis para
                    # esta variável (o "domínio" sobre o qual as regras serão
                    # aplicadas).
                    domain = set(value_map[var].values())
                    # Aplica as regras de recodificação a esse domínio,
                    # obtendo um mapa {valor_atual: valor_apos_esta_recode}.
                    local_map = _apply_rules(domain, rules)
                    # Compõe esse mapa local com o mapa já existente
                    # (valor_bruto_original -> valor_atual), produzindo o novo
                    # mapa completo (valor_bruto_original -> valor_apos_esta_recode).
                    composed = {orig: local_map[cur] for orig, cur in value_map[var].items()}
                    if gen_target:
                        # O `recode` tinha uma opção g()/gen(): cria uma nova
                        # variável (gen_target) com o mapa recém-calculado,
                        # registrando o salto correspondente. A variável
                        # original (`var`) permanece intacta (o `recode` com
                        # essa opção não modifica a variável original, apenas
                        # gera uma cópia recodificada).
                        link(var, gen_target, composed)
                    else:
                        # `recode` "in-place" (sem g()/gen()): atualiza o mapa
                        # de valores da própria variável, sem gerar um novo nó
                        # no grafo ainda (só quando um rename/gen/cópia
                        # posterior consumir este valor).
                        value_map[var] = composed

            elif low.startswith("rename "):
                # Linha é um comando `rename oldvar newvar`.
                tokens = stripped.split()
                # Um `rename` válido tem pelo menos 3 palavras: "rename",
                # nome antigo, nome novo.
                if len(tokens) >= 3:
                    oldvar, newvar = tokens[1], tokens[2]
                    if oldvar not in kind:
                        if suppress_undocumented:
                            # Pré-varredura do load_censo.ado: ignora em
                            # silêncio, sem criar nó nem registrar o salto
                            # (mesmo comportamento de antes do Padrão Novo
                            # #1 existir).
                            continue
                        # Variável nunca vista antes: semeia como
                        # "undocumented" em vez de ignorar em silêncio - o
                        # salto ainda é registrado, só que para um nó sem
                        # domínio de valores conhecido (ver link()).
                        kind[oldvar] = "undocumented"
                        value_map[oldvar] = {}
                    # Registra o salto para o novo nome, copiando o mapa de
                    # valores atual (rename não altera valores, só o nome) -
                    # ou, se oldvar for "undocumented", link() propaga esse
                    # estado adiante em vez de usar este dicionário.
                    link(oldvar, newvar, dict(value_map[oldvar]))

            elif low.startswith("replace "):
                # Linha é um comando `replace`. Primeiro verifica se é uma
                # contribuição para uma variável criada pelo padrão "gen VAR =
                # CONST if COND" (ex: "replace medidor_el = 0 if v217 == 4") -
                # nesse caso, a condição é sobre OUTRA variável, não sobre
                # `var` em si, então isso precisa ser tratado por
                # apply_condition_rule, não por _handle_replace (que assume o
                # padrão contrário: condição referenciando a própria
                # variável).
                cond_match = _REPLACE_COND_RE.match(stripped)
                if cond_match and cond_match.group(1) in gen_if_vars:
                    var, rhs, cond = cond_match.groups()
                    # _parse_target_spec reconhece tanto uma constante fixa
                    # quanto um deslocamento aritmético simples (Sub-caso A do
                    # Padrão Novo #3, ex: "v048 - 4") - devolve None para
                    # qualquer outra coisa (fora do escopo deste padrão).
                    target_spec = _parse_target_spec(rhs)
                    resolved = apply_condition_rule(var, target_spec, cond, suppress_undocumented) if target_spec else False
                    if not resolved:
                        notes.append(Note(
                            "caveat", var, None, stripped,
                            "this line contributes to a gen/replace-if construct, but its condition or "
                            "target couldn't be resolved (depends on an undocumented variable, or the "
                            "target isn't a fixed constant) - this rule's contribution is not represented",
                        ))
                else:
                    # Não é uma contribuição gen/replace-if: delega o
                    # tratamento (deslocamento constante, exclusão de valor
                    # sem resposta única, ou apenas registro de ressalva) para
                    # a função auxiliar dedicada.
                    _handle_replace(stripped, value_map, kind, notes)

            else:
                # Não é recode/rename/replace. Primeiro verifica se é uma
                # geração dependente de ordem/composição de linhas dentro de
                # um grupo (ex: "bys id_dom: gen int num_fam = sum(...)",
                # "by id_dom num_fam: egen n_homem_fam = total(v023==0)") -
                # Sub-caso C do Padrão Novo #3: não dá para calcular isso
                # estaticamente (não temos os microdados de verdade), então a
                # variável vira um nó "unsupported" em vez de silêncio.
                by_gen_match = _BY_GEN_RE.match(stripped)
                if by_gen_match:
                    var = by_gen_match.group(1)
                    kind[var] = "unsupported"
                    value_map[var] = {}
                    node_tag(var, "unsupported", None, None)
                    continue

                # Verifica se é uma soma linha-a-linha de várias variáveis via
                # "egen VAR = rowtotal(A B ...)" (Sub-caso B do Padrão Novo
                # #3).
                rowtotal_match = _EGEN_ROWTOTAL_RE.match(stripped)
                if rowtotal_match:
                    var, source_text = rowtotal_match.groups()
                    source_vars = source_text.split()
                    if not apply_rowtotal_rule(var, source_vars, suppress_undocumented):
                        notes.append(Note(
                            "caveat", var, None, stripped,
                            "this rowtotal depends on an undocumented/unsupported variable - "
                            "this variable is not represented in the graph",
                        ))
                    continue

                # Verifica se é uma cópia simples via `gen novavar = velhavar`
                # (sem condição nem expressão aritmética).
                m = _GEN_COPY_RE.match(stripped)
                if m:
                    newvar, oldvar = m.group(1), m.group(2)
                    if oldvar not in kind and suppress_undocumented:
                        # Pré-varredura do load_censo.ado: ignora em
                        # silêncio, sem criar nó nem registrar o salto.
                        continue
                    if oldvar not in kind:
                        # Variável nunca vista antes: semeia como
                        # "undocumented" em vez de ignorar em silêncio.
                        kind[oldvar] = "undocumented"
                        value_map[oldvar] = {}
                    # Registra o salto de cópia: a nova variável recebe
                    # exatamente o mesmo mapa de valores da variável de
                    # origem (uma cópia não modifica valores) - ou, se oldvar
                    # for "undocumented"/"unsupported", link() propaga esse
                    # estado adiante.
                    link(oldvar, newvar, dict(value_map[oldvar]))
                    continue

                # Verifica se é a linha que ABRE uma variável nova via "gen
                # VAR = ALVO if COND" (ex: "gen medidor_el = 1 if v217 == 2",
                # "gen hrs_oc_habB = v048 - 4 if (...)") - um recode manual
                # espalhado em várias linhas de gen/replace, condicionado a
                # outra(s) variável(is).
                gen_if_match = _GEN_IF_RE.match(stripped)
                if gen_if_match:
                    var, target_raw, cond = gen_if_match.groups()
                    target_spec = _parse_target_spec(target_raw)
                    if target_spec is not None:
                        if var not in kind:
                            kind[var] = "plain"
                            value_map[var] = {}
                            gen_if_vars.add(var)
                        if var in gen_if_vars:
                            resolved = apply_condition_rule(var, target_spec, cond, suppress_undocumented)
                            if not resolved:
                                notes.append(Note(
                                    "caveat", var, None, stripped,
                                    "this line contributes to a gen/replace-if construct, but its condition "
                                    "couldn't be resolved (depends on an undocumented variable) - this rule's "
                                    "contribution is not represented",
                                ))

    if load_censo_path is not None:
        # Pré-varredura do bloco deste ano em load_censo.ado, ANTES do
        # .ado principal - alimenta o mesmo value_map/kind, mas sem criar
        # nós "undocumented" para variáveis desconhecidas (ver docstring
        # de build_chains e de _scan_lines).
        prelude_lines = _extract_year_block(load_censo_path, year)
        _scan_lines(prelude_lines, suppress_undocumented=True)

    # Varredura do .ado principal - aqui sim, uma variável nunca vista
    # vira um nó "undocumented" em vez de ser ignorada em silêncio (ver
    # Padrão Novo #1 em PARSER_IMPROVEMENT_PLAN.md).
    # errors="replace" evita que caracteres inválidos na codificação
    # quebrem a leitura (são substituídos por um caractere de erro em vez
    # de lançar uma exceção).
    main_lines = ado_path.read_text(encoding="utf-8", errors="replace").splitlines()
    _scan_lines(main_lines, suppress_undocumented=False)

    # Depois de varrer o arquivo inteiro, resolve o lado de "destino" de
    # cada salto pendente, usando o estado FINAL do mapa de valores de cada
    # variável de destino (que já reflete quaisquer recodificações
    # aplicadas depois do salto ter sido registrado). `edges` já pode
    # conter as arestas envolvendo nós "undocumented", adicionadas
    # diretamente por link()/pelo bloco de recode acima.
    for from_tag, to_var, orig in pending:
        if orig not in value_map[to_var]:
            # Este valor original foi excluído posteriormente (por
            # _handle_replace, por exemplo) depois que este salto já tinha
            # sido colocado na fila - não há uma aresta correta a gerar
            # para ele, então pulamos.
            continue  # excluded by _handle_replace after this hop was queued
        # Valor atual da variável de destino para este valor original
        # específico, já refletindo todas as recodificações posteriores.
        cur_val = value_map[to_var][orig]
        to_tag = node_tag(to_var, "plain", orig, cur_val)
        edges.append((from_tag, to_tag))

    # Remove arestas duplicadas, preservando a ordem da primeira ocorrência
    # de cada uma (usar um dicionário/set normal removeria a ordem original,
    # por isso o loop manual abaixo).
    seen_edges: set[Edge] = set()
    unique_edges: list[Edge] = []
    for edge in edges:
        if edge not in seen_edges:
            seen_edges.add(edge)
            unique_edges.append(edge)

    # Variáveis do padrão "gen VAR = CONST if COND" para as quais NENHUMA
    # linha (nem a que abriu a variável, nem nenhum "replace" seguinte)
    # conseguiu ser resolvida - value_map[var] continua vazio. Diferente
    # do caso parcial (que já gerou uma nota "caveat" por linha, dentro do
    # loop principal), este é o caso totalmente irrecuperável: a variável
    # nunca aparece no grafo, e isso é registrado como "excluded" em vez
    # de silêncio.
    for var in sorted(gen_if_vars):
        if not value_map[var]:
            notes.append(Note(
                "excluded", var, None, f"gen/replace {var} = ... if ...",
                "every gen/replace-if line building this variable depends on an undocumented "
                "variable or an unsupported condition - no value could be resolved, so this "
                "variable never appears in the graph",
            ))

    # Nomes de variável cujo estado final é "recovered" - só sabemos os
    # valores ALCANÇÁVEIS (vindos de um recode/gen-if resolvido sobre uma
    # variável antes undocumented/unsupported), não o valor exato de cada
    # registro. _harmonized_hub_edges usa essa lista pra NÃO criar um hub
    # "final" pra essas variáveis quando elas não têm entrada em
    # harmonized_dictionary.py - um hub "final" deve refletir só dado
    # 100% confiável (rastreável até uma variável "dict" sem passar por
    # nenhum trecho undocumented/unsupported no caminho).
    tainted_vars = {var for var, k in kind.items() if k == "recovered"}

    return unique_edges, plain_nodes, harmonized_nodes, undocumented_nodes, unsupported_nodes, tainted_vars, notes


def _raw_hub_edges(names: list[str]) -> tuple[list[Edge], list[str]]:
    # Monta a camada "variáveis originais do censo": uma aresta
    # HUB_DA_VARIAVEL -> CADA_UM_DOS_SEUS_VALORES, para TODA variável do
    # dicionário do ano - inclusive as que nunca aparecem em nenhum
    # recode/rename/replace do .ado (essas ficam com um hub que só aponta
    # para os próprios valores, sem se conectar ao resto do grafo, o que é
    # esperado: hoje elas nem apareceriam no grafo de jeito nenhum).
    # `names` já inclui o nó "hub" de cada variável (ex: "v198", igual ao
    # código da variável, sem sufixo) - é a primeira entrada do bloco de
    # cada variável, escrita por generate_dictionary.py.
    #
    # Devolve, junto com as arestas, a lista dos nomes que são hubs (não
    # valores) - quem chama esta função já sabe com certeza, neste ponto,
    # quais nomes são hub; tentar redescobrir isso depois só a partir do
    # nome (ex: em generate_graph.py) não é confiável, porque algumas
    # variáveis harmonizadas têm nome próprio terminado em algo parecido
    # com um sufixo de valor (ex: "t_mor_UF_70", "aluguel_70").

    # Agrupa os nomes por variável usando um dicionário comum (não a
    # generate_dictionary.group_by_variable, que assume que os nomes da
    # mesma variável aparecem em sequência - aqui preferimos não depender
    # dessa suposição).
    by_var: dict[str, list[str]] = {}
    for name in names:
        var_code = name.rsplit("_", 1)[0]
        by_var.setdefault(var_code, []).append(name)

    edges: list[Edge] = []
    hub_nodes: list[str] = []
    for var_code, group in by_var.items():
        hub_tag: Tag = ("dict", var_code)
        hub_nodes.append(var_code)
        for name in group:
            if name == var_code:
                # É o próprio nó hub, não um valor - não cria aresta dele
                # para si mesmo.
                continue
            edges.append((hub_tag, ("dict", name)))
    return edges, hub_nodes


def _harmonized_hub_edges(
    harmonized_nodes: list[str], plain_nodes: list[str], harmonized_names: frozenset[str], tainted_vars: set[str]
) -> tuple[list[Edge], list[str], list[str]]:
    # Monta a camada "variáveis harmonizadas": uma aresta
    # CADA_VALOR_USADO -> HUB_DA_VARIAVEL. Diferente da camada bruta, só
    # cria um hub para as variáveis que JÁ têm pelo menos um valor usado
    # neste .ado especificamente - criar um hub para as ~105 variáveis
    # inteiras de harmonized_dictionary.py sempre misturaria, no grafo de
    # um único ano, hubs "vazios" de variáveis que só aparecem em outros
    # anos.
    #
    # Isso inclui não só os nós "harmonized" (com texto em
    # harmonized_dictionary.py), mas também os nós "plain" cuja variável
    # já tem um hub - o caso mais comum é o valor ausente "." (ex:
    # "t_mor_UF_70.."), já que harmonized_dictionary.py nunca define uma
    # entrada de valor ausente (a planilha de origem não documenta "sem
    # declaração" para nenhuma variável), então esses valores sempre viram
    # nós "plain" mesmo quando a variável em si é conhecida.
    #
    # Além disso, um valor "plain" cuja variável NÃO existe em
    # harmonized_dictionary.py (ex: "tot_dorm", usada pelo .ado mas fora
    # das 105 variáveis da planilha oficial) também ganha um hub - só que,
    # como não há uma variável Python de harmonized_dictionary.py pra
    # referenciar, esse hub é ele mesmo um nó "plain" (string solta, ex:
    # 'tot_dorm'), não um nó "harmonized". MAS só quando o histórico dessa
    # variável for 100% confiável (nunca passou por um trecho
    # undocumented/unsupported) - `tainted_vars` (vindo de build_chains)
    # lista as que passaram, e essas NÃO ganham hub: um hub "final" só
    # deve existir para dado real (rastreável até uma variável "dict") ou
    # documentado em harmonized_dictionary.py, nunca para uma aproximação
    # criada a partir de uma variável ausente da biblioteca dzai.
    seen_hub: set[str] = set()
    new_harmonized_hub_nodes: list[str] = []
    new_plain_hub_nodes: list[str] = []

    def hub_tag_for(var_code: str) -> Optional[Tag]:
        # Devolve o Tag do hub desta variável, registrando-o na lista
        # certa (harmonized ou plain, dependendo se var_code tem entrada
        # em harmonized_dictionary.py) na primeira vez que é usado - evita
        # duplicar a declaração do nó se ele for referenciado por mais de
        # um valor. Devolve None se var_code for "tainted" e não tiver
        # entrada em harmonized_dictionary.py - nesse caso não existe hub
        # nenhum (nem harmonized, nem plain), igual ao comportamento antes
        # do hub "plain" ter sido introduzido.
        if var_code in harmonized_names:
            if var_code not in seen_hub:
                seen_hub.add(var_code)
                new_harmonized_hub_nodes.append(var_code)
            return ("harmonized", var_code)
        if var_code in tainted_vars:
            return None
        if var_code not in seen_hub:
            seen_hub.add(var_code)
            new_plain_hub_nodes.append(var_code)
        return ("plain", var_code)

    edges: list[Edge] = []

    by_var: dict[str, list[str]] = {}
    for name in harmonized_nodes:
        var_code = name.rsplit("_", 1)[0]
        by_var.setdefault(var_code, []).append(name)
    for var_code, group in by_var.items():
        if var_code not in harmonized_names:
            # Nó "harmonized" cujo var_code (derivado do próprio nome)
            # não bate com nenhuma entrada de harmonized_dictionary.py -
            # não deveria acontecer (ver node_tag), mas por segurança não
            # tenta criar um hub aqui; só os nós "plain" (abaixo) usam o
            # caminho de hub "plain" quando a variável é desconhecida.
            continue
        hub_tag = hub_tag_for(var_code)
        for name in group:
            edges.append((("harmonized", name), hub_tag))

    for label in plain_nodes:
        # label vem no formato "var.valor" (ex: "t_mor_UF_70..",
        # "tot_dorm.0"); como nomes de variável nunca têm ponto, a
        # primeira ocorrência de "." sempre separa a variável do valor.
        # Todo nó "plain" ganha um hub agora, exista ou não a variável em
        # harmonized_dictionary.py (hub_tag_for decide o tipo certo) -
        # exceto quando a variável é "tainted" e não documentada, caso em
        # que hub_tag_for devolve None (sem hub, sem aresta).
        var_code = label.split(".", 1)[0]
        hub_tag = hub_tag_for(var_code)
        if hub_tag is None:
            continue
        edges.append((("plain", label), hub_tag))

    return edges, new_harmonized_hub_nodes, new_plain_hub_nodes


def main() -> None:
    # Ponto de entrada quando o script é executado via linha de comando:
    # "python stata_parser.py <ano> <caminho_do_dicionario> <caminho_do_ado>
    # <caminho_do_load_censo> <caminho_do_harmonized_dictionary>
    # <caminho_de_saida.json>". Os seis argumentos são obrigatórios - este
    # script nunca tenta adivinhar/procurar sozinho qual ano, dicionário,
    # .ado, load_censo.ado ou dicionário harmonizado usar. O ano é usado
    # tanto para rotular os nós "undocumented"/"unsupported" (ex:
    # "1991.v0317") quanto para escolher o bloco certo de load_censo.ado
    # (ver _extract_year_block).
    if len(sys.argv) != 7:
        print(
            "Usage: python stata_parser.py <ano> <dictionary_path> <ado_path> "
            "<load_censo_path> <harmonized_dictionary_path> <output_json_path>"
        )
        raise SystemExit(1)

    year = int(sys.argv[1])
    dictionary_path = Path(sys.argv[2])
    ado_path = Path(sys.argv[3])
    load_censo_path = Path(sys.argv[4])
    harmonized_dictionary_path = Path(sys.argv[5])
    output_path = Path(sys.argv[6])

    # Lê, na ordem em que aparecem no arquivo, todos os nomes de variáveis
    # definidos no dicionário (ex: "v198_1", "v198_3", ..., "v198_NA").
    # Essa é a lista COMPLETA de nós "dict" que o grafo final vai precisar
    # declarar (G.add_node(v198_1), etc.).
    names = generate_dictionary.ordered_var_names(dictionary_path)
    # A partir dessa mesma lista, monta o domínio de valores rastreáveis
    # por variável bruta (sem as entradas "_NA", que não são códigos Stata
    # de verdade e por isso não participam da lógica de recode/rename).
    dict_vars = generate_dictionary.dict_vars_from_names(names)

    # Lê também os nomes definidos em harmonized_dictionary.py (ex:
    # "cond_ocup_1", "cond_ocup_NA", ...) - usa a mesma função de leitura
    # que já serve para os dicionários por ano, já que o formato do
    # arquivo (atribuições simples "nome = 'valor'") é o mesmo.
    harmonized_names = frozenset(generate_dictionary.ordered_var_names(harmonized_dictionary_path))

    # Roda a análise completa do arquivo .ado, obtendo a lista de arestas,
    # a lista de nós soltos (sem entrada em harmonized_dictionary.py), a
    # lista de nós harmonizados (com entrada), a lista de nós
    # "undocumented" (variáveis brutas ausentes do dicionário do ano) e
    # "unsupported" (lógica de grupo/ordem de linhas incalculável
    # estaticamente) a declarar, e as notas/ressalvas encontradas. As
    # notas são calculadas mas DESCARTADAS aqui - quem registra achados em
    # PARSER_NOTES.md é o script parser_notes.py.
    edges, plain_nodes, harmonized_nodes, undocumented_nodes, unsupported_nodes, tainted_vars, _notes = build_chains(
        ado_path, year, dict_vars, harmonized_names, load_censo_path
    )

    # Camada extra "variáveis originais do censo": uma aresta de cada
    # variável bruta (ex: "v198") para cada um dos seus próprios valores
    # (ex: "v198_1") - cobre TODA variável do dicionário do ano, mesmo as
    # que nunca entram em nenhuma cadeia de harmonização.
    raw_hub_edges, raw_hub_nodes = _raw_hub_edges(names)
    edges += raw_hub_edges

    # Camada extra "variáveis harmonizadas": uma aresta de cada valor
    # harmonizado JÁ USADO neste .ado (ex: "cond_ocup_1") para o nó "hub"
    # da sua variável (ex: "cond_ocup") - só para as variáveis que
    # realmente aparecem neste arquivo específico. Também cobre valores
    # "plain" (ex: "t_mor_UF_70..", o valor ausente, que nunca tem
    # entrada em harmonized_dictionary.py) quando a variável deles já tem
    # um hub, E valores "plain" cuja variável nem existe em
    # harmonized_dictionary.py (ex: "tot_dorm") - esses ganham um hub
    # "plain" (string solta) em vez de um hub "harmonized" - a menos que a
    # variável seja "tainted" (ver tainted_vars/build_chains), caso em que
    # nenhum hub é criado. Os novos nós retornados precisam ser somados a
    # harmonized_nodes/plain_nodes, respectivamente, para serem declarados
    # (G.add_node(...)) no script do grafo.
    harmonized_hub_edges, harmonized_hub_nodes, plain_hub_nodes = _harmonized_hub_edges(
        harmonized_nodes, plain_nodes, harmonized_names, tainted_vars
    )
    edges += harmonized_hub_edges
    harmonized_nodes = harmonized_nodes + harmonized_hub_nodes
    plain_nodes = plain_nodes + plain_hub_nodes

    # Lista de TODOS os nós que são "hub" (representam a variável inteira,
    # sem um valor específico) - brutos, harmonizados e "plain" juntos, já
    # que generate_graph.py trata os três exatamente da mesma forma
    # (desenha com "shape='box'" para diferenciar visualmente de um nó de
    # valor). Calculada aqui, e não redescoberta a partir do nome em
    # generate_graph.py, porque algumas variáveis harmonizadas têm nome
    # próprio terminado em algo parecido com um sufixo de valor (ex:
    # "t_mor_UF_70", "aluguel_70") - só quem cria o hub sabe com certeza
    # quais nomes são hub.
    hub_nodes = raw_hub_nodes + harmonized_hub_nodes + plain_hub_nodes

    # Monta a estrutura de dados que será salva em JSON: a lista completa
    # de nós "dict" (do dicionário do ano, já incluindo os hubs de
    # variável), a lista de nós "harmonized" (com texto em
    # harmonized_dictionary.py, já incluindo os hubs de variável usados
    # neste .ado), a lista de nós "plain" (sem texto - string solta), a
    # lista de arestas - cada lado de uma aresta serializado como um par
    # [kind, valor] (ex: ["dict", "v209_1"], ["harmonized", "cond_ocup_1"]
    # ou ["plain", "cond_ocup_B.4"]), espelhando exatamente a estrutura
    # interna do tipo Tag - e a lista separada `hub_nodes`, com os nomes
    # (brutos e harmonizados juntos) que representam a variável inteira,
    # não um valor específico dela, para quem for gerar o grafo saber
    # quais nós desenhar diferente (ex: G.add_node(nome, shape="box")).
    data = {
        "dict_nodes": names,
        "harmonized_nodes": harmonized_nodes,
        "plain_nodes": plain_nodes,
        "undocumented_nodes": undocumented_nodes,
        "unsupported_nodes": unsupported_nodes,
        "hub_nodes": hub_nodes,
        "edges": [{"from": list(from_tag), "to": list(to_tag)} for from_tag, to_tag in edges],
    }

    # Garante que a pasta de destino exista, e escreve o JSON formatado
    # (indent=2 para ficar legível; ensure_ascii=False para preservar
    # acentos em vez de escapá-los como \uXXXX).
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Parsed {ado_path} using {dictionary_path}, {load_censo_path}, and {harmonized_dictionary_path}")
    print(
        f"Wrote {len(names)} dict nodes, {len(harmonized_nodes)} harmonized nodes, "
        f"{len(plain_nodes)} plain nodes, {len(undocumented_nodes)} undocumented nodes, "
        f"{len(unsupported_nodes)} unsupported nodes, {len(hub_nodes)} hub nodes, {len(edges)} edges to {output_path}"
    )


# Este bloco só executa quando o arquivo é rodado diretamente (via
# "python stata_parser.py ..."), não quando é importado como módulo por
# outro script (como fazem generate_graph.py e parser_notes.py).
if __name__ == "__main__":
    main()
