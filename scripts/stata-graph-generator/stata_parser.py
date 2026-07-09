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

This module only does the parsing/analysis - it never writes a graph script
or a notes report itself. Those are separate, independent scripts
(generate_graph.py and parser_notes.py) that both call build_chains() and
each only write their own artifact.

Usage:
    python stata_parser.py <caminho_do_dicionario> <caminho_do_ado> <caminho_do_harmonized_dictionary> <caminho_de_saida.json>

Todos os quatro argumentos são obrigatórios - este script nunca tenta
descobrir sozinho qual dicionário, .ado ou dicionário harmonizado usar.
"""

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
# bater com este padrão, e não apenas um trecho dela.
_GEN_COPY_RE = re.compile(r"^gen(?:erate)?\s+(\w+)\s*=\s*(\w+)\s*$")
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


def _handle_replace(stripped: str, value_map: dict[str, dict[str, str]], notes: list[Note]) -> None:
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
        # "v031 = v031 - 1") E se essa variável estiver entre as que
        # estamos rastreando (value_map).
        if var == self_ref and var in value_map:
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
    if var not in value_map:
        # A variável afetada não é uma das que estamos rastreando: nada a
        # fazer.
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
    dict_vars: dict[str, list[str]],
    harmonized_names: frozenset[str] = frozenset(),
) -> tuple[list[Edge], list[str], list[str], list[Note]]:
    # Função principal de análise: lê o arquivo .ado linha por linha e
    # constrói a lista de arestas (edges) do grafo de harmonização, a lista
    # de nós "soltos" (plain_nodes) que precisam ser declarados no script
    # gerado, e a lista de notas/ressalvas encontradas durante a análise.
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
    # Lista de notas (achados) coletadas durante a análise, preenchida por
    # _handle_replace.
    notes: list[Note] = []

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
    # Conjuntos auxiliares para verificar rapidamente se um nó já foi
    # adicionado a plain_nodes/harmonized_nodes (evita duplicatas).
    seen_plain: set[str] = set()
    seen_harmonized: set[str] = set()

    def node_tag(var: str, var_kind: str, orig: str, cur_val: str) -> Tag:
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

        # Para cada valor bruto original rastreado em oldvar, cria uma
        # entrada pendente que, futuramente, vai gerar uma aresta no grafo:
        # do nó atual de oldvar (nesse valor original) até o nó de newvar
        # (ainda a ser resolvido).
        for orig, cur_val in value_map[oldvar].items():
            from_tag = node_tag(oldvar, kind[oldvar], orig, cur_val)
            pending.append((from_tag, newvar, orig))
        # A nova variável passa a ter o mapa de valores calculado
        # (new_values), e é sempre do tipo "plain" (já que é resultado de
        # uma renomeação/cópia, não é mais a variável bruta original).
        value_map[newvar] = new_values
        kind[newvar] = "plain"

    # Lê o arquivo .ado inteiro e o percorre linha por linha.
    # errors="replace" evita que caracteres inválidos na codificação
    # quebrem a leitura (são substituídos por um caractere de erro em vez
    # de lançar uma exceção).
    for raw_line in ado_path.read_text(encoding="utf-8", errors="replace").splitlines():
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
                if var not in value_map:
                    # Variável não rastreada (não é uma das variáveis
                    # brutas do dicionário, nem resultado de um salto
                    # anterior): ignora.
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
                if oldvar in value_map:
                    # A variável antiga está sendo rastreada: registra o
                    # salto para o novo nome, copiando o mapa de valores
                    # atual (rename não altera valores, só o nome).
                    link(oldvar, newvar, dict(value_map[oldvar]))

        elif low.startswith("replace "):
            # Linha é um comando `replace`: delega o tratamento (deslocamento
            # constante, exclusão de valor sem resposta única, ou apenas
            # registro de ressalva) para a função auxiliar dedicada.
            _handle_replace(stripped, value_map, notes)

        else:
            # Não é recode/rename/replace: verifica se é uma cópia simples
            # via `gen novavar = velhavar` (sem condição nem expressão
            # aritmética).
            m = _GEN_COPY_RE.match(stripped)
            if m:
                newvar, oldvar = m.group(1), m.group(2)
                if oldvar in value_map:
                    # Registra o salto de cópia: a nova variável recebe
                    # exatamente o mesmo mapa de valores da variável de
                    # origem (uma cópia não modifica valores).
                    link(oldvar, newvar, dict(value_map[oldvar]))

    # Depois de varrer o arquivo inteiro, resolve o lado de "destino" de
    # cada salto pendente, usando o estado FINAL do mapa de valores de cada
    # variável de destino (que já reflete quaisquer recodificações
    # aplicadas depois do salto ter sido registrado).
    edges: list[Edge] = []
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

    return unique_edges, plain_nodes, harmonized_nodes, notes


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
    harmonized_nodes: list[str], plain_nodes: list[str], harmonized_names: frozenset[str]
) -> tuple[list[Edge], list[str]]:
    # Monta a camada "variáveis harmonizadas": uma aresta
    # CADA_VALOR_USADO -> HUB_DA_VARIAVEL. Diferente da camada bruta, só
    # cria um hub para as variáveis harmonizadas que JÁ têm pelo menos um
    # valor usado neste .ado especificamente - criar um hub para as ~105
    # variáveis inteiras de harmonized_dictionary.py sempre misturaria, no
    # grafo de um único ano, hubs "vazios" de variáveis que só aparecem em
    # outros anos.
    #
    # Isso inclui não só os nós "harmonized" (com texto em
    # harmonized_dictionary.py), mas também os nós "plain" cuja variável
    # já tem um hub - o caso mais comum é o valor ausente "." (ex:
    # "t_mor_UF_70.."), já que harmonized_dictionary.py nunca define uma
    # entrada de valor ausente (a planilha de origem não documenta "sem
    # declaração" para nenhuma variável), então esses valores sempre viram
    # nós "plain" mesmo quando a variável em si é conhecida. Mas a mesma
    # lógica vale para qualquer outro valor sem texto que ainda pertença a
    # uma variável harmonizada já presente em harmonized_dictionary.py.
    seen_hub: set[str] = set()
    new_hub_nodes: list[str] = []

    def hub_tag_for(var_code: str) -> Tag:
        # Devolve o Tag do hub desta variável, registrando-o em
        # new_hub_nodes na primeira vez que é usado (evita duplicar a
        # declaração do nó se ele for referenciado por um valor
        # "harmonized" e também por um valor "plain").
        if var_code not in seen_hub:
            seen_hub.add(var_code)
            new_hub_nodes.append(var_code)
        return ("harmonized", var_code)

    edges: list[Edge] = []

    by_var: dict[str, list[str]] = {}
    for name in harmonized_nodes:
        var_code = name.rsplit("_", 1)[0]
        by_var.setdefault(var_code, []).append(name)
    for var_code, group in by_var.items():
        if var_code not in harmonized_names:
            # harmonized_dictionary.py não define um nó "hub" (o próprio
            # nome da variável, sem sufixo) para esta variável - sem um
            # nome de variável Python para referenciar, não há aresta a
            # criar.
            continue
        hub_tag = hub_tag_for(var_code)
        for name in group:
            edges.append((("harmonized", name), hub_tag))

    for label in plain_nodes:
        # label vem no formato "var.valor" (ex: "t_mor_UF_70.."); como
        # nomes de variável nunca têm ponto, a primeira ocorrência de "."
        # sempre separa a variável do valor.
        var_code = label.split(".", 1)[0]
        if var_code not in harmonized_names:
            # Variável nem sequer tem um hub em harmonized_dictionary.py -
            # não há nó para apontar.
            continue
        hub_tag = hub_tag_for(var_code)
        edges.append((("plain", label), hub_tag))

    return edges, new_hub_nodes


def main() -> None:
    # Ponto de entrada quando o script é executado via linha de comando:
    # "python stata_parser.py <caminho_do_dicionario> <caminho_do_ado>
    # <caminho_do_harmonized_dictionary> <caminho_de_saida.json>". Os
    # quatro argumentos são obrigatórios - este script nunca tenta
    # adivinhar/procurar sozinho qual dicionário, .ado ou dicionário
    # harmonizado usar.
    if len(sys.argv) != 5:
        print(
            "Usage: python stata_parser.py <dictionary_path> <ado_path> "
            "<harmonized_dictionary_path> <output_json_path>"
        )
        raise SystemExit(1)

    dictionary_path = Path(sys.argv[1])
    ado_path = Path(sys.argv[2])
    harmonized_dictionary_path = Path(sys.argv[3])
    output_path = Path(sys.argv[4])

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
    # a lista de nós soltos (sem entrada em harmonized_dictionary.py) e a
    # lista de nós harmonizados (com entrada) a declarar, e as
    # notas/ressalvas encontradas. As notas são calculadas mas DESCARTADAS
    # aqui - quem registra achados em PARSER_NOTES.md é o script
    # parser_notes.py.
    edges, plain_nodes, harmonized_nodes, _notes = build_chains(ado_path, dict_vars, harmonized_names)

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
    # um hub. Os novos nós "hub" retornados precisam ser somados a
    # harmonized_nodes para serem declarados (G.add_node(...)) no script
    # do grafo.
    harmonized_hub_edges, harmonized_hub_nodes = _harmonized_hub_edges(harmonized_nodes, plain_nodes, harmonized_names)
    edges += harmonized_hub_edges
    harmonized_nodes = harmonized_nodes + harmonized_hub_nodes

    # Lista de TODOS os nós que são "hub" (representam a variável inteira,
    # sem um valor específico) - brutos e harmonizados juntos, já que
    # generate_graph.py trata os dois exatamente da mesma forma (desenha
    # com "shape='box'" para diferenciar visualmente de um nó de valor).
    # Calculada aqui, e não redescoberta a partir do nome em
    # generate_graph.py, porque algumas variáveis harmonizadas têm nome
    # próprio terminado em algo parecido com um sufixo de valor (ex:
    # "t_mor_UF_70", "aluguel_70") - só quem cria o hub sabe com certeza
    # quais nomes são hub.
    hub_nodes = raw_hub_nodes + harmonized_hub_nodes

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
        "hub_nodes": hub_nodes,
        "edges": [{"from": list(from_tag), "to": list(to_tag)} for from_tag, to_tag in edges],
    }

    # Garante que a pasta de destino exista, e escreve o JSON formatado
    # (indent=2 para ficar legível; ensure_ascii=False para preservar
    # acentos em vez de escapá-los como \uXXXX).
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(data, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"Parsed {ado_path} using {dictionary_path} and {harmonized_dictionary_path}")
    print(
        f"Wrote {len(names)} dict nodes, {len(harmonized_nodes)} harmonized nodes, "
        f"{len(plain_nodes)} plain nodes, {len(hub_nodes)} hub nodes, {len(edges)} edges to {output_path}"
    )


# Este bloco só executa quando o arquivo é rodado diretamente (via
# "python stata_parser.py ..."), não quando é importado como módulo por
# outro script (como fazem generate_graph.py e parser_notes.py).
if __name__ == "__main__":
    main()
