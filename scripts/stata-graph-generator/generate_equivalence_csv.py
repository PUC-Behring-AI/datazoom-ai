"""
Lê um arquivo de grafo já gerado (ex: graphs/conected_only_graph.py,
graphs/full_graph.py, ou qualquer graphs/{ano}_graph.py) e gera um CSV de
equivalências entre valores de variáveis brutas do censo que harmonizam
para o mesmo valor final.

Para cada nó de VALOR harmonizado (ex: o nó cuja string é
"sexo_ult_nasc_v.1\nmasculino"), busca todos os seus predecessores diretos
que sejam nós "dict" (valores de variáveis brutas do censo, ex:
"2000.v0464.1\nMasculino") e gera uma linha no CSV para cada par desses
predecessores - EXCETO quando os dois vêm do MESMO ano (ex: "1980.v207.0"
e "1980.v208.1", ou "1970.v013.1" e "1970.v013.2"), já que o objetivo é
achar harmonização ENTRE anos - duas variáveis (a mesma ou diferentes) do
mesmo ano caindo no mesmo valor harmonizado não é uma equivalência
"cross-ano", é só coincidência de classificação dentro do mesmo ano.
Predecessores que não são "dict" (nós "plain", "harmonized" encadeado,
"undocumented" ou "unsupported") são ignorados silenciosamente - o CSV
cobre só equivalências entre valores brutos do censo rastreáveis com
precisão total.

Diferente dos outros scripts deste projeto, este não faz parsing de .ado
nenhum: ele importa o arquivo de grafo já pronto como um módulo Python de
verdade (por isso os nós já chegam como a string resolvida, ex:
"2000.v0464.1\nMasculino", não como o identificador "_dict_2000.v0464_1"
usado no código-fonte do grafo) e só lê o objeto G resultante.

Usage:
    python generate_equivalence_csv.py <caminho_do_grafo.py> <caminho_de_saida.csv>

Os dois argumentos são obrigatórios - este script não tenta descobrir
sozinho qual arquivo de grafo usar.
"""

import csv
import importlib.util
import itertools
import re
import sys
from pathlib import Path

# Expressão regular que reconhece o início de uma string de nó "dict" - um
# ano de 4 dígitos seguido de ponto (ex: "2000." em "2000.v0464.1\n...").
# É o que diferencia um nó "dict" (valor de uma variável bruta do censo,
# vindo de um dicionário por ano) de um nó "harmonized" (mesmo formato
# "nome.valor\ntexto", mas sem esse prefixo de ano).
_DICT_PREFIX_RE = re.compile(r"^\d{4}\.")


def _load_graph_module(graph_path: Path):
    # Importa o arquivo de grafo (ex: graphs/conected_only_graph.py) como
    # um módulo Python de verdade, executando seu código (inclusive os
    # imports de dictionaries.{ano}_dictionary que ele faz) e devolvendo o
    # objeto G (o grafo networkx) definido nele.
    #
    # O diretório do PRÓPRIO arquivo de grafo precisa entrar no sys.path
    # antes da importação: esses scripts fazem
    # "importlib.import_module('dictionaries.{ano}_dictionary')", um
    # import relativo à pasta onde o arquivo de grafo está (ex: graphs/),
    # não ao diretório de onde este script foi chamado.
    graph_dir = str(graph_path.resolve().parent)
    if graph_dir not in sys.path:
        sys.path.insert(0, graph_dir)
    spec = importlib.util.spec_from_file_location(graph_path.stem, graph_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.G


def _classify(node) -> str:
    # Classifica um nó do grafo só pelo formato da própria string (os nós
    # já chegam como a string RESOLVIDA, não o identificador Python -
    # ver _load_graph_module) - não depende do atributo "shape" dos nós
    # (que só os hubs têm, e hubs já são filtrados antes de chegar aqui).
    #
    # - "dict": tem "\n" (texto descritivo) e começa com um ano de 4
    #   dígitos (ex: "2000.v0464.1\nMasculino").
    # - "harmonized": tem "\n" mas SEM esse prefixo de ano (ex:
    #   "sexo_ult_nasc_v.1\nmasculino").
    # - "plain": não tem "\n" nenhum (ex: "v0464", "t_mor_UF_70..") - nó
    #   sem texto descritivo em nenhum dicionário.
    if not isinstance(node, str) or "\n" not in node:
        return "plain"
    head = node.split("\n", 1)[0]
    if _DICT_PREFIX_RE.match(head):
        return "dict"
    return "harmonized"


def _dict_key_and_label(node: str) -> tuple[str, str, str]:
    # A partir da string de um nó "dict" (ex: "2000.v0464.1\nMasculino"),
    # extrai três informações:
    # - year: "2000" - usado para checar se os dois lados de um par vêm
    #   do MESMO ano (nesse caso o par é descartado, ver docstring do
    #   módulo - o objetivo é achar harmonização ENTRE anos, então até
    #   duas variáveis diferentes do mesmo ano, como 1980.v207 e
    #   1980.v208, não contam).
    # - left_right: "2000.v0464(1)" - o formato pedido para as colunas
    #   left/right do CSV.
    # - text: "Masculino" - o rótulo em português, para a coluna comment.
    #
    # head.split(".", 2) (maxsplit=2) garante exatamente 3 pedaços mesmo
    # quando o valor em si é "." (ausente/missing, ex: cabeça
    # "2000.v0464.." vira ["2000", "v0464", "."], não confundindo o ponto
    # do valor ausente com mais um separador).
    head, text = node.split("\n", 1)
    year, var, value = head.split(".", 2)
    return year, f"{year}.{var}({value})", text


def main() -> None:
    # Ponto de entrada via linha de comando: "python
    # generate_equivalence_csv.py <caminho_do_grafo.py>
    # <caminho_de_saida.csv>". Os dois argumentos são obrigatórios - este
    # script não tenta descobrir sozinho qual arquivo de grafo usar.
    if len(sys.argv) != 3:
        print("Usage: python generate_equivalence_csv.py <caminho_do_grafo.py> <caminho_de_saida.csv>")
        raise SystemExit(1)

    graph_path = Path(sys.argv[1])
    output_path = Path(sys.argv[2])

    G = _load_graph_module(graph_path)

    # Linhas do CSV acumuladas: (left, right, label, comment).
    rows: list[tuple[str, str, str, str]] = []
    # Conta quantos nós de valor harmonizado não geraram NENHUM par (seja
    # por ter menos de 2 predecessores "dict", seja por todos os pares
    # possíveis serem da mesma variável/ano) - só para o resumo impresso
    # no final, não afeta o CSV.
    skipped_no_pairs = 0

    for node, data in G.nodes(data=True):
        if data.get("shape"):
            # Nó "hub" (representa a variável inteira, não um valor
            # específico, ex: shape="box"/"diamond"/"hexagon") - não é o
            # que queremos aqui, só nós de VALOR.
            continue
        if _classify(node) != "harmonized":
            # Só nos interessam valores harmonizados (o "destino" da
            # equivalência) - nós "dict" nunca são o alvo aqui, e nós
            # "plain" não têm texto descritivo pra documentar no comment.
            continue

        # Predecessores diretos deste valor harmonizado que sejam "dict",
        # na ordem que G.predecessors(...) devolve (sem reordenar - ver
        # decisão registrada na conversa).
        dict_preds = [p for p in G.predecessors(node) if _classify(p) == "dict"]
        if len(dict_preds) < 2:
            skipped_no_pairs += 1
            continue

        pairs_written = 0
        for left_node, right_node in itertools.combinations(dict_preds, 2):
            left_year, left_fmt, left_text = _dict_key_and_label(left_node)
            right_year, right_fmt, right_text = _dict_key_and_label(right_node)
            if left_year == right_year:
                # Os dois lados vêm do MESMO ano (ex: "1980.v207" e
                # "1980.v208") - o objetivo é achar harmonização ENTRE
                # anos, então mesmo duas variáveis diferentes do mesmo ano
                # não contam (é só coincidência de classificação dentro
                # do mesmo ano, não uma equivalência entre fontes de anos
                # diferentes). Descarta.
                continue
            rows.append((left_fmt, right_fmt, "yes", f"{left_text} - {right_text}"))
            pairs_written += 1
        if pairs_written == 0:
            skipped_no_pairs += 1

    # Garante que a pasta de destino exista, e escreve o CSV usando o
    # módulo csv (cuida de escapar corretamente vírgulas/aspas que
    # porventura apareçam no texto em português das colunas comment).
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with output_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["left", "right", "label", "comment"])
        writer.writerows(rows)

    print(
        f"Wrote {len(rows)} row(s) to {output_path} "
        f"({skipped_no_pairs} harmonized value(s) skipped - fewer than 2 usable dict sources)"
    )


# Este bloco só executa quando o arquivo é rodado diretamente (via
# "python generate_equivalence_csv.py ..."), não quando é importado por
# outro módulo.
if __name__ == "__main__":
    main()
