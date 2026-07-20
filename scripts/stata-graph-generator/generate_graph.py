"""
Gera o script Python do grafo (ex: graphs/1980_graph.py) a partir do JSON
produzido por stata_parser.py (com os nós e arestas já calculados) e de um
ano - usado para montar o nome do módulo de dicionário a importar
("dictionaries.{ano}_dictionary") e o nome dos arquivos de saída.

Este script não faz nenhum parsing de .ado por conta própria: ele só lê o
JSON já pronto e traduz seu conteúdo em código Python (G.add_node(...)/
G.add_edge(...)). Não escreve nada em PARSER_NOTES.md.

Usage:
    python generate_graph.py <ano> <caminho_do_json>

Os dois argumentos são obrigatórios.
"""

import json
import sys
from pathlib import Path

import generate_dictionary

# Diretório raiz do projeto e pasta onde os scripts de grafo gerados são
# salvos.
ROOT = Path(__file__).resolve().parent
GRAPHS_DIR = ROOT / "graphs"


def _node_decl(name: str, hub_nodes: set[str]) -> str:
    # Monta a linha "G.add_node(...)" para um nó "dict" ou "harmonized"
    # (sempre uma referência de variável, sem aspas). Nós "hub" (que
    # representam a variável inteira, ex: "v198" ou "cond_ocup", em vez de
    # um valor específico dela) recebem o atributo extra shape="box", para
    # ficarem visualmente diferentes dos nós de valor quando o grafo for
    # desenhado.
    if name in hub_nodes:
        return f"G.add_node({name}, shape='box')"
    return f"G.add_node({name})"


def _render(tag: list[str]) -> str:
    # Converte um par [kind, valor] (como vem do JSON, ex: ["dict",
    # "v209_1"], ["harmonized", "cond_ocup_1"] ou ["plain", "cond_ocup_B.4"])
    # em código Python válido para usar dentro de uma chamada
    # G.add_node(...)/G.add_edge(...).
    kind, value = tag
    # Nós "dict" e "harmonized" viram uma referência de variável "crua"
    # (sem aspas), ex: v209_1 ou cond_ocup_1 - já que essas variáveis foram
    # importadas do dicionário do ano ou do harmonized_dictionary,
    # respectivamente. Nós "plain" (sem entrada em nenhum dicionário) viram
    # uma string literal Python (com aspas), ex: 'cond_ocup_B.4' - repr()
    # cuida de escapar corretamente aspas e caracteres especiais dentro do
    # texto.
    return value if kind in ("dict", "harmonized") else repr(value)


def main() -> None:
    # Ponto de entrada via linha de comando: "python generate_graph.py
    # <ano> <caminho_do_json>". Ambos os argumentos são obrigatórios - este
    # script não tenta descobrir sozinho o ano nem localizar um JSON por
    # conta própria.
    if len(sys.argv) != 3:
        print("Usage: python generate_graph.py <ano> <caminho_do_json>")
        raise SystemExit(1)

    year = int(sys.argv[1])
    json_path = Path(sys.argv[2])

    # Lê o JSON gerado por stata_parser.py, contendo a lista completa de
    # nós "dict" (do dicionário do ano), a lista de nós "harmonized" (com
    # texto em harmonized_dictionary.py), a lista de nós "plain" (sem
    # texto em nenhum dicionário), a lista de nós "undocumented"
    # (variáveis brutas ausentes do dicionário do ano), a lista de
    # arestas, e a lista de nós "hub" (que representam a variável inteira,
    # não um valor específico - ex: "v198" ou "cond_ocup").
    data = json.loads(json_path.read_text(encoding="utf-8"))
    dict_nodes: list[str] = data["dict_nodes"]
    harmonized_nodes: list[str] = data["harmonized_nodes"]
    plain_nodes: list[str] = data["plain_nodes"]
    undocumented_nodes: list[str] = data["undocumented_nodes"]
    unsupported_nodes: list[str] = data["unsupported_nodes"]
    edges: list[dict] = data["edges"]
    # Convertido para set só para checar pertencimento rapidamente abaixo -
    # stata_parser.py já sabe com certeza quais nomes são hub (não dá pra
    # redescobrir isso de forma confiável só olhando o nome aqui, porque
    # algumas variáveis harmonizadas têm nome próprio terminado em algo
    # parecido com um sufixo de valor, ex: "t_mor_UF_70", "aluguel_70").
    hub_nodes: set[str] = set(data["hub_nodes"])

    # Agrupa os nós "dict" por variável-base (ex: todos os "v198_*"
    # juntos), só para poder separar os grupos por uma linha em branco no
    # script gerado (puramente estético/legibilidade).
    groups = generate_dictionary.group_by_variable(dict_nodes)

    # Nome do módulo de dicionário a importar dentro do script gerado, ex:
    # "dictionaries.1980_dictionary" - montado diretamente a partir do ano
    # recebido (não precisa reabrir o dicionário, já que o JSON já contém
    # todos os nós necessários).
    module_name = f"dictionaries.{year}_dictionary"

    # Monta, linha por linha, o conteúdo do script Python que será gerado.
    lines = [
        "import importlib",
        "",
        "import networkx as nx",
        "",
        # Import dinâmico do módulo de dicionário deste ano (usa
        # importlib porque nomes de módulo começando com dígito, como
        # "1980_dictionary", não são válidos em uma instrução "import"
        # normal).
        f'_dictionary = importlib.import_module("{module_name}")',
        # Injeta todas as variáveis do dicionário (v198_1, v198_3, ...) no
        # escopo global do script gerado, para que possam ser referenciadas
        # diretamente pelo nome (ex: G.add_node(v198_1)) mais abaixo.
        "globals().update(vars(_dictionary))",
    ]
    if harmonized_nodes:
        # Só importa harmonized_dictionary quando pelo menos um nó
        # harmonizado foi encontrado - evita um import morto quando o
        # dicionário harmonizado não cobre nada usado neste .ado.
        lines += [
            '_harmonized = importlib.import_module("dictionaries.harmonized_dictionary")',
            "globals().update(vars(_harmonized))",
        ]
    lines += [
        "",
        "G = nx.DiGraph()",
    ]
    # Para cada grupo de variável (ex: todos os valores de v198), adiciona
    # uma linha em branco (separador visual) seguida de uma chamada
    # G.add_node(...) para cada valor daquela variável.
    for group in groups:
        lines.append("")
        for name in group:
            lines.append(_node_decl(name, hub_nodes))

    # Adiciona ao script gerado uma chamada G.add_node(...) para cada nó
    # harmonizado (com texto em harmonized_dictionary.py) encontrado.
    lines.append("")
    for name in harmonized_nodes:
        lines.append(_node_decl(name, hub_nodes))

    # Adiciona ao script gerado uma chamada G.add_node(...) para cada nó
    # "solto" (sem texto em nenhum dicionário) encontrado. Alguns desses
    # nós são, eles mesmos, o hub de uma variável sem entrada em
    # harmonized_dictionary.py (ex: "tot_dorm") - também recebem
    # shape='box', igual aos hubs "dict"/"harmonized".
    lines.append("")
    for label in plain_nodes:
        if label in hub_nodes:
            lines.append(f"G.add_node({label!r}, shape='box')")
        else:
            lines.append(f"G.add_node({label!r})")

    # Adiciona ao script gerado uma chamada G.add_node(...) para cada nó
    # "undocumented" (variável bruta referenciada pelo .ado mas ausente do
    # dicionário do ano) - shape='diamond' para ficar visualmente
    # diferente tanto dos nós de valor quanto dos hubs (shape='box').
    lines.append("")
    for label in undocumented_nodes:
        lines.append(f"G.add_node({label!r}, shape='diamond')")

    # Adiciona ao script gerado uma chamada G.add_node(...) para cada nó
    # "unsupported" (variável cuja construção depende de ordem/composição
    # de linhas dentro de um grupo, ex: um índice sequencial via `bys ...:
    # gen VAR = sum(...)`, incalculável estaticamente) - shape='hexagon'
    # para ficar visualmente diferente de "undocumented" (diamond): o
    # motivo de cada uma ser opaca é diferente (dado ausente da
    # biblioteca vs. lógica incalculável sem os microdados de verdade).
    lines.append("")
    for label in unsupported_nodes:
        lines.append(f"G.add_node({label!r}, shape='hexagon')")

    # Adiciona uma chamada G.add_edge(origem, destino) para cada aresta,
    # traduzindo cada lado ([kind, valor]) em código Python via _render.
    lines.append("")
    for edge in edges:
        lines.append(f"G.add_edge({_render(edge['from'])}, {_render(edge['to'])})")

    # Adiciona, ao final do script, uma função save_graph que converte o
    # grafo networkx em um grafo do pydot (usando o layout do Graphviz,
    # com orientação esquerda->direita e fonte reduzida nos nós) e salva o
    # resultado em um arquivo - o formato da imagem (svg, png, pdf, ...) é
    # decidido pela extensão do nome de arquivo passado, via o método
    # write_{fmt} correspondente do pydot. Mesma função usada em
    # graphs/conected_only_graph.py, graphs/full_graph.py e
    # graphs/question_graph.py, para manter a mesma aparência em todos os
    # grafos gerados.
    lines += [
        "",
        "def save_graph(graph, file_name):",
        "    pydot_graph = nx.nx_pydot.to_pydot(graph)",
        '    pydot_graph.set_rankdir("LR")',
        "",
        "    for node in pydot_graph.get_nodes():",
        '        node.set_fontsize("10")',
        "",
        '    fmt = file_name.rsplit(".", 1)[-1].lower()',
        '    write = getattr(pydot_graph, f"write_{fmt}", None)',
        "    if write is None:",
        '        raise ValueError(f"Unsupported output format {fmt} (expected e.g. pdf, png, svg)")',
        '    write(file_name, prog="dot")',
        "",
        f'save_graph(G, "{year}_out.svg")',
        "",
    ]

    # Garante que a pasta "graphs" exista, e escreve o script gerado no
    # arquivo "graphs/{ano}_graph.py".
    GRAPHS_DIR.mkdir(exist_ok=True)
    out_path = GRAPHS_DIR / f"{year}_graph.py"
    out_path.write_text("\n".join(lines), encoding="utf-8")

    print(
        f"Wrote {out_path} ({len(dict_nodes)} dict nodes, {len(harmonized_nodes)} harmonized nodes, "
        f"{len(plain_nodes)} plain nodes, {len(undocumented_nodes)} undocumented nodes, "
        f"{len(unsupported_nodes)} unsupported nodes, {len(edges)} edges)"
    )


# Este bloco só executa quando o arquivo é rodado diretamente (via
# "python generate_graph.py ..."), não quando é importado por outro módulo.
if __name__ == "__main__":
    main()
