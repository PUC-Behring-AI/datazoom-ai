"""
Gera um script Python "grafo completo" (ex: graphs/full_graph.py) juntando o
conteúdo de vários scripts {ano}_graph.py já gerados por generate_graph.py -
um por ano - em um único grafo networkx.

Diferente de generate_graph.py (que recebe um ano e um JSON de
stata_parser.py para gerar UM script de UM ano), este script recebe
diretamente a lista de caminhos dos scripts {ano}_graph.py já existentes que
devem entrar no grafo final - só os anos passados nessa lista são incluídos,
nenhum outro é descoberto automaticamente.

Como cada {ano}_graph.py injeta as variáveis do seu dicionário no escopo
global sem nenhum prefixo (globals().update(vars(_dictionary))), a mesma
variável Python (ex: "v0201") pode existir em dois anos diferentes
apontando para strings diferentes - por isso este script não pode
simplesmente colar o texto dos arquivos um atrás do outro: ele precisa
reescrever cada chamada G.add_node(...)/G.add_edge(...), prefixando cada
referência de variável com um "apelido" exclusivo do dicionário daquele ano
(ex: "v0201" vira "_dict_1991.v0201"), igual a como o full_graph.py escrito
à mão faz isso manualmente. A reescrita usa a árvore sintática (ast) de cada
arquivo, em vez de um find/replace de texto, para não correr o risco de
alterar por engano o conteúdo de nós "soltos" (cujo texto já vem entre
aspas, sem relação com nenhum dicionário).

Usage:
    python generate_full_graph.py <caminho_de_saida.py> <caminho_do_graph_1.py> [<caminho_do_graph_2.py> ...]

O caminho de saída e pelo menos um caminho de {ano}_graph.py são
obrigatórios.
"""

import ast
import re
import sys
from pathlib import Path

import generate_dictionary

# Diretório raiz do projeto e pasta onde os dicionários (por ano e o
# harmonizado) ficam salvos - usados para reabrir esses arquivos e
# descobrir o conjunto de nomes válidos de cada um.
ROOT = Path(__file__).resolve().parent
DICTIONARIES_DIR = ROOT / "graphs" / "dictionaries"

# Expressão regular que encontra, no texto de um {ano}_graph.py, o nome do
# módulo de dicionário do ano que ele importa (ex:
# "dictionaries.1970_dictionary"), capturando só o ano (dígitos) - assim
# este script descobre de qual ano um arquivo de grafo veio sem que o
# usuário precise informar isso de novo na linha de comando.
_YEAR_IMPORT_RE = re.compile(r"dictionaries\.(\d+)_dictionary")
# Texto usado para detectar se um {ano}_graph.py também importa o
# dicionário harmonizado - generate_graph.py só inclui esse import quando
# existe pelo menos um nó harmonizado naquele ano, então nem todo arquivo
# de grafo tem essa linha.
_HARMONIZED_IMPORT = "dictionaries.harmonized_dictionary"


def _is_graph_call(stmt: ast.stmt) -> bool:
    # Verifica se uma instrução do corpo de um {ano}_graph.py é uma
    # chamada "G.add_node(...)" ou "G.add_edge(...)" - as únicas linhas
    # que realmente queremos copiar para o grafo combinado. Tudo mais
    # nesses arquivos (imports, "G = nx.DiGraph()", a função save_graph e
    # sua chamada final) é responsabilidade deste próprio script gerar uma
    # única vez no arquivo final, não uma vez por ano copiado.
    return (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Call)
        and isinstance(stmt.value.func, ast.Attribute)
        and stmt.value.func.attr in ("add_node", "add_edge")
        and isinstance(stmt.value.func.value, ast.Name)
        and stmt.value.func.value.id == "G"
    )


def _alias_names(call: ast.Call, dict_names: set[str], dict_alias: str, harmonized_names: set[str]) -> None:
    # Percorre os argumentos (posicionais, ex: o próprio nó/aresta, e
    # nomeados, ex: "shape='box'") de uma chamada
    # G.add_node(...)/G.add_edge(...) e, para cada argumento que for uma
    # referência "crua" de variável (ast.Name, ex: "v006") pertencente ao
    # dicionário do ano ou ao dicionário harmonizado, substitui essa
    # referência por um acesso de atributo com o apelido do módulo
    # daquele ano/dicionário (ex: "v006" vira "_dict_1970.v006") - o mesmo
    # padrão usado manualmente em graphs/full_graph.py e
    # graphs/conected_only_graph.py. Nós "soltos" (ast.Constant, uma
    # string já entre aspas) não são tocados, já que não pertencem a
    # nenhum dicionário.
    targets = list(call.args) + [kw.value for kw in call.keywords]
    for i, node in enumerate(targets):
        if not isinstance(node, ast.Name):
            # Não é uma referência de variável (ex: já é uma string entre
            # aspas, um nó "plain"): nada a reescrever neste argumento.
            continue
        if node.id in dict_names:
            alias = dict_alias
        elif node.id in harmonized_names:
            alias = "_harmonized"
        else:
            # Não deveria acontecer - todo nome "cru" usado por
            # generate_graph.py vem de um dos dois dicionários - mas, por
            # segurança, mantém o nome como está em vez de falhar.
            continue
        # Monta o nó AST equivalente a escrever "{alias}.{nome}" (ex:
        # "_dict_1970.v006") no lugar da referência crua original.
        replacement = ast.Attribute(value=ast.Name(id=alias, ctx=ast.Load()), attr=node.id, ctx=ast.Load())
        if i < len(call.args):
            call.args[i] = replacement
        else:
            call.keywords[i - len(call.args)].value = replacement


def main() -> None:
    # Ponto de entrada via linha de comando: "python generate_full_graph.py
    # <caminho_de_saida.py> <caminho_do_graph_1.py> [...]". O caminho de
    # saída e pelo menos um caminho de {ano}_graph.py são obrigatórios -
    # este script não descobre sozinho quais anos/arquivos incluir.
    if len(sys.argv) < 3:
        print(
            "Usage: python generate_full_graph.py <caminho_de_saida.py> "
            "<caminho_do_graph_1.py> [<caminho_do_graph_2.py> ...]"
        )
        raise SystemExit(1)

    output_path = Path(sys.argv[1])
    graph_paths = [Path(p) for p in sys.argv[2:]]

    # Lista (ordenada, sem repetição) dos anos realmente encontrados nos
    # arquivos recebidos - decide quais imports de dicionário de ano
    # entram no cabeçalho do arquivo final. uses_harmonized decide se o
    # import do dicionário harmonizado (compartilhado entre anos) entra
    # também.
    years_seen: list[str] = []
    uses_harmonized = False

    # Linhas de G.add_node(...)/G.add_edge(...) já reescritas (com os
    # apelidos de módulo aplicados), acumuladas na mesma ordem dos
    # arquivos recebidos na linha de comando.
    body_lines: list[str] = []

    for graph_path in graph_paths:
        source = graph_path.read_text(encoding="utf-8")

        # Descobre o ano deste arquivo a partir do import do dicionário
        # que ele contém.
        year_match = _YEAR_IMPORT_RE.search(source)
        if not year_match:
            print(f"Could not find a 'dictionaries.<ano>_dictionary' import in {graph_path}")
            raise SystemExit(1)
        year = year_match.group(1)
        if year not in years_seen:
            years_seen.append(year)
        file_uses_harmonized = _HARMONIZED_IMPORT in source
        uses_harmonized = uses_harmonized or file_uses_harmonized

        # Apelido de módulo exclusivo deste ano (ex: "_dict_1970"), e o
        # conjunto de nomes válidos do dicionário deste ano e (se usado)
        # do dicionário harmonizado, lidos com segurança via AST (mesma
        # função usada pelos outros scripts do pipeline, sem executar o
        # arquivo de dicionário).
        dict_alias = f"_dict_{year}"
        dict_path = DICTIONARIES_DIR / f"{year}_dictionary.py"
        dict_names = set(generate_dictionary.ordered_var_names(dict_path))
        harmonized_names: set[str] = set()
        if file_uses_harmonized:
            harmonized_path = DICTIONARIES_DIR / "harmonized_dictionary.py"
            harmonized_names = set(generate_dictionary.ordered_var_names(harmonized_path))

        # Interpreta o {ano}_graph.py como uma árvore sintática, percorre
        # suas instruções de nível mais externo, mantém só as chamadas
        # G.add_node(...)/G.add_edge(...), reescreve as referências de
        # variável nelas, e converte cada uma de volta em código Python
        # (ast.unparse) para acumular no corpo do arquivo final.
        tree = ast.parse(source)
        body_lines.append(f"\n# {graph_path.name}")
        for stmt in tree.body:
            if not _is_graph_call(stmt):
                continue
            _alias_names(stmt.value, dict_names, dict_alias, harmonized_names)
            body_lines.append(ast.unparse(stmt))

    # Monta o cabeçalho do arquivo final: um import por ano realmente
    # encontrado, mais o import do dicionário harmonizado (uma única vez)
    # se algum dos arquivos recebidos o utilizou, seguido da criação do
    # grafo vazio que vai acumular os nós/arestas de todos os anos.
    lines = ["import importlib", "", "import networkx as nx", ""]
    for year in years_seen:
        lines.append(f'_dict_{year} = importlib.import_module("dictionaries.{year}_dictionary")')
    if uses_harmonized:
        lines.append('_harmonized = importlib.import_module("dictionaries.harmonized_dictionary")')
    lines += ["", "G = nx.DiGraph()"]
    lines += body_lines

    # Mesma função save_graph usada por generate_graph.py e pelos scripts
    # mantidos à mão (conected_only_graph.py, question_graph.py): layout
    # esquerda->direita, fonte reduzida nos nós, formato de saída decidido
    # pela extensão do nome do arquivo. O nome do arquivo de imagem é
    # derivado do nome do próprio arquivo de saída (ex: "full_graph.py"
    # vira "full_graph.svg").
    svg_name = f"{output_path.stem}.svg"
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
        f'save_graph(G, "{svg_name}")',
        "",
    ]

    # Garante que a pasta de destino exista, e escreve o arquivo final.
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(lines), encoding="utf-8")

    print(f"Wrote {output_path} merging {len(graph_paths)} graph file(s) (years: {', '.join(years_seen)})")


# Este bloco só executa quando o arquivo é rodado diretamente (via
# "python generate_full_graph.py ..."), não quando é importado por outro
# módulo.
if __name__ == "__main__":
    main()
