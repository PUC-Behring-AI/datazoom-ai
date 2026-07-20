from conected_only_graph import G

import networkx as nx

from dzai.census_br import CensusBR
    
    
census = CensusBR()

# Camada 1 (primeira): hubs de variável bruta (ex: v006, shape "box") OU
# variáveis "undocumented" (shape "diamond") que nunca são destino de
# nenhuma aresta (in_degree == 0) - ambas são pontos de PARTIDA de uma
# cadeia de harmonização. Um nó "diamond" com in_degree == 0 é a primeira
# referência a uma variável ausente do dicionário do ano (ver Padrão Novo
# #1 em PARSER_IMPROVEMENT_PLAN.md) - alguns hubs finais (ex: "religiao",
# "set_ativ_hab") só são alcançáveis a partir de um desses, nunca de um hub
# "box" bruto, então precisam entrar aqui também para aparecerem em N.
first_layer = [
    node for node, data in G.nodes(data=True)
    if data.get('shape') in ('box', 'diamond') and G.in_degree(node) == 0
]

# Camada 2 (última): hubs de variável harmonizada (ex: cond_ocup) - nós
# "box" que nunca são origem de nenhuma aresta (out_degree == 0), já que
# eles ficam no fim da cadeia de harmonização.
last_layer_set = {
    node for node, data in G.nodes(data=True)
    if data.get('shape') == 'box' and G.out_degree(node) == 0
}

N = nx.DiGraph()

for hub in first_layer:
    # Preserva o shape original do nó (box ou diamond) em N, para
    # continuar distinguindo visualmente uma origem "dict" confiável de
    # uma origem "undocumented" (ver first_layer acima).
    N.add_node(hub, shape=G.nodes[hub]['shape'])
    # nx.descendants(G, hub) dá todo nó alcançável a partir de `hub` por
    # qualquer caminho em G, não só os vizinhos diretos - intersectar com
    # last_layer_set encontra os hubs harmonizados que essa variável bruta
    # alcança, pulando todos os nós intermediários da cadeia.
    reached_hubs = nx.descendants(G, hub) & last_layer_set
    for target in reached_hubs:
        N.add_node(target, shape='box')
        N.add_edge(hub, target)

for node in last_layer_set:
    variables = nx.ancestors(N, node)
    for v in variables:
        if N.nodes[v].get('shape') != 'box':
            # v é uma origem "undocumented" (shape "diamond"): por
            # definição, essa variável não existe na coleção do
            # dzai/CensusBR (é exatamente por isso que virou "undocumented"
            # no grafo) - census.V(v) lançaria KeyError, então pula. Ela já
            # cumpriu seu papel de permitir que este hub aparecesse em N.
            content = v + '\n'
        else:
            content = census.V(v).to_markdown()
        with open(f"{node}.md", "a", encoding="utf-8") as file:
            file.write(content)
            file.write('\n')
    

def save_graph(graph, file_name):
    pydot_graph = nx.nx_pydot.to_pydot(graph)
    pydot_graph.set_rankdir("LR")

    for node in pydot_graph.get_nodes():
        node.set_fontsize("10")

    fmt = file_name.rsplit(".", 1)[-1].lower()
    write = getattr(pydot_graph, f"write_{fmt}", None)
    if write is None:
        raise ValueError(f"Unsupported output format {fmt} (expected e.g. pdf, png, svg)")
    write(file_name, prog="dot")


save_graph(N, "question_graph.svg")
