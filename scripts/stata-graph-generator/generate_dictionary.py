import ast
import sys
from pathlib import Path

from dzai.census_br import CensusBR

# Diretório raiz do projeto: pega o caminho absoluto deste arquivo
# (__file__) e sobe um nível (.parent) para obter a pasta que o contém.
# Assim os caminhos de saída funcionam independente de onde o script for
# executado (não dependem do diretório de trabalho atual).
ROOT = Path(__file__).resolve().parent


def var_sort_key(label: str) -> int:
    # `label` vem no formato "1980.v198" (ano.código da variável).
    # label.split(".", 1)[1] pega tudo depois do primeiro ponto: "v198".
    # [1:] remove o "v" inicial, sobrando "198".
    # int(...) converte para número inteiro (198).
    # Isso permite ordenar as variáveis numericamente (v198 antes de v201)
    # em vez de alfabeticamente (o que colocaria "v198" depois de "v19"
    # incorretamente, por exemplo).
    return int(label.split(".", 1)[1][1:])


def item_sort_key(item):
    # Define a ordem dos valores/categorias de uma variável ao ordenar:
    # - Se o item tem um rótulo numérico normal (label != ""), devolve a
    #   tupla (0, número). O "0" garante que esses itens venham antes dos
    #   itens sem rótulo, e o número ordena os valores entre si (1, 3, 5...).
    # - Se o item não tem rótulo (label == "", geralmente representando uma
    #   categoria "não aplicável"/em branco), devolve (1, 0). Como "1" é
    #   maior que "0", esse item sempre fica por último na ordenação.
    return (0, int(item.label)) if item.label != "" else (1, 0)


def ordered_var_names(dictionary_path: Path) -> list[str]:
    # Lê o arquivo de dicionário (ex: 1980_dictionary.py) e extrai, na
    # ordem em que aparecem no arquivo, os nomes de todas as variáveis
    # Python definidas nele (ex: "v198_1", "v198_3", ...), SEM executar o
    # código do arquivo (usando apenas a árvore sintática/AST, por
    # segurança e por não precisar avaliar os valores).

    # Interpreta o texto do arquivo como uma árvore sintática Python (AST),
    # sem executá-lo.
    tree = ast.parse(dictionary_path.read_text(encoding="utf-8"))
    names = []
    # Percorre os "nós" de primeiro nível do arquivo (cada instrução no
    # nível mais externo, uma por linha neste caso).
    for node in tree.body:
        # Verifica se o nó é uma atribuição simples (ex: "v198_1 = '...'")
        # com exatamente um alvo, e que esse alvo é um nome simples de
        # variável (e não, por exemplo, uma atribuição a um índice ou
        # atributo).
        if isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name):
            names.append(node.targets[0].id)
    return names


def group_by_variable(names: list[str]) -> list[list[str]]:
    # Agrupa a lista de nomes de variáveis (ex: ["v198_1", "v198_3",
    # "v198_5", "v201_1", ...]) em sublistas, uma para cada variável-base
    # (ex: [["v198_1", "v198_3", "v198_5"], ["v201_1"], ...]), assumindo que
    # nomes da mesma variável aparecem em sequência (o que é garantido pela
    # forma como os dicionários são gerados).
    groups: list[list[str]] = []
    for name in names:
        # O "código da variável" é tudo antes do ÚLTIMO "_" no nome, ex:
        # "v198_1".rsplit("_", 1)[0] == "v198". rsplit com maxsplit=1 divide
        # a partir da direita, então funciona mesmo se o nome da variável
        # em si contiver "_" (o sufixo do valor é sempre a última parte).
        var_code = name.rsplit("_", 1)[0]
        # Se já existe um grupo em andamento (groups não está vazio) e o
        # código da variável do último grupo é igual ao deste nome, este
        # nome pertence ao mesmo grupo: adiciona a ele.
        if groups and groups[-1][0].rsplit("_", 1)[0] == var_code:
            groups[-1].append(name)
        else:
            # Caso contrário, começa um novo grupo com este nome.
            groups.append([name])
    return groups


def dict_vars_from_names(names: list[str]) -> dict[str, list[str]]:
    # A partir da lista completa de nomes de variáveis de um dicionário
    # (ex: ["v198", "v198_1", "v198_3", "v198_NA", ...] - "v198" sozinho é
    # o nó "hub" que representa a variável inteira, sem nenhum valor
    # específico), monta o "domínio" de valores rastreáveis por variável
    # bruta, no formato que stata_parser.build_chains espera:
    # {codigo_da_variavel: [sufixos_de_valor]}. Duas entradas são excluídas
    # da lista de sufixos: as terminadas em "_NA" (sem código numérico,
    # representando "não aplicável", que não é um código Stata real que
    # possa ser recodificado) e o próprio nome "puro" da variável (o nó
    # hub, que não representa nenhum valor - é o nó "pai" de todos eles).
    groups = group_by_variable(names)
    dict_vars: dict[str, list[str]] = {}
    for group in groups:
        var_code = group[0].rsplit("_", 1)[0]
        suffixes = [
            name.rsplit("_", 1)[1]
            for name in group
            if name != var_code and not name.endswith("_NA")
        ]
        dict_vars[var_code] = suffixes
    return dict_vars


def dict_vars_from_dictionary(dictionary_path: Path) -> dict[str, list[str]]:
    # Função de conveniência: lê o arquivo de dicionário indicado e já
    # devolve diretamente o dict_vars pronto (sem o chamador precisar
    # passar por ordered_var_names manualmente), para quem só precisa do
    # domínio de valores e não da lista bruta de nomes.
    return dict_vars_from_names(ordered_var_names(dictionary_path))


def main():
    # Lê o ano a partir do primeiro argumento de linha de comando.
    # Este argumento é obrigatório - não há valor padrão - então, se
    # nenhum argumento foi passado, mostra a forma correta de uso e
    # encerra o programa com código de saída 1 (indicando erro).
    if len(sys.argv) < 2:
        print("Usage: python generate_dictionary.py <ano>")
        raise SystemExit(1)
    year = int(sys.argv[1])
    # Cria a instância da biblioteca que dá acesso às coleções de variáveis.
    census = CensusBR()
    # Busca dinamicamente o atributo "V{ano}" do objeto census (ex: "V1980").
    # getattr é necessário porque o nome do atributo é montado em tempo de
    # execução (não dá para escrever "census.V1980" literalmente, já que o
    # ano é uma variável).
    collection = getattr(census, f"V{year}")

    # Ordena as variáveis da coleção (que originalmente é um "set", sem
    # ordem garantida) pelo código numérico, usando a função var_sort_key
    # definida acima como critério de ordenação.
    variables = sorted(collection, key=lambda v: var_sort_key(v.label))

    # Lista que vai acumular um "bloco" de texto (várias linhas de código
    # Python) para cada variável. No arquivo final, cada bloco fica separado
    # dos outros por uma linha em branco.
    blocks = []
    # Percorre cada variável (já em ordem numérica).
    for var in variables:
        # var.label é algo como "1980.v198". Pegamos apenas a parte depois
        # do primeiro ponto ("v198"), ou seja, o código da variável sem o
        # prefixo do ano.
        var_code = var.label.split(".", 1)[1]
        # Lista de linhas de código (uma por valor/categoria possível desta
        # variável) que, juntas, formam o bloco desta variável.
        lines = []
        # Primeira linha do bloco: um nó "hub" para a variável inteira (sem
        # nenhum valor específico, e por isso sem "\n" + texto - só o
        # rótulo "{ano}.{código}"). Esse nó vira o início da nova camada
        # "variáveis originais do censo" no grafo final: uma aresta liga
        # esse hub a cada um dos seus valores (ex: v198 -> v198_1).
        lines.append(f"{var_code} = '{year}.{var_code}'")
        # Percorre os valores possíveis da variável (var.items), já
        # ordenados pela função item_sort_key definida acima.
        for item in sorted(var.items, key=item_sort_key):
            if item.label == "":
                # Valor "em branco": representa uma categoria sem código
                # numérico no codebook original (tipicamente "não
                # aplicável"). Usamos "." como valor dentro da string
                # gerada, e "NA" como sufixo do nome da variável Python
                # (já que "." sozinho não seria um identificador Python
                # válido).
                value_label = "."
                name_suffix = "NA"
            else:
                # Valor normal: o próprio rótulo (ex: "1", "3") é usado
                # tanto dentro da string quanto no nome da variável Python.
                value_label = item.label
                name_suffix = item.label
            # Monta o nome da variável Python que vai guardar este valor
            # específico, ex: "v198_1", "v198_3", "v198_NA".
            var_name = f"{var_code}_{name_suffix}"
            # Monta o conteúdo da string que a variável vai receber, no
            # formato "{ano}.{código}.{valor}\n{texto}".
            # Atenção ao "\\n" (barra invertida duplicada): isso escreve,
            # no arquivo .py gerado, os dois caracteres literais "\" e "n"
            # (e não uma quebra de linha real). O motivo é que, quando esse
            # arquivo gerado for executado como código Python, o
            # interpretador vai ler esse "\n" dentro da string com aspas
            # simples e convertê-lo em uma quebra de linha (\n) de verdade
            # dentro do valor da variável.
            string_value = f"{year}.{var_code}.{value_label}\\n{item.text}"
            # Adiciona a linha completa "nome_da_variavel = 'valor'" à
            # lista de linhas deste bloco.
            lines.append(f"{var_name} = '{string_value}'")
        # Junta todas as linhas do bloco desta variável com quebras de
        # linha simples (uma atribuição por linha) e adiciona o bloco
        # completo (como uma única string) à lista de blocos.
        blocks.append("\n".join(lines))

    # Junta todos os blocos de variáveis, colocando uma linha em branco
    # entre cada um ("\n\n" = quebra de linha dupla), e adiciona uma quebra
    # de linha final ao conteúdo completo do arquivo.
    output = "\n\n".join(blocks) + "\n"

    # Monta o caminho do arquivo de saída: ROOT/graphs/dictionaries/{ano}_dictionary.py
    out_path = ROOT / "graphs" / "dictionaries" / f"{year}_dictionary.py"
    # Garante que a pasta de destino (e quaisquer pastas intermediárias que
    # ainda não existam) seja criada antes de escrever o arquivo.
    # exist_ok=True evita erro caso a pasta já exista.
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # Escreve o conteúdo gerado no arquivo, usando codificação UTF-8 para
    # preservar corretamente acentos e caracteres especiais do português.
    out_path.write_text(output, encoding="utf-8")
    # Imprime uma mensagem de confirmação no console, informando quantas
    # variáveis foram processadas e onde o arquivo foi salvo.
    print(f"Wrote {len(variables)} variable blocks to {out_path}")


# Este bloco só é executado quando o arquivo é rodado diretamente (via
# "python generate_dictionary.py"), e não quando é importado como módulo
# por outro script.
if __name__ == "__main__":
    main()
