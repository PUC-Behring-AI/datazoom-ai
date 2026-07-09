"""
Gera graphs/dictionaries/harmonized_dictionary.py a partir do arquivo Excel
"Dicionário de Variáveis Compatibilizadas" (uma aba por tipo de registro:
pessoa e domicílio). Cada aba tem um bloco de linhas por variável: a
primeira linha do bloco traz o nome da variável (coluna A) e sua descrição/
label (colunas B-C); as linhas seguintes do mesmo bloco (com a coluna A em
branco, indicando continuação da mesma variável) trazem uma categoria por
linha, com o código na coluna "Tipo" (D) e o texto em português na coluna
"Categorias" (E).

Variáveis sem nenhuma categoria numérica (ex: "ano", "UF", campos
contínuos/identificadores) ou cujo código é uma faixa (ex: "11 a 53",
"30-98", usado por variáveis como código de UF/país de nascimento) não
geram entradas - não há como expressar um valor único a partir de uma
faixa aberta.

Usage:
    python generate_harmonized_dictionary.py <caminho_do_xlsx>

O caminho do arquivo é obrigatório - este script não tenta descobrir
sozinho onde o arquivo está.
"""

import sys
from pathlib import Path

import openpyxl

# Diretório raiz do projeto (pasta que contém este próprio arquivo).
ROOT = Path(__file__).resolve().parent

# Nomes das abas do arquivo Excel que contêm variáveis compatibilizadas
# (a terceira aba, "cod paises", é uma tabela de apoio para códigos de
# país e não segue o mesmo formato de bloco-por-variável).
_SHEETS = ["Pessoa (individual)", "Domicílio (Household)"]


def _extract_entries(ws) -> list[tuple[str, str, str]]:
    # Percorre as linhas de dados da aba (a partir da linha 3: a linha 1 é
    # o título mesclado do topo, a linha 2 é o cabeçalho das colunas), e
    # devolve uma lista de (nome_da_variavel, codigo, texto) - uma entrada
    # por categoria válida encontrada.
    entries: list[tuple[str, str, str]] = []
    # Guarda o nome da variável do bloco atual, "preenchido para baixo"
    # sempre que a coluna A vier em branco (indicando que a linha é a
    # continuação do bloco da variável anterior, e não uma variável nova).
    current_var = None
    for row in ws.iter_rows(min_row=3, max_col=6, values_only=True):
        nome, desc, label, tipo, cat_pt, cat_en = row
        if nome is not None:
            nome = str(nome).strip()
            if desc is None and label is None and tipo is None and cat_pt is None:
                # Linha de "cabeçalho de seção" (ex: "CARACTERÍSTICAS
                # PESSOAIS (INDIVIDUAL CHARACTERISTICS)") - só um separador
                # visual entre grupos de variáveis, sem dados de verdade.
                current_var = None
                continue
            current_var = nome
        if current_var is None or tipo is None or cat_pt is None:
            # Sem variável de bloco ativa, ou linha sem código/categoria
            # (variável sem categorias discretas, ex: campos numéricos
            # contínuos como identificadores): nada a extrair desta linha.
            continue
        try:
            # "Tipo" normalmente é um código numérico (às vezes armazenado
            # como float, ex: 1.0). Algumas variáveis usam uma faixa como
            # "11 a 53" ou "30-98" em vez de uma lista discreta de códigos
            # - int(float(...)) levanta ValueError para esses casos, e a
            # linha é ignorada (não há valor único a extrair de uma faixa).
            code = str(int(float(tipo)))
        except (TypeError, ValueError):
            continue
        text = str(cat_pt).strip()
        entries.append((current_var, code, text))
    return entries


def main():
    # O caminho do arquivo .xlsx é obrigatório - não há busca automática
    # por um arquivo padrão em lugar nenhum.
    if len(sys.argv) != 2:
        print("Usage: python generate_harmonized_dictionary.py <caminho_do_xlsx>")
        raise SystemExit(1)
    xlsx_path = Path(sys.argv[1])

    # data_only=True lê os valores já calculados das células (não usamos
    # fórmulas aqui, mas é mais seguro caso alguma célula tenha uma).
    wb = openpyxl.load_workbook(xlsx_path, data_only=True)

    # values_by_var: {nome_da_variavel: {codigo: texto}} - um dicionário
    # aninhado em vez de uma lista simples, para que entradas repetidas (a
    # mesma variável/código aparecendo mais de uma vez - seja duas vezes na
    # mesma aba, seja uma vez em cada aba, como acontece com algumas
    # variáveis do arquivo) sejam resolvidas automaticamente pela ÚLTIMA
    # ocorrência processada (sobrescrevendo a anterior no dicionário),
    # processando as abas sempre na mesma ordem (_SHEETS).
    values_by_var: dict[str, dict[str, str]] = {}
    # Lista separada só para lembrar a ordem em que cada variável apareceu
    # pela primeira vez (dicionários Python preservam ordem de inserção,
    # mas queremos a ordem da PRIMEIRA aparição, não mexer nela em
    # reaparições posteriores da mesma variável).
    order: list[str] = []

    for sheet_name in _SHEETS:
        ws = wb[sheet_name]
        for var, code, text in _extract_entries(ws):
            if var not in values_by_var:
                values_by_var[var] = {}
                order.append(var)
            values_by_var[var][code] = text

    # Monta um bloco de linhas de código por variável (uma linha por
    # código/valor), na mesma convenção usada pelos outros arquivos de
    # dicionário: "{variavel}_{codigo} = '{variavel}.{codigo}\n{texto}'".
    # Diferente dos dicionários por ano, aqui não há prefixo de ano (a
    # variável harmonizada, por definição, não pertence a um ano
    # específico).
    blocks = []
    for var in order:
        # Primeira linha do bloco: um nó "hub" para a variável harmonizada
        # inteira (sem nenhum valor específico, e por isso sem "\n" +
        # texto - só o próprio nome da variável). Esse nó vira o fim da
        # nova camada "variáveis harmonizadas" no grafo final: uma aresta
        # liga cada um dos valores dessa variável a esse hub (ex:
        # cond_ocup_1 -> cond_ocup).
        lines = [f"{var} = '{var}'"]
        lines += [f"{var}_{code} = '{var}.{code}\\n{text}'" for code, text in values_by_var[var].items()]
        blocks.append("\n".join(lines))

    # Junta os blocos com uma linha em branco entre cada um, igual aos
    # outros arquivos de dicionário gerados neste projeto.
    output = "\n\n".join(blocks) + "\n"

    out_path = ROOT / "graphs" / "dictionaries" / "harmonized_dictionary.py"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(output, encoding="utf-8")

    total_entries = sum(len(v) for v in values_by_var.values())
    print(f"Wrote {len(order)} variables ({total_entries} value entries) to {out_path}")


if __name__ == "__main__":
    main()
