"""
Roda o parsing de um arquivo .ado (via stata_parser.build_chains) e grava
apenas as notas/ressalvas encontradas (Note) na seção correspondente do
arquivo PARSER_NOTES.md - nada de nós, arestas ou script de grafo é escrito
aqui (isso é trabalho de generate_graph.py).

Roda de forma totalmente independente: não lê nenhum arquivo gerado por
stata_parser.py, refazendo seu próprio parsing do zero a partir do
dicionário e do .ado informados.

Usage:
    python parser_notes.py <ano> <caminho_do_dicionario> <caminho_do_ado> <caminho_do_load_censo>

Os quatro argumentos são obrigatórios. O ano é repassado para
build_chains() (usado para rotular nós "undocumented"/"unsupported", que
este script nem grava, e para escolher o bloco certo de load_censo.ado -
mas build_chains() sempre exige os argumentos, então precisam ser
informados aqui também).
"""

import re
import sys
from pathlib import Path

import generate_dictionary
from stata_parser import Note, build_chains

# Diretório raiz do projeto e caminho do arquivo de notas.
ROOT = Path(__file__).resolve().parent
NOTES_PATH = ROOT / "PARSER_NOTES.md"

def _format_note(note: Note) -> str:
    # Formata uma única Note como um item de lista em Markdown.
    # Se a nota tiver um valor específico associado (note.value não é None),
    # inclui "= valor" depois do nome da variável; caso contrário, omite
    # essa parte.
    value_part = f" = {note.value}" if note.value is not None else ""
    return f"- **{note.var}{value_part}:** `{note.statement}` — {note.reason}"


def update_notes_markdown(ado_filename: str, notes: list[Note]) -> None:
    # Atualiza (ou cria) o arquivo PARSER_NOTES.md, substituindo apenas a
    # seção referente a este arquivo .ado específico (identificada por
    # marcadores HTML <!-- BEGIN ... --> / <!-- END ... -->), preservando o
    # resto do conteúdo do arquivo (incluindo seções de outros anos/arquivos
    # .ado já processados anteriormente). Só é chamada quando `notes` não
    # está vazia (mantendo o comportamento já existente).

    # Separa as notas em dois grupos: valores excluídos (kind == "excluded")
    # e ressalvas/valores mantidos com ressalva (kind == "caveat").
    excluded = [n for n in notes if n.kind == "excluded"]
    caveats = [n for n in notes if n.kind == "caveat"]

    # Monta o conteúdo (em linhas) da seção deste arquivo .ado.
    section_lines = [f"## `{ado_filename}`", ""]
    if excluded:
        section_lines += ["### Excluded values", ""]
        section_lines += [_format_note(n) for n in excluded]
        section_lines.append("")
    if caveats:
        section_lines += ["### Caveats (kept, but may not hold for every record)", ""]
        section_lines += [_format_note(n) for n in caveats]
        section_lines.append("")
    # Junta as linhas em um único texto, removendo espaços/linhas em branco
    # sobrando no final e garantindo exatamente uma quebra de linha final.
    section = "\n".join(section_lines).rstrip() + "\n"

    # Marcadores que delimitam o início e o fim da seção deste arquivo .ado
    # dentro do Markdown - permitem localizar e substituir só essa parte em
    # execuções futuras.
    begin_marker = f"<!-- BEGIN {ado_filename} -->"
    end_marker = f"<!-- END {ado_filename} -->"
    block = f"{begin_marker}\n{section}{end_marker}\n"

    if NOTES_PATH.exists():
        # Arquivo já existe: lê o conteúdo atual para poder atualizar só a
        # seção relevante.
        text = NOTES_PATH.read_text(encoding="utf-8")
    else:
        # Arquivo ainda não existe: monta o conteúdo inicial, com um título,
        # um parágrafo introdutório, e a seção de bugs conhecidos
        # encontrados manualmente (escrita uma única vez).
        text = (
            "# Parser Notes\n\n"
            "Findings from `stata_parser.py`'s analysis of the `.ado` harmonization "
            "files: raw values it excluded because no single correct target value "
            "exists, and cases it kept as an approximation because the true target "
            "depends on data the parser doesn't track. These reflect the `.ado` "
            "files' own logic (or their gaps), not parser bugs - the `.ado` files "
            "are not changed.\n\n"
        )

    # Monta uma expressão regular que encontra o bloco COMPLETO (do marcador
    # de início ao de fim, incluindo tudo no meio) referente a este arquivo
    # .ado, caso ele já exista no texto atual. re.escape evita que
    # caracteres especiais nos marcadores (improvável, mas por segurança)
    # quebrem a regex. re.DOTALL faz o "." também casar com quebras de linha,
    # já que o bloco ocupa várias linhas.
    pattern = re.compile(re.escape(begin_marker) + r".*?" + re.escape(end_marker) + r"\n?", re.DOTALL)
    if pattern.search(text):
        # Já existe uma seção para este arquivo .ado: substitui o bloco
        # inteiro pelo novo conteúdo recém-calculado.
        text = pattern.sub(block, text)
    else:
        # Ainda não existe seção para este arquivo: acrescenta o novo bloco
        # ao final do texto (com uma linha em branco de separação).
        text = text.rstrip() + "\n\n" + block

    # Escreve o conteúdo atualizado de volta no arquivo.
    NOTES_PATH.write_text(text, encoding="utf-8")


def main() -> None:
    # Ponto de entrada via linha de comando: "python parser_notes.py <ano>
    # <caminho_do_dicionario> <caminho_do_ado> <caminho_do_load_censo>".
    # Os quatro argumentos são obrigatórios - este script não tenta
    # descobrir sozinho qual ano, dicionário, .ado ou load_censo.ado usar,
    # e roda de forma independente de stata_parser.py (não lê nenhum
    # arquivo gerado por ele).
    if len(sys.argv) != 5:
        print("Usage: python parser_notes.py <ano> <dictionary_path> <ado_path> <load_censo_path>")
        raise SystemExit(1)

    year = int(sys.argv[1])
    dictionary_path = Path(sys.argv[2])
    ado_path = Path(sys.argv[3])
    load_censo_path = Path(sys.argv[4])

    # Monta o domínio de valores rastreáveis por variável bruta a partir do
    # dicionário informado, e roda a análise completa do .ado - igual ao
    # que stata_parser.py faz, mas aqui só nos interessa a lista de notas.
    # Não precisamos informar harmonized_names (fica no valor padrão,
    # conjunto vazio), já que isso só afeta como os nós são rotulados no
    # JSON, algo que este script nem gera.
    dict_vars = generate_dictionary.dict_vars_from_dictionary(dictionary_path)
    _edges, _plain_nodes, _harmonized_nodes, _undocumented_nodes, _unsupported_nodes, _tainted_vars, notes = build_chains(
        ado_path, year, dict_vars, load_censo_path=load_censo_path
    )

    if notes:
        # Só atualiza o Markdown quando há notas para registrar - mantendo
        # o comportamento já existente (seções vazias não são limpas
        # automaticamente).
        update_notes_markdown(ado_path.name, notes)
        excluded = sum(1 for n in notes if n.kind == "excluded")
        caveats = sum(1 for n in notes if n.kind == "caveat")
        print(f"Parsed {ado_path}: {excluded} excluded value(s), {caveats} caveat(s).")
        print(f"Updated {NOTES_PATH} (section '{ado_path.name}').")
    else:
        print(f"Parsed {ado_path}: no notes found. {NOTES_PATH} left unchanged.")


# Este bloco só executa quando o arquivo é rodado diretamente (via
# "python parser_notes.py ..."), não quando é importado por outro módulo.
if __name__ == "__main__":
    main()
