# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""
md_to_json.py
Converte arquivos Markdown de questionários para JSON estruturado.

Uso:
    # Converter uma pasta específica:
    python md_to_json.py --input ./1991

    # Converter várias pastas recursivamente:
    python md_to_json.py --input ./data --recursive

    # Especificar pasta de saída:
    python md_to_json.py --input ./data --recursive --output ./output
"""

import re
import json
import argparse
from pathlib import Path


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

def parse_header(line: str) -> dict:
    """
    Extrai label, text e referências de footnote do cabeçalho.
    Ex: '# 2.05 TIPO [^1] [^2]'
        -> { label: 2.05, text: "TIPO", footnote_refs: [1, 2] }
    """
    # Remove o '#' inicial e espaços
    content = line.lstrip("#").strip()

    # Coleta referências de footnote [^N]
    footnote_refs = [int(m) for m in re.findall(r"\[\^(\d+)\]", content)]

    # Remove as referências do texto
    content = re.sub(r"\[\^\d+\]", "", content).strip()

    # Primeiro token é o label (ex: 2.05), o resto é o texto
    parts = content.split(None, 1)
    if len(parts) < 2:
        raise ValueError(f"Cabeçalho inválido (esperado '<label> <texto>'): '{line}'")

    raw_label = parts[0]
    text = parts[1].strip()

    # Converte label para int ou float
    try:
        label = int(raw_label) if "." not in raw_label else float(raw_label)
    except ValueError:
        label = raw_label  # mantém como string se não for numérico

    return {"label": label, "text": text, "footnote_refs": footnote_refs}


def parse_answer(line: str) -> dict | None:
    """
    Extrai label, text e comment de uma linha de resposta.
    Suporta os seguintes formatos de label:
        * 1 - Texto          (número + hífen)
        * (1) Texto          (número entre parênteses)
        * 1. Texto           (número + ponto)
        * 1 Texto            (número + espaço, sem separador)

    Comentário inline no final:  * 2 - Rural [Inclui sítios e fazendas]
    Se não houver label numérico, label fica null.
    """
    # Deve começar com '* '
    if not line.startswith("* "):
        return None

    content = line[2:].strip()

    # Extrai comentário inline [...] no final da linha
    comment = None
    inline_match = re.search(r"\[([^\]^][^\]]*)\]\s*$", content)
    if inline_match:
        comment = inline_match.group(1).strip()
        content = content[: inline_match.start()].strip()

    # Tenta cada padrão de label em ordem de especificidade
    LABEL_PATTERNS = [
        r"^\((\d+)\)\s+(.+)$",          # (1) Texto
        r"^(\d+)\s*[-–—]\s*(.+)$",      # 1 - Texto  /  1 – Texto
        r"^(\d+)\.\s+(.+)$",            # 1. Texto
        r"^(\d+)\s+(.+)$",              # 1 Texto
    ]

    for pattern in LABEL_PATTERNS:
        m = re.match(pattern, content)
        if m:
            return {
                "label": int(m.group(1)),
                "text": m.group(2).strip(),
                "comment": comment,
            }

    # Nenhum label numérico encontrado — mantém o texto completo com label null
    if content:
        return {
            "label": None,
            "text": content,
            "comment": comment,
        }

    return None


def parse_footnote(line: str) -> tuple[int, str] | None:
    """
    Extrai índice e texto de um footnote.
    Ex: '[^1]: Texto do comentário'  ->  (1, 'Texto do comentário')
    """
    match = re.match(r"^\[\^(\d+)\]:\s*(.+)$", line.strip())
    if match:
        return int(match.group(1)), match.group(2).strip()
    return None


def parse_markdown(content: str, year: int) -> dict:
    """
    Faz o parse completo de um arquivo markdown e retorna o dicionário JSON.
    """
    lines = content.splitlines()

    header_data = None
    answers = []
    footnotes = {}  # { índice: texto }

    for line in lines:
        stripped = line.strip()

        if not stripped:
            continue

        # Cabeçalho
        if stripped.startswith("#"):
            header_data = parse_header(stripped)
            continue

        # Footnote
        fn = parse_footnote(stripped)
        if fn:
            footnotes[fn[0]] = fn[1]
            continue

        # Resposta
        answer = parse_answer(stripped)
        if answer:
            answers.append(answer)

    if header_data is None:
        raise ValueError("Nenhum cabeçalho (#) encontrado no arquivo.")

    # Monta array de comments da questão na ordem dos footnotes referenciados
    comments = [
        footnotes[ref]
        for ref in header_data["footnote_refs"]
        if ref in footnotes
    ]
    # Inclui footnotes que existem no arquivo mas não foram referenciados no cabeçalho
    extra = [v for k, v in sorted(footnotes.items()) if k not in header_data["footnote_refs"]]
    comments.extend(extra)

    return {
        "year": year,
        "label": header_data["label"],
        "text": header_data["text"],
        "answers": answers,
        "comments": comments if comments else [],
    }


# ---------------------------------------------------------------------------
# I/O
# ---------------------------------------------------------------------------

def year_from_path(path: Path) -> int | None:
    """
    Tenta extrair o ano de 4 dígitos do nome da pasta pai.
    Retorna None se não encontrar.
    """
    for part in reversed(path.parts):
        match = re.fullmatch(r"(\d{4})", part)
        if match:
            return int(match.group(1))
    return None


def convert_file(md_path: Path, output_dir: Path | None = None) -> Path:
    """
    Converte um único arquivo .md para .json.
    Salva na mesma pasta do .md (ou em output_dir se fornecido).
    Retorna o caminho do arquivo JSON gerado.
    """
    year = year_from_path(md_path)
    if year is None:
        raise ValueError(
            f"Não foi possível determinar o ano a partir do caminho: {md_path}\n"
            "Certifique-se de que o arquivo está dentro de uma pasta com nome de 4 dígitos (ex: 1991/)."
        )

    content = md_path.read_text(encoding="utf-8")
    data = parse_markdown(content, year)

    dest_dir = output_dir if output_dir else md_path.parent
    dest_dir.mkdir(parents=True, exist_ok=True)

    json_path = dest_dir / (md_path.stem + ".json")
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

    return json_path


def convert_directory(input_dir: Path, output_dir: Path | None, recursive: bool) -> list[Path]:
    """
    Converte todos os arquivos .md em input_dir.
    Se recursive=True, percorre subpastas também.
    """
    pattern = "**/*.md" if recursive else "*.md"
    md_files = sorted(input_dir.glob(pattern))

    if not md_files:
        print(f"Nenhum arquivo .md encontrado em: {input_dir}")
        return []

    generated = []
    errors = []

    for md_file in md_files:
        # Mantém a estrutura de pastas relativa dentro de output_dir
        if output_dir:
            relative = md_file.relative_to(input_dir)
            dest = output_dir / relative.parent
        else:
            dest = None

        try:
            json_path = convert_file(md_file, dest)
            print(f"  ✓  {md_file}  →  {json_path}")
            generated.append(json_path)
        except Exception as e:
            print(f"  ✗  {md_file}  →  ERRO: {e}")
            errors.append((md_file, e))

    print(f"\nConcluído: {len(generated)} convertido(s), {len(errors)} erro(s).")
    return generated


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Converte arquivos Markdown de questionários para JSON.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument(
        "--input", "-i",
        required=True,
        type=Path,
        help="Pasta de entrada (ou arquivo .md único).",
    )
    p.add_argument(
        "--output", "-o",
        type=Path,
        default=None,
        help="Pasta de saída. Se omitido, salva ao lado de cada .md.",
    )
    p.add_argument(
        "--recursive", "-r",
        action="store_true",
        help="Percorre subpastas recursivamente.",
    )
    return p


def main():
    args = build_parser().parse_args()
    input_path: Path = args.input

    if input_path.is_file():
        if input_path.suffix.lower() != ".md":
            print(f"Erro: '{input_path}' não é um arquivo .md.")
            return
        try:
            json_path = convert_file(input_path, args.output)
            print(f"✓ Gerado: {json_path}")
        except Exception as e:
            print(f"✗ Erro ao converter '{input_path}': {e}")

    elif input_path.is_dir():
        convert_directory(input_path, args.output, recursive=args.recursive)

    else:
        print(f"Erro: '{input_path}' não existe.")


if __name__ == "__main__":
    main()
