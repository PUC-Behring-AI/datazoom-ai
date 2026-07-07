#!/usr/bin/env python3
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Generate markdown files for PNAD-BR from table-based PDFs (1992-1999)."""

import os
import re
import sys
import unicodedata

import pdfplumber

from dzai import Variable

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 1992

# Map year → (dom_pdf, pess_pdf)
PDF_MAP = {
    1992: ('docs/pnad_br/1992_1995/dicionario_1992_1995_dom.pdf',
           'docs/pnad_br/1992_1995/dicionario_1992_1995_pess.pdf'),
    1993: ('docs/pnad_br/1992_1995/dicionario_1992_1995_dom.pdf',
           'docs/pnad_br/1992_1995/dicionario_1992_1995_pess.pdf'),
    1995: ('docs/pnad_br/1992_1995/dicionario_1992_1995_dom.pdf',
           'docs/pnad_br/1992_1995/dicionario_1992_1995_pess.pdf'),
    1996: ('docs/pnad_br/1996/dicionario_1996_1997_dom.pdf',
           'docs/pnad_br/1996/dicionario_1996_pess.pdf'),
    1997: ('docs/pnad_br/1996/dicionario_1996_1997_dom.pdf',
           'docs/pnad_br/1997/dicionario_1997_pess.pdf'),
    1998: ('docs/pnad_br/1998/dicionario_1998_1999_dom.pdf',
           'docs/pnad_br/1998/dicionario_1998_pess.pdf'),
    1999: ('docs/pnad_br/1998/dicionario_1998_1999_dom.pdf',
           'docs/pnad_br/1999/dicionario_1999_pess.pdf'),
}

OUT_DIR = f'dzai/pnad_br/data/{YEAR}'

RE_CODE = re.compile(r'\b(V\s*\d{3,}|UF|CONTROL[E]?)\b')


def slugify(text: str) -> str:
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    text = text.lower()
    text = re.sub(r'[^\w\s-]', '', text)
    text = re.sub(r'[\s_]+', '-', text)
    return text.strip('-')


def extract_code(cell: str | None) -> str | None:
    if not cell:
        return None
    m = RE_CODE.search(str(cell))
    return m.group(1).replace(' ', '') if m else None


def clean_nome(cell: str | None) -> str:
    if not cell:
        return ''
    text = str(cell).strip()
    # Strip leading quesito number (e.g. "4\nTipo...")
    text = re.sub(r'^\d+\s*\n', '', text)
    # Normalize internal line breaks (PDF wrapping)
    text = re.sub(r'\s*\n\s*', ' ', text)
    return text.strip()


def merge_wrapped(lines: list[str]) -> list[str]:
    """Merge description lines that start with lowercase (PDF line wrapping)."""
    merged: list[str] = []
    for line in lines:
        if line and line[0].islower() and merged:
            merged[-1] = merged[-1] + ' ' + line
        else:
            merged.append(line)
    return merged


def parse_row_cats(cat_code_cell: str | None,
                   cat_desc_cell: str | None) -> list[Variable.Value]:
    """Parse category items from the two category columns of a table row."""
    if not cat_code_cell and not cat_desc_cell:
        return []

    codes = [c.strip() for c in (cat_code_cell or '').split('\n') if c.strip()]
    raw_descs = [d.strip() for d in (cat_desc_cell or '').split('\n') if d.strip()]
    descs = merge_wrapped(raw_descs)

    items: list[Variable.Value] = []
    n = max(len(codes), len(descs))
    for i in range(n):
        code = codes[i] if i < len(codes) else ''
        desc = descs[i] if i < len(descs) else ''
        if desc:
            items.append(Variable.Value(label=code, text=desc, comments=[]))
    return items


def parse_pdf(pdf_path: str) -> dict[str, dict]:
    """Return dict of var_code → {nome, items}."""
    all_vars: dict[str, dict] = {}
    var_order: list[str] = []

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            tables = page.extract_tables()
            for table in tables:
                for row in table:
                    if not any(row):
                        continue

                    # Find the column containing a variable code
                    code_col = None
                    for i, cell in enumerate(row):
                        if cell and RE_CODE.search(str(cell)):
                            code_col = i
                            break

                    if code_col is None:
                        continue

                    code = extract_code(row[code_col])
                    if not code:
                        continue

                    # Nome is in the column immediately after the code column
                    nome_col = code_col + 1
                    nome = clean_nome(row[nome_col] if nome_col < len(row) else None)

                    # Categories are in the next two columns
                    cat_code_col = nome_col + 1
                    cat_desc_col = nome_col + 2
                    cat_codes = row[cat_code_col] if cat_code_col < len(row) else None
                    cat_descs = row[cat_desc_col] if cat_desc_col < len(row) else None

                    items = parse_row_cats(cat_codes, cat_descs)

                    if code not in all_vars:
                        all_vars[code] = {'nome': nome, 'items': []}
                        var_order.append(code)

                    if items:
                        all_vars[code]['items'].extend(items)

    return all_vars, var_order


def main() -> None:
    if YEAR not in PDF_MAP:
        print(f'ERROR: year {YEAR} not in supported range (1992/93/95-1999)')
        sys.exit(1)

    dom_pdf, pess_pdf = PDF_MAP[YEAR]
    missing = [p for p in (dom_pdf, pess_pdf) if not os.path.exists(p)]
    if missing:
        print(f'ERROR: missing PDFs: {missing}')
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)

    # Merge DOM and PESS: parse both, combining variables
    all_vars: dict[str, dict] = {}
    var_order: list[str] = []

    for pdf_path in (dom_pdf, pess_pdf):
        vars_from_pdf, order = parse_pdf(pdf_path)
        for code in order:
            if code not in all_vars:
                all_vars[code] = vars_from_pdf[code]
                var_order.append(code)
            else:
                # Merge items (continuation from another PDF unlikely, but handle anyway)
                all_vars[code]['items'].extend(vars_from_pdf[code]['items'])

    print(f'Parsed {len(all_vars)} unique variables from DOM + PESS PDFs')

    generated = 0
    skipped = 0

    for code in var_order:
        info = all_vars[code]
        if not info['items']:
            skipped += 1
            continue

        nome = info['nome']
        items = info['items']

        var = Variable(label=f'{YEAR}.{code}', text=nome, items=items)
        filename = f'{code.lower()}-{slugify(nome)}.md'
        filepath = os.path.join(OUT_DIR, filename)

        with open(filepath, 'w', encoding='utf-8') as fp:
            fp.write(var.to_markdown())

        generated += 1
        print(f'  {filename}')

    print(f'\n{generated} files generated, {skipped} variables skipped (non-categorical)')


if __name__ == '__main__':
    main()
