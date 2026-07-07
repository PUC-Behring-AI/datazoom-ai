#!/usr/bin/env python3
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Generate markdown files for PNAD-BR from XLSX dictionaries (2001-2012)."""

import os
import re
import sys
import unicodedata

import pandas as pd

from dzai import Variable

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 2001

DOM_XLSX = 'docs/pnad_br/2000/dicionario_2000s_dom.xlsx'
PESS_XLSX = 'docs/pnad_br/2000/dicionario_2000s_pess.xlsx'

OUT_DIR = f'dzai/pnad_br/data/{YEAR}'

RE_CODE = re.compile(r'^(V\s*\d{3,}|UF|CONTROL[E]?)$', re.IGNORECASE)
RE_GROUP = re.compile(r'^[A-Z]{2}', )  # uppercase text → group label


def slugify(text: str) -> str:
    text = unicodedata.normalize('NFKD', text).encode('ascii', 'ignore').decode('ascii')
    text = text.lower()
    text = re.sub(r'[^\w\s-]', '', text)
    text = re.sub(r'[\s_]+', '-', text)
    return text.strip('-')


def find_sheet(xl: pd.ExcelFile, year: int) -> str | None:
    for name in xl.sheet_names:
        if str(year) in name:
            return name
    return None


def is_var_code(val) -> bool:
    if pd.isna(val):
        return False
    return bool(RE_CODE.match(str(val).strip()))


def is_group_label(val) -> bool:
    if pd.isna(val):
        return False
    s = str(val).strip()
    return bool(s) and not s.lstrip('-').isdigit() and not s.startswith('-')


def parse_sheet(df: pd.DataFrame) -> dict[str, dict]:
    """Parse a single XLSX sheet. Returns (dict code→info, list order)."""
    all_vars: dict[str, dict] = {}
    var_order: list[str] = []
    current_code: str | None = None
    current_group: str | None = None

    for _, row in df.iterrows():
        col2 = row.iloc[2] if len(row) > 2 else None  # Código de variável
        col4 = row.iloc[4] if len(row) > 4 else None  # Descrição (nome)
        col5 = row.iloc[5] if len(row) > 5 else None  # Categoria Tipo (code)
        col6 = row.iloc[6] if len(row) > 6 else None  # Categoria Descrição

        # Variable header row
        if is_var_code(col2):
            code = str(col2).strip().replace(' ', '')
            nome = str(col4).strip() if not pd.isna(col4) else ''

            current_code = code
            current_group = None
            if code not in all_vars:
                all_vars[code] = {'nome': nome, 'items': []}
                var_order.append(code)

            # First category may be on the same row as the variable
            if not pd.isna(col5) and not pd.isna(col6):
                cat_code = str(col5).strip()
                cat_desc = str(col6).strip()
                if cat_desc and is_group_label(col5) and not str(col5).strip().lstrip('-').isdigit():
                    current_group = cat_code
                elif cat_desc:
                    label = cat_code if str(col5).strip().lstrip('-').isdigit() else cat_code
                    if current_group:
                        cat_desc = f'{cat_desc} [{current_group}]'
                    all_vars[code]['items'].append(
                        Variable.Value(label=label, text=cat_desc, comments=[]))
            continue

        # Category / group row (col2 is NaN)
        if current_code is None:
            continue

        cat_code_val = col5
        cat_desc_val = col6

        has_code = not pd.isna(cat_code_val)
        has_desc = not pd.isna(cat_desc_val)

        if not has_code and not has_desc:
            continue

        cat_code = str(cat_code_val).strip() if has_code else ''
        cat_desc = str(cat_desc_val).strip() if has_desc else ''

        # Group label: cat_code is non-numeric uppercase text
        if cat_code and not cat_code.lstrip('-').isdigit() and cat_code.isupper():
            current_group = cat_code
            if cat_desc:
                current_group = f'{cat_code} {cat_desc}'
            continue

        # Skip pure section header rows (both cols are NaN or one is section text)
        if not cat_code and not cat_desc:
            continue

        if current_group and cat_desc:
            cat_desc = f'{cat_desc} [{current_group}]'

        label = cat_code if cat_code.lstrip('-').isdigit() else cat_code
        text = cat_desc

        if text:
            all_vars[current_code]['items'].append(
                Variable.Value(label=label, text=text, comments=[]))

    return all_vars, var_order


def main() -> None:
    for path in (DOM_XLSX, PESS_XLSX):
        if not os.path.exists(path):
            print(f'ERROR: {path} not found')
            sys.exit(1)

    xl_dom = pd.ExcelFile(DOM_XLSX)
    xl_pess = pd.ExcelFile(PESS_XLSX)

    sheet_dom = find_sheet(xl_dom, YEAR)
    sheet_pess = find_sheet(xl_pess, YEAR)

    if not sheet_dom and not sheet_pess:
        print(f'ERROR: no sheet found for year {YEAR}')
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)

    all_vars: dict[str, dict] = {}
    var_order: list[str] = []

    for xl, sheet_name in ((xl_dom, sheet_dom), (xl_pess, sheet_pess)):
        if not sheet_name:
            continue
        df = xl.parse(sheet_name, header=None)
        vars_from_sheet, order = parse_sheet(df)
        for code in order:
            if code not in all_vars:
                all_vars[code] = vars_from_sheet[code]
                var_order.append(code)
            else:
                all_vars[code]['items'].extend(vars_from_sheet[code]['items'])

    print(f'Parsed {len(all_vars)} unique variables from DOM + PESS sheets')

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
        slug = slugify(nome)[:120]
        filename = f'{code.lower()}-{slug}.md'
        filepath = os.path.join(OUT_DIR, filename)

        with open(filepath, 'w', encoding='utf-8') as fp:
            fp.write(var.to_markdown())

        generated += 1
        print(f'  {filename}')

    print(f'\n{generated} files generated, {skipped} variables skipped (non-categorical)')


if __name__ == '__main__':
    main()
