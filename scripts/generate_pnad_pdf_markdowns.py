#!/usr/bin/env python3
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0


"""Generate markdown files for PNAD-BR categorical variables (1982-1990)."""

from __future__ import annotations

import os
import re
import sys
import unicodedata

import pdfplumber

from dzai import Variable

YEAR = int(sys.argv[1]) if len(sys.argv) > 1 else 1982
OUT_DIR = f'dzai/pnad_br/data/{YEAR}'

PDF_PATH = f'docs/pnad_br/{YEAR}/dicionario_{YEAR}.pdf'

RE_CATEG = re.compile(r'^\s*(\d*)\s*[-–]\s+(.+)')
RE_SKIP = re.compile(
    r'^(PESQUISA NACIONAL|P[áa]gina\s+\d|\*|VARI\s+NOME|PARTE\s+\d|[-]{10})',
    re.IGNORECASE,
)


def slugify(text: str) -> str:
    text = unicodedata.normalize('NFKD', text).encode(
        'ascii', 'ignore').decode('ascii')
    text = text.lower()
    text = re.sub(r'[^\w\s-]', '', text)
    text = re.sub(r'[\s_]+', '-', text)
    return text.strip('-')


def parse_var_line(line: str):
    """Parse a variable header line.

    Returns (vari_code, nome, categ, reno) or None if line is not a header.
    """
    m = re.match(r'^(\d+)\s+', line)
    if not m:
        return None

    vari_num = m.group(1)
    rest = line[len(vari_num):].lstrip()

    # Category lines start with '-' after optional digits; header lines start with a word
    if not rest or rest[0] in '-–':
        return None
    if not rest[0].isalpha():
        return None

    tokens = line.split()  # tokens[0] = VARI num

    # Scan from right to collect the fixed positional suffix fields
    # (DESDE TAM [S] [F] [CATEG] [RENO]) — single-letter or digit tokens only
    suffix: list[str] = []
    nome_end = len(tokens)
    for i in range(len(tokens) - 1, 0, -1):
        tok = tokens[i]
        if tok.isdigit() or (len(tok) == 1 and tok.isalpha()):
            suffix.insert(0, tok)
            nome_end = i
        else:
            break

    nome = ' '.join(tokens[1:nome_end])
    if not nome:
        return None

    vari_code = f'V{int(vari_num)}'

    # Without a single-letter field code (S/F column) in the suffix the line
    # is just VARI NOME DESDE TAM — non-categorical, nothing to do.
    has_field_code = any(len(tok) == 1 and tok.isalpha() for tok in suffix)
    if not has_field_code:
        return vari_code, nome, None, None

    # Extract CATEG (and optionally RENO) from the trailing suffix digits
    categ = None
    reno = None
    if suffix and suffix[-1].isdigit():
        if len(suffix) >= 2 and suffix[-2].isdigit():
            categ = int(suffix[-2])
            reno = int(suffix[-1])
        else:
            categ = int(suffix[-1])

    vari_code = f'V{int(vari_num)}'
    return vari_code, nome, categ, reno


def parse_pdf(pdf_path: str):
    """Parse all variables from the PDF dictionary.

    Returns (dict vari_code -> info, list of ordered vari_codes).
    """
    all_vars: dict[str, dict] = {}
    var_order: list[str] = []
    current_code: str | None = None

    with pdfplumber.open(pdf_path) as pdf:
        for page in pdf.pages:
            text = page.extract_text() or ''
            for raw_line in text.split('\n'):
                line = raw_line.rstrip()
                stripped = line.strip()

                if not stripped:
                    continue
                if RE_SKIP.match(stripped):
                    continue

                # Try category line first (must have an active variable)
                cat_m = RE_CATEG.match(line)
                if cat_m and current_code:
                    label = cat_m.group(1).strip()
                    text_val = cat_m.group(2).strip()
                    all_vars[current_code]['items'].append(
                        Variable.Value(label=label, text=text_val, comments=[])
                    )
                    continue

                # Try variable header
                result = parse_var_line(line)
                if result:
                    vari_code, nome, categ, reno = result
                    if vari_code not in all_vars:
                        all_vars[vari_code] = {
                            'nome': nome,
                            'categ': categ,
                            'reno': reno,
                            'items': [],
                        }
                        var_order.append(vari_code)
                    current_code = vari_code

    # Resolve RENO references: copy categories from the referenced variable.
    # Two cases:
    # (a) explicit reno field (both categ and reno were parsed)
    # (b) the single trailing number was actually a RENO, stored in categ
    for code, info in all_vars.items():
        if info['items']:
            continue
        # Try explicit reno first, then categ as fallback reno
        for candidate in filter(None, [info['reno'], info['categ']]):
            reno_code = f'V{candidate}'
            if reno_code in all_vars and all_vars[reno_code]['items']:
                info['items'] = [
                    Variable.Value(label=v.label, text=v.text, comments=v.comments)
                    for v in all_vars[reno_code]['items']
                ]
                break

    return all_vars, var_order


def main() -> None:
    if not os.path.exists(PDF_PATH):
        print(f'ERROR: {PDF_PATH} not found')
        sys.exit(1)

    os.makedirs(OUT_DIR, exist_ok=True)
    all_vars, var_order = parse_pdf(PDF_PATH)
    print(f'Parsed {len(all_vars)} variables from PDF')

    generated = 0
    skipped = 0

    for vari_code in var_order:
        info = all_vars[vari_code]
        if info['categ'] is None or not info['items']:
            skipped += 1
            continue

        nome = info['nome']
        items = info['items']

        var = Variable(label=f'{YEAR}.{vari_code}', text=nome, items=items)
        filename = f'{vari_code.lower()}-{slugify(nome)}.md'
        filepath = os.path.join(OUT_DIR, filename)

        with open(filepath, 'w', encoding='utf-8') as fp:
            fp.write(var.to_markdown())

        generated += 1
        print(f'  {filename}')

    print(f'\n{generated} files generated, {skipped} variables skipped (non-categorical)')


if __name__ == '__main__':
    main()
