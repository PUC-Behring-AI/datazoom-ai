#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Delete variables according to regex."""

from __future__ import annotations

import pathlib
import re
import sys
import textwrap

if len(sys.argv) != 2:
    print(f'usage: {sys.argv[0]} REGEX')
    sys.exit(1)

pat = re.compile(sys.argv[1])
for path in pathlib.Path('.').rglob('*.md'):
    with open(path, 'r', encoding='utf-8') as fp:
        buf = fp.read()
        if pat.search(buf):
            print(path)
            print(textwrap.indent(buf, '> '))
            try:
                res = input('delete? [Y/n] ')
            except EOFError:
                print()
                break
            else:
                if res.lower().strip() != 'n':
                    path.unlink()
