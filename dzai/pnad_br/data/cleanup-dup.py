#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Delete duplicated variables within a same year."""

from __future__ import annotations

import collections
import pathlib
import textwrap

seen: dict[str | pathlib.Path, dict[str, str | pathlib.Path]] =\
    collections.defaultdict(dict)
for path in pathlib.Path('.').rglob('*.md'):
    with open(path, 'r', encoding='utf-8') as fp:
        data = fp.read()
        if data in seen[path.parent]:
            print(seen[path.parent][data])
            print(path)
            print(textwrap.indent(data, '> '))
            try:
                res = input('delete? [Y/n] ')
            except EOFError:
                print()
                break
            else:
                if res.lower().strip() != 'n':
                    path.unlink()
        else:
            seen[path.parent][data] = path
