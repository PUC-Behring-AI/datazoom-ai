#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from dzai import Variable

import collections
import pathlib
import re
import textwrap

seen: dict[str | pathlib.Path, dict[str, str | pathlib.Path]] =\
    collections.defaultdict(dict)

for path in pathlib.Path('.').rglob('*.md'):
    flag = False
    try:
        var = next(Variable.of_markdown_file(path=path))
    except StopIteration:
        continue
    new_var = Variable(var.label, var.text)
    for value in var.items:
        m = re.match(r'^(\d+)\s+a\s+(\d+)$', value.label)
        if not m:
            new_var.add_item(value)
            continue
        flag = True
        lo, hi = map(int, m.groups())
        for i in range(lo, hi+1):
            new_var.add_item(Variable.Value(label=str(i), text=f'{i} {value.text}'))
    if flag:
        print(f'Writing {path}')
        with open(path, 'wt', encoding='utf-8') as fp:
            fp.write(new_var.to_markdown())
            fp.write('\n')
