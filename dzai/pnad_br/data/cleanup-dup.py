#!/usr/bin/env python

import collections
import pathlib
import sys
import textwrap

seen = collections.defaultdict(dict)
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
