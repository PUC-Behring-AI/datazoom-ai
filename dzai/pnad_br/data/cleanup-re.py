#!/usr/bin/env python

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
