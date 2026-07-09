#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import pathlib
import textwrap
import sys

from dzai import Variable

for path in pathlib.Path('.').rglob('*.md'):
    try:
        for var in Variable.of_markdown_file(path):
            labels = [value.label for value in var.items if value.label != '']
            if len(labels) != len(set(labels)):
                print(path)
                print(var.to_markdown())
                print()
    except Exception as err:
        print('error:', path)
        print(err)
        sys.exit(1)
