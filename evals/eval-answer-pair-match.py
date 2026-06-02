#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import pathlib
import re
import sys

from dzai.census_br import CensusBR

if len(sys.argv) != 2:
    print(f'usage: {sys.argv[0]} <input-size>', file=sys.stderr)
    sys.exit(1)

CENSUS = CensusBR()
COMMON_SENSE = CENSUS.AnswerPairMatch1.common_sense_ground_truth(
    fallback_label='ne',
    fallback_label_years=(1980, 1991, 2010))

N = round(int(sys.argv[1])/len(CENSUS.AnswerPairMatch1.labels))
while True:
    print('== INPUT ==')
    INPUT = COMMON_SENSE.sample({
        'eq': N,
        'sub': N,
        'sup': N,
        'ne': N
    })
    print(INPUT.to_dataframe())
    print(INPUT.to_summary_dataframe())
    print()
    print('== EXAMPLES ==')
    EXAMPLES = COMMON_SENSE.sample(
        {'eq': 1, 'sub': 1, 'sup': 1, 'ne': 1}, exclude=INPUT.__contains__)
    print(EXAMPLES.to_dataframe())
    print(EXAMPLES.to_summary_dataframe())
    print()
    command = None
    while not command:
        res = input('continue [(y)es/(n)no/(r)eroll]? ')
        m = re.match(r'(y|n|r|yes|no|reroll)', res, re.IGNORECASE)
        if not m:
            continue
        command = m.group(1).lower()
    if command == 'y':
        break
    elif command == 'n':
        sys.exit(0)
    else:
        pass

EXAMPLE_PAIRS = list(EXAMPLES.pairs())
PROVIDER_MODEL = [
    ('ollama', 'llama3.2'),
    ('openai', 'gpt-5.4'),
    ('openai', 'gpt-5.2'),
    ('openai', 'gpt-5.4-mini'),
]
LANGUAGES = ['pt', 'en']
OUTDIR = pathlib.Path('eval-answer-pair-match.runs')
CENSUS.AnswerPairMatch.evaluate(
    INPUT,
    PROVIDER_MODEL,
    LANGUAGES,
    EXAMPLES,
    COMMON_SENSE,
    OUTDIR)
