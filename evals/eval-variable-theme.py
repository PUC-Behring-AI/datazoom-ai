#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import pathlib
import re
import sys

from dzai.pnad_br import PnadBR

if len(sys.argv) != 2:
    print(f'usage: {sys.argv[0]} <input-size>', file=sys.stderr)
    sys.exit(1)

PNAD = PnadBR()
COMMON_SENSE = PNAD.VariableTheme1.common_sense_ground_truth()
THEMES = ['domicílio', 'pessoa']

N = round(int(sys.argv[1])/len(PNAD.VariableTheme1.labels))
while True:
    print('== INPUT ==')
    INPUT = COMMON_SENSE.shrink(int(sys.argv[1]))
    print(INPUT.to_dataframe())
    print(INPUT.to_summary_dataframe())
    print()
    print('== EXAMPLES ==')
    EXAMPLES = COMMON_SENSE.sample(
        {'domicílio': 2, 'pessoa': 2}, exclude=INPUT.__contains__)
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
OUTDIR = pathlib.Path('eval-variable-theme.runs')
PNAD.VariableTheme.evaluate(
    INPUT,
    THEMES,
    PROVIDER_MODEL,
    LANGUAGES,
    EXAMPLES,
    COMMON_SENSE,
    OUTDIR)

if len(sys.argv) != 2:
    print(f'usage: {sys.argv[0]} <input-size>', file=sys.stderr)
    sys.exit(1)

CENSUS = CensusBR()
COMMOM_SENSE = CENSUS.QuestionTheme1.common_sense_ground_truth()
THEMES = ['domicílio', 'pessoa']

while True:
    print('== INPUT ==')
    INPUT = COMMOM_SENSE.shrink(int(sys.argv[1]))
    print(INPUT.to_dataframe())
    print(INPUT.to_summary_dataframe())
    print()
    print('== EXAMPLES ==')
    EXAMPLES = COMMOM_SENSE.sample(
        {'domicílio': 2, 'pessoa': 2}, exclude=INPUT.__contains__)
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
SETUPS = list(itertools.product(
    [
        ('ollama', 'llama3.2'),
        ('openai', 'gpt-5.4'),
        ('openai', 'gpt-5.2'),
        ('openai', 'gpt-5.4-mini'),
    ],
    ['pt', 'en'],
    [True, False]))

OUTDIR = pathlib.Path('eval-question-theme.runs')
OUTDIR.mkdir(parents=True, exist_ok=True)


def eval(
        provider_model: tuple[str, str],
        language: str,
        examples: bool
) -> None:
    provider, model = provider_model
    task = CENSUS.QuestionTheme(
        INPUT,
        THEMES,
        language=language,
        examples=EXAMPLE_PAIRS if examples else None,
        ground_truth=COMMOM_SENSE,
        cache_dir='cache',
        cache=True,
        provider=provider,
        model=model,
        temperature=0.,
        seed=0)
    results = task.run()
    assert isinstance(results, CENSUS.QuestionTheme.Results)
    print(results.classification_report())
    filename = pathlib.Path(
        f'{provider}-{model}-{language}-{"ex" if examples else "noex"}.json')
    with open(OUTDIR / filename, 'w', encoding='utf-8') as fp:
        fp.write(results.to_json(indent=2))
        fp.write('\n')


for setup in SETUPS:
    print('===', setup, '===')
    eval(*setup)
