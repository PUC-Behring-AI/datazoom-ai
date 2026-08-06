#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import pathlib
import random
import re
import sys

from dzai.census_br import CensusBR

if len(sys.argv) != 2:
    print(f'usage: {sys.argv[0]} <input-size>', file=sys.stderr)
    sys.exit(1)

CENSUS = CensusBR()
COMMOM_SENSE = CENSUS.QuestionThemeMoreThemes1.common_sense_ground_truth()
THEMES = ['identificação do domicílio',
          'informações sobre moradores',
          'características do domicílio',
          'identificação étnico-racial',
          'registro civil',
          'nupcialidade',
          'núcleo familiar',
          'fecundidade',
          'pessoas com deficiência',
          'migração interna e internacional',
          'educação',
          'deslocamento para estudo',
          'trabalho e rendimento',
          'deslocamento para trabalho',
          'mortalidade',
          'autismo',
          'prestação das informações']


def random_examples(list: list[str]) -> dict[str, int]:
    examples = random.sample(list, 4)
    return {s: 1 for s in examples}


EXAMPLE_LIST = random_examples(THEMES)

while True:
    print('== INPUT ==')
    INPUT = COMMOM_SENSE.shrink(int(sys.argv[1]))
    print(INPUT.to_dataframe())
    print(INPUT.to_summary_dataframe())
    print()
    print('== EXAMPLES ==')
    EXAMPLES = COMMOM_SENSE.sample(EXAMPLE_LIST,
        exclude=INPUT.__contains__)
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

OUTDIR = pathlib.Path('eval-question-theme-more-themes.runs')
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
