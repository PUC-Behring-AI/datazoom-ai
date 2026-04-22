#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

import itertools
import pathlib

from dzai.census_br import CensusBR

CENSUS = CensusBR()
INPUT = [CENSUS.Q1970, CENSUS.Q1980]
GROUND_TRUTH = CensusBR.PairwiseQuestionMatch.GroundTruthCommonSense()
GROUND_TRUTH_FALLBACK = 'no'
EXAMPLES = [
    ((CENSUS.Q('1970.d10'), CENSUS.Q('1991.2.25')), 'no'),
    ((CENSUS.Q('1991.2.8'), CENSUS.Q('2022.3.01')), 'yes')]
SETUPS = list(itertools.product(
    [
        ('ollama', 'llama3.2'),
        ('ollama', 'mistral'),
        ('ollama', 'qwen3'),
        ('openai', 'gpt-5.4'),
        ('openai', 'gpt-5.4-mini'),
        ('openai', 'gpt-5.4-nano'),
    ],
    ['pt', 'en'],
    [True, False]))


OUTDIR = pathlib.Path('runs')
OUTDIR.mkdir(parents=True, exist_ok=True)


def eval(
        provider_model: tuple[str, str],
        language: str,
        examples: bool
) -> None:
    provider, model = provider_model
    task = CENSUS.PairwiseQuestionMatch(
        INPUT,
        language=language,
        examples=EXAMPLES if examples else None,
        ground_truth=GROUND_TRUTH,
        ground_truth_fallback=GROUND_TRUTH_FALLBACK,
        cache_dir='cache',
        cache=True,
        provider=provider,
        model=model,
        temperature=0.,
        seed=0)
    results = task.run()
    assert isinstance(results, CENSUS.PairwiseQuestionMatch.Results)
    print(results.classification_report())
    filename = pathlib.Path(
        f'{provider}-{model}-{language}-{"ex" if examples else "noex"}.json')
    with open(OUTDIR / filename, 'w', encoding='utf-8') as fp:
        fp.write(results.to_json(indent=2))
        fp.write('\n')


for setup in SETUPS:
    print('***', setup, '***')
    eval(*setup)
