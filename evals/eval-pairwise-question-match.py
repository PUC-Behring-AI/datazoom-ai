#!/usr/bin/env python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

import itertools
import pathlib
import random
import sys

from dzai.census_br import CensusBR

CENSUS = CensusBR()
GROUND_TRUTH = CensusBR.PairwiseQuestionMatch.GroundTruthCommonSense()
GROUND_TRUTH_FALLBACK = 'no'

all_yes = list(GROUND_TRUTH)
examples_yes = random.sample(all_yes, 2)
done = False
while not done:
    a, b = random.choice(CENSUS.Q1970), random.choice(CENSUS.Q1991)
    c, d = random.choice(CENSUS.Q1980), random.choice(CENSUS.Q1991)
    for lr, _ in GROUND_TRUTH:
        if lr != (a, b) and lr != (b, a) and lr != (c, d) and lr != (c, c):
            done = True
            break
examples_no = [((b, a), 'no'), ((c, d), 'no')]
EXAMPLES = examples_yes + examples_no
random.shuffle(EXAMPLES)
for (l, r), t in EXAMPLES:
    print(l.label, r.label, t)
    if t == 'yes':
        assert ((l, r), t) in GROUND_TRUTH
sys.exit(0)

SETUPS = list(itertools.product(
    [
        ('ollama', 'llama3.2'),
        ('openai', 'gpt-5.4'),
        ('openai', 'gpt-5.2'),
        ('openai', 'gpt-5.4-mini'),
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
