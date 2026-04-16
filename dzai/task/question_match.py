# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools

from ..model import Question
from ..typing import Any, Callable, cast, Iterable, Iterator, override
from .abc import Task
from .question_pair_match import QuestionPairMatch


class QuestionMatch(Task):
    """Computes pairwise matches over collections of questions."""

    _mk_pair_match: Callable[[Question, Question], QuestionPairMatch]

    def __init__(
            self,
            collections: Iterable[Iterable[Question]],
            **kwargs: Any
    ) -> None:
        super().__init__()
        self._mk_pair_match = functools.partial(QuestionPairMatch, **kwargs)
        self.collections = collections

    @dataclasses.dataclass
    class Results(Task.Results):
        """Question pair match results."""

        #: Matching pairs (answer was "yes").
        yes: list[QuestionPairMatch.Results]

        #: Non-matching pairs (answer was "no").
        no: list[QuestionPairMatch.Results]

        #: Pairs which caused errors (no answer or erroneous answer).
        error: list[QuestionPairMatch.Results]

        def __init__(self, task: QuestionMatch.TTask) -> None:
            super().__init__(task)
            self.yes = []
            self.no = []
            self.error = []

    @classmethod
    def print_results_summary(cls, results: Results) -> None:
        import pandas

        def it() -> Iterator[dict[str, Any]]:
            for k in ['yes', 'no', 'error']:
                for res in results[k]:  # type: ignore
                    yield {
                        'left': res['left']['label'],
                        'right': res['right']['label'],
                        'prediction': k
                    }
        with pandas.option_context('display.float_format', '{:.1f}'.format):
            df = pandas.DataFrame(list(it()))
            print('== RESULTS ==')
            print(df)
            print()
            print('-- COUNT --')
            total = len(df.index)
            num_yes = len(df.loc[df['prediction'] == 'yes'])
            num_no = len(df.loc[df['prediction'] == 'no'])
            num_error = len(df.loc[df['prediction'] == 'error'])
            print(pandas.DataFrame(
                [['yes', num_yes, num_yes/total*100],
                 ['no', num_no, num_no/total*100],
                 ['error', num_error, num_error/total*100],
                 ['TOTAL', total, 100.]],
                columns=['prediction', 'count', '%']))

    @override
    def _run(
            self,
            results: QuestionMatch.TResults
    ) -> QuestionMatch.TResults:
        assert isinstance(results, QuestionMatch.Results)
        for x, y in self._iterate_pairs():
            try:
                m = self._mk_pair_match(x, y)
                t = cast(QuestionPairMatch.Results, m.run())
                if t.prediction == m.YES:
                    results.yes.append(t)
                elif t.prediction == m.NO:
                    results.no.append(t)
                else:
                    raise RuntimeError('should not get here')
            except self.RunError as err:
                results.error.append(err.results)  # type: ignore
        return results

    def _iterate_pairs(self) -> Iterator[tuple[Question, Question]]:
        for (x, y) in itertools.combinations(self.collections, 2):
            yield from itertools.product(x, y)
