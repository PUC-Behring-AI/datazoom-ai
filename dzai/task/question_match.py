# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools
import itertools

from ..model import Question
from ..typing import Any, Callable, Iterable, override, TypedDict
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

    class Results(Task.Results):
        """Question pair match results."""

        #: Matching pairs (answer was "yes").
        yes: list[QuestionPairMatch.Results]

        #: Non-matching pairs (answer was "no").
        no: list[QuestionPairMatch.Results]

        #: Pairs which caused errors (no answer or erroneous answer).
        error: list[QuestionPairMatch.Results]

    @override
    def run(self) -> Results:
        results: QuestionMatch.Results = {'yes': [], 'no': [], 'error': []}
        for (X, Y) in itertools.combinations(self.collections, 2):
            for x, y in itertools.product(X, Y):
                try:
                    m = self._mk_pair_match(x, y)
                    t = m.run()
                    if t['prediction'] == 'yes':
                        results['yes'].append(t)
                    elif t['prediction'] == 'no':
                        results['no'].append(t)
                    else:
                        raise RuntimeError('should not get here')
                except self.RunError as err:
                    results['error'].append(err.results)  # type: ignore
        return results
