# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools

import pandas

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

        def to_dataframe(self) -> pandas.DataFrame:
            return pandas.concat([
                res.to_dataframe() for res in itertools.chain(
                    self.yes, self.no, self.error)])

        def to_markdown(self) -> str:
            return self.to_dataframe().to_markdown()

        def _repr_markdown_(self) -> str:
            return self.to_markdown()

    @override
    def _run(
            self,
            results: QuestionMatch.TResults
    ) -> QuestionMatch.TResults:
        try:
            import tqdm
            progress = (lambda x: tqdm.tqdm(list(x)))
        except ImportError:
            progress = (lambda x: x)
        assert isinstance(results, QuestionMatch.Results)
        for x, y in progress(self._iterate_pairs()):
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
