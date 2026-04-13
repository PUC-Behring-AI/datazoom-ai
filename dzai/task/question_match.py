# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import functools

from ..model import Question
from ..typing import Any, Callable, Iterable, TypedDict
from .abc import Task
from .question_pair_match import QuestionPairMatch


class QuestionMatch(Task):
    """Computes pairwise matches over collections of questions."""

    _mk_pair_match: Callable[[Question, Question], QuestionPairMatch]

    #: Entry in task result.
    class ResultEntry(TypedDict, total=False):
        left: Question
        right: Question
        result: str
        error: BaseException

    #: Matched questions in the given collections.
    result: list[ResultEntry] | None = None

    def __init__(
            self,
            collections: Iterable[Iterable[Question]],
            **kwargs: Any
    ) -> None:
        super().__init__()
        self._mk_pair_match = functools.partial(QuestionPairMatch, **kwargs)
        self.collections = collections

    # @override
    # def run(self) -> None:
    #     result = []
    #     for (X, Y) in itertools.combinations(self.collections, 2):
    #         for x, y in itertools.product(X, Y):
    #             t: QuestionMatch.ResultEntry = {'left': x, 'right': y}
    #             m = self._mk_pair_match(x, y)
    #             try:
    #                 m.run()
    #                 assert m.prediction is not None
    #                 t['result'] = m.prediction
    #             except BaseException as err:
    #                 t['error'] = err
    #             result.append(t)
    #     self.result = result
