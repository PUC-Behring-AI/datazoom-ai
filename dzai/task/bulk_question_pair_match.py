# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Question
from ..typing import Any, Iterable, override
from .classification import BulkClassification, Classification
from .question_pair_match import QuestionPairMatch, QuestionPairMatchInput


@dataclasses.dataclass
class BulkQuestionPairMatch(BulkClassification):

    def __init__(
            self,
            input: Iterable[tuple[Question, Question]],
            **kwargs: Any
    ) -> None:
        self.input = self.make_input(
            inputs=list(map(lambda t: QuestionPairMatch.make_input(
                left=t[0], right=t[1]), input)))
        super().__init__(**kwargs)

    @override
    def _make_subtask(
            self,
            input: Classification.Input,
            **kwargs: Any
    ) -> Classification:
        assert isinstance(input, QuestionPairMatchInput)
        return QuestionPairMatch(
            input.left, input.right, **kwargs)  # type: ignore
