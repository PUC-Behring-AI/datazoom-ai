# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Question
from ..typing import Any, Iterable, override
from .llm_bulk_classification_task import LLM_BulkClassificationTask
from .llm_classification_task import LLM_ClassificationTask
from .question_pair_match import QuestionPairMatch, QuestionPairMatchInput


@dataclasses.dataclass
class BulkQuestionPairMatch(LLM_BulkClassificationTask):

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
            input: LLM_ClassificationTask.Input,
            **kwargs: Any
    ) -> LLM_ClassificationTask:
        assert isinstance(input, QuestionPairMatchInput)
        return QuestionPairMatch(
            input.left, input.right, **kwargs)  # type: ignore
