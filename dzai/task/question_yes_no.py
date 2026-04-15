# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ..model import Question
from ..typing import Any, override
from .llm_classification_task import BooleanClassificationTask


class QuestionYesNo(BooleanClassificationTask):

    #: The question to classify.
    question: Question

    def __init__(
            self,
            question: Question,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        raise NotImplementedError

    class Results(BooleanClassificationTask.Results):
        """Question yes/no results."""

        #: Question.
        question: dict[str, Any]

    @override
    def run(self) -> Results:
        raise NotImplementedError
