# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Question
from ..typing import Any, override
from .llm_classification_task import LLM_BooleanClassificationTask


class QuestionYesNo(LLM_BooleanClassificationTask):

    #: The question to classify.
    question: Question

    def __init__(
            self,
            question: Question,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        raise NotImplementedError

    @dataclasses.dataclass
    class Results(LLM_BooleanClassificationTask.Results):
        """Question yes/no results."""

        #: Question.
        question: Question

    @override
    def _run(
            self,
            results: QuestionYesNo.TResults
    ) -> QuestionYesNo.TResults:
        raise NotImplementedError
