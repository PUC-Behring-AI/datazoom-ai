# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ..model import Question
from ..typing import Any, Iterable, override, TypedDict
from .llm_task import LLM_Task
from .llm_classification_task import BooleanClassificationTask


class QuestionPairMatch(BooleanClassificationTask):
    """Tests whether two questions are similar (yes/no)."""

    default_prompt = {
        'pt': LLM_Task._load_prompt('question-pair-match-pt.mustache'),
        'en': LLM_Task._load_prompt('question-pair-match-en.mustache'),
    }

    #: Left question.
    left: Question

    #: Right question.
    right: Question

    #: Example.
    class Example(TypedDict):
        left: Question
        right: Question
        output: str

    #: Examples.
    examples: list[Example]

    def __init__(
            self,
            left: Question,
            right: Question,
            examples: Iterable[Example] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.left = left
        self.right = right
        self.examples = list(examples or [])

    @override
    def _input(self) -> str:
        return self.prompt.format(
            left=self.left.to_plain_txt(True),
            right=self.right.to_plain_txt(True),
            examples=[self._input_format_example(ex)
                      for ex in self.examples])

    def _input_format_example(self, t: Example) -> dict[str, str]:
        return {
            'left': t['left'].to_plain_txt(True),
            'right': t['right'].to_plain_txt(True),
            'output': self._tr_output_inv[self.language].get(
                t['output'], t['output']).upper()}
