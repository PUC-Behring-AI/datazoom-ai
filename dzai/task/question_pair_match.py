# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ..model import Question
from ..typing import Any, cast, Iterable, override, TypedDict
from .llm_classification_task import BooleanClassificationTask
from .llm_task import LLM_Task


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

    class Example(TypedDict):
        left: Question
        right: Question
        prediction: str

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
    def _read_input(self) -> str:
        return self.prompt.format(
            left=self.left.to_plain_txt(True),
            right=self.right.to_plain_txt(True),
            examples=[self._read_input_format_example(ex)
                      for ex in self.examples])

    def _read_input_format_example(self, t: Example) -> dict[str, str]:
        return {
            'left': t['left'].to_plain_txt(True),
            'right': t['right'].to_plain_txt(True),
            'prediction': self._prediction_to_text(t['prediction']).upper()}

    class Results(BooleanClassificationTask.Results):
        """Question pair match results."""

        #: Left question.
        left: dict[str, Any]

        #: Right question.
        right: dict[str, Any]

    @override
    def run(self) -> Results:
        results = cast(QuestionPairMatch.Results, super().run())
        results['left'] = self.left.to_dict()
        results['right'] = self.right.to_dict()
        return results
