# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from ..model import Question
from ..typing import Any, cast, override, TypedDict, Iterable
from .llm_classification_task import BooleanClassificationTask
from .llm_task import LLM_Task

class QuestionYesNo(BooleanClassificationTask):

    default_prompt = {
        'pt': LLM_Task._load_prompt('question-yes-no-pt.mustache'),
        'en': LLM_Task._load_prompt('question-yes-no-en.mustache'),
    }

    #: The question to classify.
    question: Question

    class Example(TypedDict):
        question: Question
        prediction: str

    #: Examples.
    examples: list[Example]

    def __init__(
            self,
            question: Question,
            examples: Iterable[Example] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.question = question
        self.examples = list(examples or [])

    @override
    def _read_input(self) -> str:
        return self.prompt.format(
            question=self.question.to_plain_txt(True),
            examples=[self._read_input_format_example(ex)
                      for ex in self.examples])

    def _read_input_format_example(self, t: Example) -> dict[str, str]:
        return {
            'question': t['question'].to_plain_txt(True),
            'prediction': self._prediction_to_text(t['prediction']).upper()}


    class Results(BooleanClassificationTask.Results):
        """Question yes/no results."""

        #: Question.
        question: dict[str, Any]

    @override
    def run(self) -> Results:
        try:
            results = cast(QuestionYesNo.Results, super().run())
            return self._run_patch_results(results)
        except self.RunError as err:
            self._run_patch_results(err.results)  # type: ignore
            raise err

    def _run_patch_results(self, t: Results) -> Results:
        t['question'] = self.question.to_dict()
        return t
