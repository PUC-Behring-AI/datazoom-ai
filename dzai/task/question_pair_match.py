# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import pandas

from ..model import Question
from ..typing import Any, Iterable, Iterator, override, Sequence, TypeAlias
from .llm_classification_task import LLM_BooleanClassificationTask
from .llm_task import LLM_Task

TExample: TypeAlias =\
    tuple[Question, Question, LLM_BooleanClassificationTask.Class]


class QuestionPairMatch(LLM_BooleanClassificationTask):
    """Tests whether two questions are similar (yes/no)."""

    #: Prompt template indexed by language tag.
    default_prompt_template = {
        'pt': LLM_Task._load_prompt('question-pair-match-pt.mustache'),
        'en': LLM_Task._load_prompt('question-pair-match-en.mustache'),
    }

    #: Left question.
    left: Question

    #: Right question.
    right: Question

    @dataclasses.dataclass
    class Example:

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        #: Model prediction.
        prediction: QuestionPairMatch.Class

    #: Examples.
    examples: Sequence[Example]

    def __init__(
            self,
            left: Question,
            right: Question,
            examples: Iterable[Example | TExample] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.left = left
        self.right = right
        self.examples = list(self._iterate_examples(examples))

    def _iterate_examples(
            self,
            examples: Iterable[Example | TExample] | None
    ) -> Iterator[Example]:
        for example in (examples or []):
            if isinstance(example, self.Example):
                yield example
            else:
                yield self.Example(*example)

    @override
    def _read_input(self) -> str:
        return self.prompt_template.format(
            left=self.left.to_plain_text(single_line=True),
            right=self.right.to_plain_text(single_line=True),
            examples=[self._read_input_format_example(ex)
                      for ex in self.examples])

    def _read_input_format_example(
            self,
            example: Example
    ) -> dict[str, str]:
        return {'left': example.left.to_plain_text(single_line=True),
                'right': example.right.to_plain_text(single_line=True),
                'prediction': self._prediction_to_text(
                    example.prediction).upper()}

    @dataclasses.dataclass
    class Results(LLM_BooleanClassificationTask.Results):
        """Question pair match results."""

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        def __init__(self, task: QuestionPairMatch.TTask) -> None:
            assert isinstance(task, QuestionPairMatch)
            super().__init__(task)
            self.left = task.left
            self.right = task.right

        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[dict[str, Any]]:
                yield {
                    'left_label': self.left.label,
                    'right_label': self.right.label,
                    'left_plain_text': self.left.to_plain_text(
                        single_line=True),
                    'right_plain_text': self.right.to_plain_text(
                        single_line=True),
                    'prediction': (self.prediction
                                   if self.prediction is not None
                                   else 'error')}
            return pandas.DataFrame(list(it()))

        def to_markdown(self) -> str:
            return self.to_dataframe().to_markdown()

        def _repr_markdown_(self) -> str:
            return self.to_markdown()
