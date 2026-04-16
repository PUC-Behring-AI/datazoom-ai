# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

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
            left=self.left.to_plain_txt(single_line=True),
            right=self.right.to_plain_txt(single_line=True),
            examples=[self._read_input_format_example(ex)
                      for ex in self.examples])

    def _read_input_format_example(
            self,
            example: Example
    ) -> dict[str, str]:
        return {'left': example.left.to_plain_txt(True),
                'right': example.right.to_plain_txt(True),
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
