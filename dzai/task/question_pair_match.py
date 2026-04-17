# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import pandas

from ..model import Question
from ..typing import (
    Any,
    cast,
    Iterable,
    Iterator,
    override,
    Self,
    Sequence,
    TypeAlias,
    TypeVar,
)
from .llm_boolean_classification_task import LLM_BooleanClassificationTask


TInput = TypeVar('TInput', bound='QuestionPairMatch.Input')
TOutput = TypeVar('TOutput', bound='QuestionPairMatch.Output')


class QuestionPairMatch(LLM_BooleanClassificationTask[TInput, TOutput]):
    """Tests whether two questions are similar (yes/no)."""

    @dataclasses.dataclass
    class Input(LLM_BooleanClassificationTask.Input):
        """Question pair match input."""

        #: Left question.
        left: Question

        #: Right question.
        right: Question

    @dataclasses.dataclass(kw_only=True)
    class Output(LLM_BooleanClassificationTask.Output):
        """Question pair match output."""

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[tuple[str, Any]]:
                yield 'left_label', self.left.label
                yield 'right_label', self.right.label
                yield 'left_plain_text', self.left.to_plain_text(
                    single_line=True)
                yield 'right_plain_text', self.right.to_plain_text(
                    single_line=True)
                if self.prediction is not None:
                    yield 'prediction', self.prediction
                else:
                    yield 'prediction', self.error
                if self.ground_truth is not None:
                    yield 'ground_truth', self.ground_truth
            return pandas.DataFrame([dict(it())])

        def __str__(self) -> str:
            return self.to_dataframe().to_string(index=False)

        def to_markdown(self) -> str:
            return self.to_dataframe().to_markdown()

        def _repr_markdown_(self) -> str:
            return self.to_markdown()

    #: Prompt template indexed by language tag.
    default_prompt_template = {
        'pt': LLM_BooleanClassificationTask._load_prompt(
            'question-pair-match-pt.mustache'),
        'en': LLM_BooleanClassificationTask._load_prompt(
            'question-pair-match-en.mustache')}

    @dataclasses.dataclass
    class Example:

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        #: Model prediction.
        prediction: QuestionPairMatch.Class

        @classmethod
        def check(cls, arg: Any) -> Self:
            if isinstance(arg, cls):
                return arg
            else:
                return cls(*arg)

    TExample: TypeAlias = tuple[
        Question, Question, LLM_BooleanClassificationTask.Class] | Example

    #: Examples.
    examples: Sequence[Example]

    def __init__(
            self,
            examples: Iterable[TExample] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.examples = list(map(self.Example.check, examples or []))

    @override
    def _read_input(self, input: TInput) -> str:
        return self.prompt_template.format(
            left=input.left.to_plain_text(single_line=True),
            right=input.right.to_plain_text(single_line=True),
            examples=[self._read_input_format_example(ex)
                      for ex in self.examples])

    def _read_input_format_example(self, example: Example) -> dict[str, str]:
        return {'left': example.left.to_plain_text(single_line=True),
                'right': example.right.to_plain_text(single_line=True),
                'prediction': self._prediction_to_text(
                    example.prediction).upper()}

    @override
    def _pre_run(self, input: TInput, /, **kwargs: Any) -> TOutput:
        return cast(TOutput, super()._pre_run(
            input, left=input.left, right=input.right, **kwargs))
