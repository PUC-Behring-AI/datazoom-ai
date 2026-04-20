# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import pandas

from ..model import Question
from ..typing import (
    Any,
    Iterable,
    Iterator,
    override,
    Self,
    Sequence,
    TypeAlias,
    TypeVar,
)
from .llm_boolean_classification_task import (
    LLM_BooleanClassificationTask,
    LLM_BooleanClassificationTaskOutput,
)


@dataclasses.dataclass(kw_only=True)
class QuestionPairMatchOutput(LLM_BooleanClassificationTaskOutput):
    """Question pair match outputs."""

    #: Left question.
    left: Question

    #: Right question.
    right: Question

    @classmethod
    @override
    def _of_kwargs(cls, **kwargs: dict[str, Any]) -> Self:
        return super()._of_kwargs(
            left=Question.check(kwargs.pop('left')),
            right=Question.check(kwargs.pop('right')),
            **kwargs)

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['left'] = self.left.to_dict()
        t['right'] = self.right.to_dict()
        return t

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


TOutput = TypeVar('TOutput', bound=QuestionPairMatchOutput)


class QuestionPairMatch(LLM_BooleanClassificationTask[TOutput]):
    """Tests whether two questions are similar (yes/no)."""

    _Output = QuestionPairMatchOutput  # type: ignore

    #: Prompt template indexed by language tag.
    default_prompt_templates = {
        'pt': LLM_BooleanClassificationTask._load_default_prompt_template(
            'question-pair-match-pt.mustache'),
        'en': LLM_BooleanClassificationTask._load_default_prompt_template(
            'question-pair-match-en.mustache')}

    @dataclasses.dataclass
    class Example:

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        #: Model prediction.
        prediction: QuestionPairMatch.TClass

        @classmethod
        def check(cls, arg: Any) -> Self:
            if isinstance(arg, cls):
                return arg
            else:
                return cls(*arg)

    TExample: TypeAlias = tuple[
        Question, Question, LLM_BooleanClassificationTask.TClass] | Example

    #: Left question.
    left: Question

    #: Right question.
    right: Question

    #: Examples.
    examples: Sequence[Example]

    def __init__(
            self,
            left: Question,
            right: Question,
            examples: Iterable[TExample] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.left = Question.check(left)
        self.right = Question.check(right)
        self.examples = list(map(self.Example.check, examples or []))

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            left=self.left.to_plain_text(single_line=True),
            right=self.right.to_plain_text(single_line=True),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: Example
    ) -> dict[str, str]:
        return {'left': example.left.to_plain_text(single_line=True),
                'right': example.right.to_plain_text(single_line=True),
                'prediction': self._prediction_to_text(
                    example.prediction).upper()}

    @override
    def _pre_run(self, **kwargs: Any) -> TOutput:
        return super()._pre_run(
            left=self.left,
            right=self.right,
            **kwargs)
