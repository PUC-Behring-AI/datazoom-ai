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
    LLM_BooleanClassificationTaskInput,
    LLM_BooleanClassificationTaskOutput,
)


@dataclasses.dataclass(kw_only=True)
class QuestionPairMatchInput(LLM_BooleanClassificationTaskInput):
    """Question pair match input."""

    #: Left question.
    left: Question

    #: Right question.
    right: Question


@dataclasses.dataclass(kw_only=True)
class QuestionPairMatchOutput(LLM_BooleanClassificationTaskOutput):
    """Question pair match output."""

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
            if self.predicted_label is not None:
                yield 'predicted_label', self.predicted_label
            else:
                yield 'predicted_label', self.error
            if self.actual_label is not None:
                yield 'actual_label', self.actual_label
        return pandas.DataFrame([dict(it())])

    def __str__(self) -> str:
        return self.to_dataframe().to_string(index=False)

    def to_markdown(self) -> str:
        return self.to_dataframe().to_markdown()

    def _repr_markdown_(self) -> str:
        return self.to_markdown()


TInput = TypeVar(
    'TInput',
    bound=QuestionPairMatchInput,
    default=QuestionPairMatchInput,
)
TOutput = TypeVar(
    'TOutput',
    bound=QuestionPairMatchOutput,
    default=QuestionPairMatchOutput)


class QuestionPairMatch(LLM_BooleanClassificationTask[TInput, TOutput]):
    """Tests whether two questions are similar (yes/no)."""

    _Input = QuestionPairMatchInput   # type: ignore
    _Output = QuestionPairMatchOutput  # type: ignore

    Input: TypeAlias = QuestionPairMatchInput  # pyright: ignore
    Ouptut: TypeAlias = QuestionPairMatchOutput  # pyright: ignore

    #: Prompt template indexed by language tag.
    default_prompt_templates = {
        'pt': LLM_BooleanClassificationTask._load_default_prompt_template(
            'question-pair-match-pt.mustache'),
        'en': LLM_BooleanClassificationTask._load_default_prompt_template(
            'question-pair-match-en.mustache')}

    def __init__(
            self,
            left: Question,
            right: Question,
            examples: (Iterable[TInput]
                       | Iterable[tuple[
                           Question, Question,
                           LLM_BooleanClassificationTask.Label | str]]
                       | None) = None,
            **kwargs: Any
    ) -> None:
        self.input = self.make_input(
            left=Question.check(left),
            right=Question.check(right))
        super().__init__(examples=examples, **kwargs)  # type: ignore

    @override
    def _check_examples(self, examples: Any) -> Sequence[TInput]:
        def it() -> Iterator[TInput]:
            for example in (examples or []):
                if isinstance(example, tuple):
                    left, right, actual_label = example
                    yield self.make_input(
                        left=left, right=right, actual_label=actual_label)
                else:
                    yield example
        return super()._check_examples(it())

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            left=self.input.left.to_plain_text(single_line=True),
            right=self.input.right.to_plain_text(single_line=True),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: TInput
    ) -> dict[str, str]:
        assert example.actual_label is not None
        return {'left': example.left.to_plain_text(single_line=True),
                'right': example.right.to_plain_text(single_line=True),
                'predicted_label': self._label_to_text(
                    example.actual_label).upper()}

    @override
    def _pre_run(self, **kwargs: Any) -> TOutput:
        return super()._pre_run(
            left=self.input.left,
            right=self.input.right,
            **kwargs)
