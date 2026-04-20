# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools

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
from .boolean_classification import (
    BooleanClassification,
    BooleanClassificationInput,
    BooleanClassificationOutput,
)
from .classification import (
    BulkClassification,
    BulkClassificationInput,
    BulkClassificationOutput,
    Classification,
)


@dataclasses.dataclass(kw_only=True)
class SingleQuestionPairMatchInput(BooleanClassificationInput):
    """Question pair match input."""

    #: Left question.
    left: Question

    #: Right question.
    right: Question


@dataclasses.dataclass(kw_only=True)
class SingleQuestionPairMatchOutput(BooleanClassificationOutput):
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


TInput = TypeVar(
    'TInput',
    bound=SingleQuestionPairMatchInput,
    default=SingleQuestionPairMatchInput)
TOutput = TypeVar(
    'TOutput',
    bound=SingleQuestionPairMatchOutput,
    default=SingleQuestionPairMatchOutput)


class SingleQuestionPairMatch(BooleanClassification[TInput, TOutput]):
    """Tests whether two questions are similar."""

    _Input = SingleQuestionPairMatchInput   # type: ignore
    _Output = SingleQuestionPairMatchOutput  # type: ignore

    Input: TypeAlias = SingleQuestionPairMatchInput  # pyright: ignore
    Ouptut: TypeAlias = SingleQuestionPairMatchOutput  # pyright: ignore

    #: Prompt template indexed by language tag.
    default_prompt_templates = {
        'pt': BooleanClassification._load_default_prompt_template(
            'question-pair-match-pt.mustache'),
        'en': BooleanClassification._load_default_prompt_template(
            'question-pair-match-en.mustache')}

    def __init__(
            self,
            left: Question,
            right: Question,
            examples: (Iterable[TInput]
                       | Iterable[tuple[
                           Question, Question,
                           BooleanClassification.Label | str]]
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


@dataclasses.dataclass
class QuestionPairMatchInput(BulkClassificationInput):
    """Bulk question pair match input"""


@dataclasses.dataclass
class QuestionPairMatchOutput(BulkClassificationOutput):
    """LLM-backed bulk classification task output."""

    @classmethod
    @override
    def _of_kwargs(cls, **kwargs: dict[str, Any]) -> Self:
        return super()._of_kwargs(
            outputs=[SingleQuestionPairMatchOutput.check(out) for
                     out in kwargs.pop('outputs')],
            **kwargs)


class QuestionPairMatch(
        BulkClassification[QuestionPairMatchInput, QuestionPairMatchOutput]):
    """Bulk question pair match."""

    _Input = QuestionPairMatchInput
    _Output = QuestionPairMatchOutput

    Input: TypeAlias = QuestionPairMatchInput   # pyright: ignore
    Output: TypeAlias = QuestionPairMatchOutput  # pyright: ignore

    #: Dict version of actual-labels.
    actual_labels_dict: dict[
        tuple[Question, Question], Classification.Label] | None

    def __init__(
            self,
            input: Iterable[tuple[Question, Question]],
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        if self.actual_labels is not None:  # parse actual labels
            import collections
            self.actual_labels_dict = collections.defaultdict(  # type: ignore
                lambda: self.actual_labels_default)
            for t in self.actual_labels:
                assert isinstance(t, QuestionPairMatchInput)
                assert t.actual_label is not None
                self.actual_labels_dict[(t.left, t.right)] = (  # type: ignore
                    t.actual_label)
                self.actual_labels_dict[(t.right, t.left)] = (  # type: ignore
                    t.actual_label)
        self.input = self.make_input(
            inputs=list(map(lambda t: SingleQuestionPairMatch.make_input(
                left=t[0], right=t[1], actual_label=None), input)))

    @override
    def _make_subtask(
            self,
            input: Classification.Input,
            **kwargs: Any
    ) -> Classification:
        assert isinstance(input, SingleQuestionPairMatchInput)
        return SingleQuestionPairMatch(
            input.left, input.right, actual_label=(
                self.actual_labels_dict[(input.left, input.right)]
                if self.actual_labels_dict else None),
            **kwargs)  # type: ignore


class PairwiseQuestionMatch(QuestionPairMatch):
    """Computes pairwise matches over disjoint collections of questions."""

    def __init__(
            self,
            input: Iterable[Iterable[Question]],
            **kwargs: Any
    ) -> None:
        super().__init__(self._iterate_pairs(input), **kwargs)

    def _iterate_pairs(
            self,
            input: Iterable[Iterable[Question]]
    ) -> Iterator[tuple[Question, Question]]:
        for (X, Y) in itertools.combinations(input, 2):
            yield from itertools.product(X, Y)
