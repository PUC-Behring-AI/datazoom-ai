# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools

import pandas

from .._model import Question
from .._typing import Any, Iterable, Iterator, Self, override
from .classification import BooleanClassification, BulkClassification


class QuestionPairMatch1(
        BooleanClassification[tuple[Question, Question]],
        task_name='question-pair-match1'):
    """Question match."""

    @dataclasses.dataclass(frozen=True)
    class GroundTruthPair(BooleanClassification.GroundTruthPair[
            tuple[Question, Question]]):

        @classmethod
        @override
        def normalize_input(
                cls,
                input: tuple[Question, Question]
        ) -> tuple[Question, Question]:
            return tuple(sorted(input))  # type: ignore

    class GroundTruth(
            BooleanClassification.GroundTruth[tuple[Question, Question]],
            ground_truth_pair_class=GroundTruthPair):

        @override
        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[dict[str, Any]]:
                for (left, right), label in self.items():
                    yield {
                        'left_label': left.label,
                        'right_label': right.label,
                        'left_text': left.to_text(),
                        'right_text': right.to_text(),
                        'label': label}
            return pandas.DataFrame(list(it()))

    @dataclasses.dataclass(kw_only=True)
    class Results(BooleanClassification.Results):
        """Question pair match results."""

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                left=Question.of_dict(kwargs.pop('left')),
                right=Question.of_dict(kwargs.pop('right')),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['left'] = self.left.to_dict()
            t['right'] = self.right.to_dict()
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(),
                self.left.to_json(),
                self.right.to_json())

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            left=self.input[0].to_text(),
            right=self.input[1].to_text(),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: BooleanClassification.GroundTruthPair[
                tuple[Question, Question]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        return {'left': left.to_text(),
                'right': right.to_text(),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        return super()._make_results(
            left=self.input[0],
            right=self.input[1],
            **kwargs)


class QuestionPairMatch(
        BulkClassification[tuple[Question, Question]],
        task_name='question-pair-match',
        subtask_class=QuestionPairMatch1):
    """Question match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=QuestionPairMatch1.Results):

        @override
        def _to_dataframe(
                self,
                results: BooleanClassification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, QuestionPairMatch1.Results)
            yield 'left_label', results.left.label,
            yield 'right_label', results.right.label,
            yield 'left_text', results.left.to_text()
            yield 'right_text', results.right.to_text()

    @classmethod
    def of_pairwise_combination(
            cls,
            input: Iterable[Iterable[Question]],
            *args: Any,
            **kwargs: Any
    ) -> Self:
        """Creates task from pairwise combination of questions in input."""
        return cls(list(cls._iterate_pairs(input)), *args, **kwargs)

    @classmethod
    def _iterate_pairs(
            cls,
            input: Iterable[Iterable[Question]]
    ) -> Iterator[tuple[Question, Question]]:
        for x, y in itertools.combinations(input, 2):
            yield from itertools.product(x, y)
