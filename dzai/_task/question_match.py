# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools

import pandas

from .._model import Question
from .._typing import Any, Callable, Iterable, Iterator, Self, override
from .classification import BooleanClassification, BulkClassification
from .question_theme import QuestionTheme1
from .question_yes_no import QuestionYesNo1


class QuestionMatch1(
        BooleanClassification[tuple[Question, Question]],
        task_name='question-match1'):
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

        #: Left question yes/no results.
        yes_no_left: QuestionYesNo1.Results | None = None

        #: Right question yes/no results.
        yes_no_right: QuestionYesNo1.Results | None = None

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                left=Question.of_dict(kwargs.pop('left')),
                right=Question.of_dict(kwargs.pop('right')),
                yes_no_left=(
                    QuestionYesNo1.Results.of_dict(kwargs.pop('yes_no_left'))
                    if 'yes_no_left' in kwargs else None),
                yes_no_right=(
                    QuestionYesNo1.Results.of_dict(kwargs.pop('yes_no_right'))
                    if 'yes_no_right' in kwargs else None),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['left'] = self.left.to_dict()
            t['right'] = self.right.to_dict()
            t['yes_no_left'] = (
                self.yes_no_left.to_dict()
                if self.yes_no_left is not None else None)
            t['yes_no_right'] = (
                self.yes_no_right.to_dict()
                if self.yes_no_right is not None else None)
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(),
                self.left.to_json(),
                self.right.to_json(),
                (self.yes_no_left.to_json()
                 if self.yes_no_left is not None else None),
                (self.yes_no_right.to_json()
                 if self.yes_no_right is not None else None))

    # Theme task constructor.
    theme_task_constr: Callable[..., QuestionTheme1] | None

    # Yes/no task constructor.
    yes_no_constr: Callable[..., QuestionYesNo1] | None

    def __init__(
            self,
            input: tuple[Question, Question],
            theme_test: Callable[..., QuestionTheme1] | bool | None = None,
            yes_no_test: Callable[..., QuestionYesNo1] | bool | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(input, **kwargs)
        if theme_test is None or theme_test is False:
            self.theme_task_constr = None
        elif theme_test is True:
            self.theme_task_constr = functools.partial(
                QuestionTheme1, **kwargs)
        elif callable(theme_test):
            self.theme_task_constr = theme_test
        else:
            raise ValueError(f'bad theme test: {theme_test}')
        if yes_no_test is None or yes_no_test is False:
            self.yes_no_constr = None
        elif yes_no_test is True:
            self.yes_no_constr = functools.partial(
                QuestionYesNo1, **kwargs)
        elif callable(yes_no_test):
            self.yes_no_constr = yes_no_test
        else:
            raise ValueError(f'bad yes-no test: {yes_no_test}')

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

    # @override
    # def _run(
    #         self,
    #         results: Task.Results[BooleanClassification.Label]
    # ) -> Task.Results[BooleanClassification.Label]:
    #     assert isinstance(results, QuestionMatch1.Results)
    #     left, right = self.input
    #     try:
    #         if self.yes_no_constr:
    #             results.yes_no_left = self.yes_no_constr(left).run()
    #             assert isinstance(
    #                 results.yes_no_left, QuestionYesNo1.Results)
    #             results.yes_no_right = self.yes_no_constr(right).run()
    #             assert isinstance(
    #                 results.yes_no_right, QuestionYesNo1.Results)
    #             if results.yes_no_left.error:
    #                 raise self.Error(results.yes_no_left.error)
    #             if results.yes_no_right.error:
    #                 raise self.Error(results.yes_no_right.error)
    #             if results.yes_no_left.output != results.yes_no_right.output:
    #                 results.output = self.NO
    #                 return results
    #     except self.Error as err:
    #         _logger.error(err)
    #         results.error = str(err)
    #         err.results = results
    #         raise self.err
    #     return super()._run(results)


class QuestionMatch(
        BulkClassification[tuple[Question, Question]],
        task_name='question-match',
        subtask_class=QuestionMatch1):
    """Question match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=QuestionMatch1.Results):

        @override
        def _to_dataframe(
                self,
                results: BooleanClassification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, QuestionMatch1.Results)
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
