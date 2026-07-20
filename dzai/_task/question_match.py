# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import logging

import pandas

from .._model import Question
from .._typing import Any, Callable, Final, Iterable, Iterator, Self, override
from .classification import BooleanClassification, BulkClassification
from .question_theme import QuestionTheme1
from .question_yes_no import QuestionYesNo1

_logger: Final[logging.Logger] = logging.getLogger(__name__)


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

        #: Whether theme test is enabled.
        theme_test: bool

        #: Left question theme test results.
        theme_left: QuestionTheme1.Results | None = None

        #: Right question theme test results.
        theme_right: QuestionTheme1.Results | None = None

        #: Whether yes-no test is enabled.
        yes_no_test: bool

        #: Left question yes/no test results.
        yes_no_left: QuestionYesNo1.Results | None = None

        #: Right question yes/no test results.
        yes_no_right: QuestionYesNo1.Results | None = None

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            theme_left = kwargs.pop('theme_left')
            theme_right = kwargs.pop('theme_right')
            yes_no_left = kwargs.pop('yes_no_left')
            yes_no_right = kwargs.pop('yes_no_right')
            return super()._of_kwargs(
                left=Question.of_dict(kwargs.pop('left')),
                right=Question.of_dict(kwargs.pop('right')),
                theme_test=kwargs.pop('theme_test'),
                theme_left=(QuestionTheme1.Results.of_dict(
                    theme_left) if theme_left else None),
                theme_right=(QuestionTheme1.Results.of_dict(
                    theme_right) if theme_right else None),
                yes_no_test=kwargs.pop('yes_no_test'),
                yes_no_left=(QuestionYesNo1.Results.of_dict(
                    yes_no_left) if yes_no_left else None),
                yes_no_right=(QuestionYesNo1.Results.of_dict(
                    yes_no_right) if yes_no_right else None),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['left'] = self.left.to_dict()
            t['right'] = self.right.to_dict()
            t['theme_test'] = self.theme_test
            t['theme_left'] = (
                self.theme_left.to_dict()
                if self.theme_left is not None else None)
            t['theme_right'] = (
                self.theme_right.to_dict()
                if self.theme_right is not None else None)
            t['yes_no_test'] = self.yes_no_test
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
                self.theme_test,
                self.yes_no_test)

        @override
        def _dump(self) -> Iterator[str]:
            yield from QuestionYesNo1.Results._dump_static(
                (self.left, self.right), *self._dump_test_helper())

        def _dump_test_helper(self) -> Iterator[
                tuple[str, str | None, str | None, str | None]]:
            if self.theme_left:
                yield (self.theme_left.task_name + ' (left)',
                       self.theme_left.output,
                       self.theme_left.error,
                       self.theme_left.true_label)
            if self.theme_right:
                yield (self.theme_right.task_name + ' (right)',
                       self.theme_right.output,
                       self.theme_right.error,
                       self.theme_right.true_label)
            if self.yes_no_left:
                yield (self.yes_no_left.task_name + ' (left)',
                       self.yes_no_left.output,
                       self.yes_no_left.error,
                       self.yes_no_left.true_label)
            if self.yes_no_right:
                yield (self.yes_no_right.task_name + ' (right)',
                       self.yes_no_right.output,
                       self.yes_no_right.error,
                       self.yes_no_right.true_label)
            yield (self.task_name, self.output, self.error, self.true_label)

    # Theme task constructor.
    theme_task_constr: Callable[..., QuestionTheme1] | None

    # Yes/no task constructor.
    yes_no_task_constr: Callable[..., QuestionYesNo1] | None

    def __init__(
            self,
            input: tuple[Question, Question],
            theme_test: Callable[..., QuestionTheme1] | None = None,
            yes_no_test: Callable[..., QuestionYesNo1] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(input, **kwargs)
        if not theme_test:
            self.theme_task_constr = None
        elif callable(theme_test):
            self.theme_task_constr = theme_test
        else:
            raise ValueError(f'bad theme test: {theme_test}')
        if yes_no_test is None:
            self.yes_no_task_constr = None
        elif callable(yes_no_test):
            self.yes_no_task_constr = yes_no_test
        else:
            raise ValueError(f'bad yes-no test: {yes_no_test}')

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            left_question=self.input[0].to_text(items=False),
            left_answers=self.input[0].to_text(text=False),
            right_question=self.input[1].to_text(items=False),
            right_answers=self.input[1].to_text(text=False),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: BooleanClassification.GroundTruthPair[
                tuple[Question, Question]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        return {'left_question': left.to_text(items=False),
                'left_answers': left.to_text(text=False),
                'right_question': right.to_text(items=False),
                'right_answers': right.to_text(text=False),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        return super()._make_results(
            left=self.input[0],
            right=self.input[1],
            theme_test=self.theme_task_constr is not None,
            yes_no_test=self.yes_no_task_constr is not None,
            **kwargs)

    @override
    def _run(self, results: Any) -> Results:
        assert isinstance(results, QuestionMatch1.Results)
        left, right = self.input
        try:
            if self.theme_task_constr:
                theme_left = self.theme_task_constr(left).run()
                assert isinstance(theme_left, QuestionTheme1.Results)
                results.theme_left = theme_left
                if theme_left.error:
                    raise self.Error(
                        theme_left.error, results=results)  # pyright: ignore
                theme_right = self.theme_task_constr(right).run()
                assert isinstance(theme_right, QuestionTheme1.Results)
                results.theme_right = theme_right
                if theme_right.error:
                    raise self.Error(
                        theme_right.error, results=results)  # pyright: ignore
                if theme_left.output != theme_right.output:
                    results.output = self.NO
                    return results  # theme mismatch
            if self.yes_no_task_constr:
                yes_no_left = self.yes_no_task_constr(left).run()
                assert isinstance(yes_no_left, QuestionYesNo1.Results)
                results.yes_no_left = yes_no_left
                if yes_no_left.error:
                    raise self.Error(
                        yes_no_left.error, results=results)  # pyright: ignore
                yes_no_right = self.yes_no_task_constr(right).run()
                assert isinstance(yes_no_right, QuestionYesNo1.Results)
                results.yes_no_right = yes_no_right
                if yes_no_right.error:
                    raise self.Error(
                        yes_no_right.error, results=results)  # pyright: ignore
                if yes_no_left.output != yes_no_right.output:
                    results.output = self.NO
                    return results  # yes/no mismatch
        except self.Error as err:
            _logger.error(err)
            results.error = str(err)
            raise err from None
        return super()._run(results)  # type: ignore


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
        return cls(list(cls._iterate_question_pairs(input)), *args, **kwargs)

    @classmethod
    def _iterate_question_pairs(
            cls,
            input: Iterable[Iterable[Question]]
    ) -> Iterator[tuple[Question, Question]]:
        for x, y in itertools.combinations(input, 2):
            yield from itertools.product(x, y)
