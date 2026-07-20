# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import logging

import pandas

from .._model import Question
from .._typing import (
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Self,
    override,
)
from .classification import BooleanClassification, BulkClassification
from .question_match import QuestionMatch1

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class AnswerMatch1(
        BooleanClassification[tuple[Question.Answer, Question.Answer]],
        task_name='answer-match1'):
    """Answer match."""

    @dataclasses.dataclass(frozen=True)
    class GroundTruthPair(BooleanClassification.GroundTruthPair[
            tuple[Question.Answer, Question.Answer]]):

        @classmethod
        @override
        def normalize_input(
                cls,
                input: tuple[Question.Answer, Question.Answer]
        ) -> tuple[Question.Answer, Question.Answer]:
            return tuple(sorted(input))  # type: ignore

    class GroundTruth(
            BooleanClassification.GroundTruth[
                tuple[Question.Answer, Question.Answer]],
            ground_truth_pair_class=GroundTruthPair):

        @override
        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[dict[str, Any]]:
                for (l, r), label in self.items():  # noqa: E741
                    assert l.question is not None
                    assert r.question is not None
                    yield {
                        'left_question_label': l.question.label,
                        'left_question_text': l.question.to_text(),
                        'left_answer_label': l.label,
                        'left_answer_text': l.text,
                        'right_question_label': r.question.label,
                        'right_question_text': r.question.to_text(),
                        'right_answer_label': r.label,
                        'right_answer_text': r.text,
                        'label': label}
            return pandas.DataFrame(list(it()))

    @dataclasses.dataclass(kw_only=True)
    class Results(BooleanClassification.Results):
        """Answer pair match results."""

        #: Left answer.
        left: Question.Answer

        #: Right answer.
        right: Question.Answer

        #: Whether question match test is enabled.
        question_match_test: bool

        #: Question match test results.
        question_match: QuestionMatch1.Results | None = None

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            question_match = kwargs.pop('question_match')
            left = Question.Answer.of_dict(kwargs.pop('left_answer'))
            left.parent = Question.of_dict(kwargs.pop('left_question'))
            right = Question.Answer.of_dict(kwargs.pop('right_answer'))
            right.parent = Question.of_dict(kwargs.pop('right_question'))
            return super()._of_kwargs(
                left=left,
                right=right,
                question_match=(QuestionMatch1.Results.of_dict(
                    question_match) if question_match else None),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            assert self.left.question is not None
            assert self.right.question is not None
            t['left_question'] = self.left.question.to_dict()
            t['left_answer'] = self.left.to_dict()
            t['right_question'] = self.right.question.to_dict()
            t['right_answer'] = self.right.to_dict()
            t['question_match_test'] = self.question_match_test
            t['question_match'] = (
                self.question_match.to_dict()
                if self.question_match is not None else None)
            return t

        @override
        def digest(self) -> str:
            assert self.left.question is not None
            assert self.right.question is not None
            return self._hexdigest(
                super().digest(),
                self.left.question.to_json(),
                self.left.to_json(),
                self.right.question.to_json(),
                self.right.to_json(),
                self.question_match_test)

        @override
        def _dump(self) -> Iterator[str]:
            from .question_yes_no import QuestionYesNo1
            yield from QuestionYesNo1.Results._dump_static(
                (self.left, self.right), *self._dump_test_helper())

        def _dump_test_helper(self) -> Iterator[
                tuple[str, str | None, str | None, str | None]]:
            if self.question_match:
                yield from self.question_match._dump_test_helper()
            yield (self.task_name, self.output, self.error, self.true_label)

    # Question match task constructor.
    question_match_task_constr: Callable[..., QuestionMatch1] | None

    def __init__(
            self,
            input: tuple[Question.Answer, Question.Answer],
            question_match_test: Callable[..., QuestionMatch1] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(input, **kwargs)
        if not question_match_test:
            self.question_match_task_constr = None
        elif callable(question_match_test):
            self.question_match_task_constr = question_match_test
        else:
            raise ValueError(
                f'bad question match test: {question_match_test}')

    @override
    def _generate_llm_input(self) -> str:
        left, right = self.input
        assert left.question is not None
        assert right.question is not None
        return self.prompt_template.format(
            left_question=left.question.to_text(),
            left_answer=left.text,
            right_question=right.question.to_text(),
            right_answer=right.text,
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: BooleanClassification.GroundTruthPair[
                tuple[Question.Answer, Question.Answer]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        assert left.question is not None
        assert right.question is not None
        return {
            'left_question': left.question.to_text(),
            'left_answer': left.text,
            'right_question': right.question.to_text(),
            'right_answer': right.text,
            'label': label}

    # @override
    # def _parse_llm_output(self, text: str) -> BooleanClassification.Label:
    #     return super()._parse_llm_output(text.strip('\'" \t\n'))

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        return super()._make_results(
            left=self.input[0],
            right=self.input[1],
            question_match_test=self.question_match_task_constr is not None,
            **kwargs)

    @override
    def _run(self, results: Any) -> Results:
        assert isinstance(results, AnswerMatch1.Results)
        left, right = self.input
        try:
            if self.question_match_task_constr:
                question_match = self.question_match_task_constr(
                    (left.question, right.question)).run()
                assert isinstance(question_match, QuestionMatch1.Results)
                results.question_match = question_match
                if question_match.error:
                    raise self.Error(
                        question_match.error,
                        results=results)  # pyright: ignore
                if question_match.output != self.YES:
                    results.output = self.NO
                    return results  # question mismatch
        except self.Error as err:
            _logger.error(err)
            results.error = str(err)
            raise err from None
        return super()._run(results)  # type: ignore


class AnswerMatch(
        BulkClassification[tuple[Question.Answer, Question.Answer]],
        task_name='answer-match',
        subtask_class=AnswerMatch1):
    """Answer match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=AnswerMatch1.Results):

        @override
        def _to_dataframe(
                self,
                results: BooleanClassification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, AnswerMatch1.Results)
            assert results.left.question is not None
            assert results.right.question is not None
            yield 'left_question_label', results.left.question.label
            yield 'left_question_text', results.left.question.to_text()
            yield 'left_answer_label', results.left.label
            yield 'left_answer_text', results.left.text
            yield 'right_question_label', results.right.question.label
            yield 'right_question_text', results.right.question.to_text()
            yield 'right_answer_label', results.right.label
            yield 'right_answer_text', results.right.text

    @classmethod
    def of_pairwise_combination(
            cls,
            input: Iterable[Iterable[Question]],
            *args: Any,
            **kwargs: Any
    ) -> Self:
        """Creates task from pairwise combination of questions in input."""
        return cls(list(cls._iterate_answer_pairs(
            cls._iterate_question_pairs(input))), *args, **kwargs)

    @classmethod
    def _iterate_question_pairs(
            cls,
            input: Iterable[Iterable[Question]]
    ) -> Iterator[tuple[Question, Question]]:
        for x, y in itertools.combinations(input, 2):
            yield from itertools.product(x, y)

    @classmethod
    def _iterate_answer_pairs(
            cls,
            input: Iterator[tuple[Question, Question]]
    ) -> Iterator[tuple[Question.Answer, Question.Answer]]:
        for x, y in input:
            yield from itertools.product(x.answers, y.answers)
