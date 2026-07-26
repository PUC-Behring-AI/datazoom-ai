# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools
import logging

from .._model import Graph, Question
from .._typing import (
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Self,
    TypeAlias,
    override,
)
from .classification import BooleanClassification, BulkClassification
from .question_match import QuestionMatch1

TInput: TypeAlias = tuple[Question.Answer, Question.Answer]

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class AnswerMatch1(
        BooleanClassification[TInput],
        task_name='answer-match1'):
    """Answer match."""

    class GroundTruth(BooleanClassification.GroundTruth[TInput]):

        @classmethod
        @override
        def format(
                cls,
                input: TInput, /,
                verbose: bool | None = None,
                **kwargs: Any
        ) -> str:
            if verbose:
                return '\n'.join(
                    a.to_text(label=False) +
                    (' : ' + a.parent.to_text(sep=" ")) if a.parent else ''
                    for a in input)
            else:
                return ', '.join(a.full_label for a in input)

        def __init__(
                self,
                entries: Iterable[
                    tuple[TInput, BooleanClassification.Label]],
                transitive_closure: bool | None = None
        ) -> None:
            it, saved_entries = itertools.tee(entries, 2)

            def it_with_invs() -> Iterator[
                    tuple[TInput, BooleanClassification.Label]]:
                for (a, b), l in it:
                    yield (a, b), l
                    if l == AnswerMatch1.YES and a.text == b.text:
                        yield (b, a), l
            g = self._to_graph(it_with_invs()).transitive_closure()
            transitive_closure =\
                transitive_closure if transitive_closure is not None else True
            super().__init__(itertools.chain(saved_entries, (
                ((u, v), 'yes') for u, v in g.edges)))

        @classmethod
        def _to_graph(
                cls,
                entries: Iterable[tuple[TInput, BooleanClassification.TLabel]]
        ) -> Graph[Question.Answer]:
            def it() -> Iterator[tuple[Question.Answer, Question.Answer]]:
                for (left, right), label in entries:
                    if (BooleanClassification.as_label(label)
                            == QuestionMatch1.YES):
                        yield left, right
            return Graph[Question.Answer].of_edges(it())

        def to_graph(self) -> Graph[Question.Answer]:
            """Converts ground-truth to answer graph."""
            return self._to_graph(self.items())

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
            left_parent = Question.of_dict(kwargs.pop('left_question'))
            left = Question.Answer.of_dict(kwargs.pop('left_answer')).copy(
                parent=left_parent)
            right_parent = Question.of_dict(kwargs.pop('right_question'))
            right = Question.Answer.of_dict(kwargs.pop('right_answer')).copy(
                parent=right_parent)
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
            input: TInput,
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
        fmt = functools.partial(Question.to_text, labels=False, sep=' ')
        return self.prompt_template.format(
            left_question=fmt(left.question),
            left_answer=left.text,
            right_question=fmt(right.question),
            right_answer=right.text,
            examples=[self._generate_llm_input_format_example(ex, fmt)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: tuple[TInput, BooleanClassification.Label],
            fmt: Callable[[Question], str]
    ) -> dict[str, str]:
        (left, right), label = example
        assert left.question is not None
        assert right.question is not None
        return {
            'left_question': fmt(left.question),
            'left_answer': left.text,
            'right_question': fmt(right.question),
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
        BulkClassification[TInput],
        task_name='answer-match',
        subtask_class=AnswerMatch1):
    """Answer match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=AnswerMatch1.Results):
        pass
