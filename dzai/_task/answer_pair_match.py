# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import pandas

from .._model import Question
from .._typing import Any, ClassVar, Iterator, Self, override
from .classification import BulkClassification, Classification


class AnswerPairMatch1(
        Classification[tuple[Question.Answer, Question.Answer]],
        task_name='answer-pair-match1'):
    """Answer pair match."""

    #: The "subset" label.
    SUB: ClassVar[Classification.Label] = Classification.as_label('sub')

    #: The "superset" label.
    SUP: ClassVar[Classification.Label] = Classification.as_label('sup')

    #: The "equal" label.
    EQ: ClassVar[Classification.Label] = Classification.as_label('eq')

    #: The "not equal" label.
    NE: ClassVar[Classification.Label] = Classification.as_label('ne')

    #: Classification labels.
    labels = (SUB, SUP, EQ, NE)

    @dataclasses.dataclass(frozen=True)
    class GroundTruthPair(Classification.GroundTruthPair[
            tuple[Question.Answer, Question.Answer]]):

        @classmethod
        @override
        def normalize_input(
                cls,
                input: tuple[Question.Answer, Question.Answer]
        ) -> tuple[Question.Answer, Question.Answer]:
            return tuple(sorted(input))  # type: ignore

    class GroundTruth(
            Classification.GroundTruth[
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
                        'left_question_plain_text':
                        l.question.to_plain_text(single_line=True),
                        'left_answer_label': l.label,
                        'left_answer_text': l.text,
                        'right_question_label': r.question.label,
                        'right_question_plain_text':
                        r.question.to_plain_text(single_line=True),
                        'right_answer_label': r.label,
                        'right_answer_text': r.text,
                        'label': label}
            return pandas.DataFrame(list(it()))

    @dataclasses.dataclass(kw_only=True)
    class Results(Classification.Results):
        """Answer pair match results."""

        #: Left answer.
        left: Question.Answer

        #: Right answer.
        right: Question.Answer

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            left = Question.Answer.of_dict(kwargs.pop('left_answer'))
            left.question = Question.of_dict(kwargs.pop('left_question'))
            right = Question.Answer.of_dict(kwargs.pop('right_answer'))
            right.question = Question.of_dict(kwargs.pop('right_question'))
            return super()._of_kwargs(left=left, right=right, **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            assert self.left.question is not None
            assert self.right.question is not None
            t['left_question'] = self.left.question.to_dict()
            t['left_answer'] = self.left.to_dict()
            t['right_question'] = self.right.question.to_dict()
            t['right_answer'] = self.right.to_dict()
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
                self.right.to_json())

    @override
    def _generate_llm_input(self) -> str:
        left, right = self.input
        assert left.question is not None
        assert right.question is not None
        return self.prompt_template.format(
            left_question=left.question.to_plain_text(single_line=True),
            left_answer=left.text,
            right_question=right.question.to_plain_text(single_line=True),
            right_answer=right.text,
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: Classification.GroundTruthPair[
                tuple[Question.Answer, Question.Answer]]
    ) -> dict[str, str]:
        (left, right), label = example.input, example.label
        assert left.question is not None
        assert right.question is not None
        return {
            'left_question': left.question.to_plain_text(single_line=True),
            'left_answer': left.text,
            'right_question': right.question.to_plain_text(single_line=True),
            'right_answer': right.text,
            'label': label}

    @override
    def _parse_llm_output(self, text: str) -> Classification.Label:
        return super()._parse_llm_output(text.strip('\'" \t\n'))

    @override
    def _make_results(self, **kwargs: Any) -> Classification.Results:
        return super()._make_results(
            left=self.input[0],
            right=self.input[1],
            **kwargs)


class AnswerPairMatch(
        BulkClassification[tuple[Question.Answer, Question.Answer]],
        task_name='answer-pair-match',
        subtask_class=AnswerPairMatch1):
    """Answer pair match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=AnswerPairMatch1.Results):
        """Answer pair match task results."""

        @override
        def _to_dataframe(
                self,
                results: Classification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, AnswerPairMatch1.Results)
            assert results.left.question is not None
            assert results.right.question is not None
            yield ('left_question_label',
                   results.left.question.label)
            yield ('left_question_plain_text',
                   results.left.question.to_plain_text(single_line=True))
            yield ('left_answer_label',
                   results.left.label)
            yield ('left_answer_text',
                   results.left.text)
            yield ('right_question_label',
                   results.right.question.label)
            yield ('right_question_plain_text',
                   results.right.question.to_plain_text(single_line=True))
            yield ('right_answer_label',
                   results.right.label)
            yield ('right_answer_text',
                   results.right.text)
