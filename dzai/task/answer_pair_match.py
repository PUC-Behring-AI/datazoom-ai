# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Question
from ..typing import Any, ClassVar, Iterator, override, Self
from .classification import BulkClassification as BulkC
from .classification import Classification as C


class AnswerPairMatch1(
        C[tuple[Question.Answer, Question.Answer]],
        task_name='answer-pair-match1'):
    """Answer similarity."""

    #: The "subset" label.
    SUB: ClassVar[C.Label] = C.as_label('sub')

    #: The "superset" label.
    SUP: ClassVar[C.Label] = C.as_label('sup')

    #: The "equal" label.
    EQ: ClassVar[C.Label] = C.as_label('eq')

    #: The "not equal" label.
    NE: ClassVar[C.Label] = C.as_label('ne')

    #: Classification labels.
    labels = (SUB, SUP, EQ, NE)

    class GroundTruth(C.GroundTruth[
            tuple[Question.Answer, Question.Answer]]):
        """Answer pair match ground-truth mapping."""

        def symmetric(self) -> Self:
            """Extends ground-truth with converse answer pairs."""
            def it() -> Iterator[C.GroundTruthPair[
                    tuple[Question.Answer, Question.Answer]]]:
                for t in self.pairs():
                    yield t
                    if t.label == AnswerPairMatch1.SUB:
                        label: C.Label = AnswerPairMatch1.SUP
                    elif t.label == AnswerPairMatch1.SUP:
                        label = AnswerPairMatch1.SUB
                    else:
                        label = t.label
                    yield type(t)((t.input[1], t.input[0]), label)
            return type(self)(it())

        def to_dataframe(self) -> Any:
            """Converts ground-truth to data frame."""
            import pandas

            def it() -> Iterator[dict[str, Any]]:
                for (l, r), label in self.items():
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

        def to_summary_dataframe(self) -> Any:
            """Converts ground-truth to summary data frame."""
            import pandas
            df = self.to_dataframe()
            return pandas.concat(
                [df['label'].value_counts(),
                 df['label'].value_counts(normalize=True)], axis=1)

        def _repr_markdown_(self) -> Any:
            return self.to_summary_dataframe().to_markdown()

    @dataclasses.dataclass(kw_only=True)
    class Results(C.Results):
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

    #: Prompt template indexed by language tag.
    default_prompt_templates = {
        'pt': C._load_default_prompt_template(
            'answer-pair-match-pt.mustache'),
        'en': C._load_default_prompt_template(
            'answer-pair-match-en.mustache')}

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
            example: C.GroundTruthPair[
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
    def _parse_llm_output(self, text: str) -> C.Label:
        return super()._parse_llm_output(text.strip('\'" \t\n'))

    @override
    def _make_results(self, **kwargs: Any) -> C.Results:
        return super()._make_results(
            left=self.input[0], right=self.input[1], **kwargs)


class AnswerPairMatch(
        BulkC[tuple[Question.Answer, Question.Answer]],
        task_name='answer-pair-match'):
    """Answer similarity (bulk)."""

    @classmethod
    @override
    def _get_subtask_class(cls) -> type[C]:
        return AnswerPairMatch1

    @dataclasses.dataclass
    class Results(BulkC.Results):
        """Answer pair match task results."""

        @classmethod
        @override
        def _get_subtask_results_class(cls) -> type[C.Results]:
            return AnswerPairMatch1.Results

        @override
        def _to_dataframe(
                self,
                results: C.Results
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

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        if self.ground_truth is not None:
            # Make sure that the converse pairs are defined in ground-truth.
            assert isinstance(
                self.ground_truth, AnswerPairMatch1.GroundTruth)
            self.ground_truth = self.ground_truth.symmetric()
