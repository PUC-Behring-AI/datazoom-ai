# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Question
from ..typing import Any, Iterator, override, Self
from .classification import BooleanClassification as C
from .classification import BulkClassification as BulkC


class QuestionYesNo1(
        C[Question],
        task_name='question-yes-no-1'):
    """Yes/no test."""

    class GroundTruth(C.GroundTruth[Question]):
        """Question yes/no ground-truth mapping."""

        def to_dataframe(self) -> Any:
            """Converts ground-truth to data frame."""
            import pandas

            def it() -> Iterator[dict[str, Any]]:
                for question, label in self.items():
                    yield {
                        'question': question.label,
                        'question_plain_text': question.to_plain_text(
                            single_line=True),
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
        """Question yes/no results."""

        #: Question.
        question: Question

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                question=Question.of_dict(kwargs.pop('question')),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['question'] = self.question.to_dict()
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(), self.question.to_json())

    default_prompt_templates = {
        'pt': C._load_default_prompt_template(
            'question-yes-no-pt.mustache'),
        'en': C._load_default_prompt_template(
            'question-yes-no-en.mustache')}

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            question=self.input.to_plain_text(single_line=True),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: C.GroundTruthPair[Question]
    ) -> dict[str, str]:
        question, label = example.input, example.label
        return {'question': question.to_plain_text(single_line=True),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> C.Results:
        return super()._make_results(
            question=self.input, **kwargs)


class QuestionYesNo(
        BulkC[Question],
        task_name='question-yes-no'):
    """Yes/no test (bulk)."""

    @classmethod
    @override
    def _get_subtask_class(cls) -> type[C]:
        return QuestionYesNo1

    @dataclasses.dataclass
    class Results(BulkC.Results):
        """Question yes/no results."""

        @classmethod
        @override
        def _get_subtask_results_class(cls) -> type[C.Results]:
            return QuestionYesNo1.Results

        @override
        def _to_dataframe(
                self,
                results: C.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, QuestionYesNo1.Results)
            yield 'question_label', results.question.label,
            yield 'question_plain_text', results.question.to_plain_text(
                single_line=True)
