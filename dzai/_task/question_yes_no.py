# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import pandas

from .._model import Question
from .._typing import Any, Iterable, Iterator, Self, override
from .classification import BooleanClassification, BulkClassification


class QuestionYesNo1(
        BooleanClassification[Question],
        task_name='question-yes-no1'):
    """Yes/no test."""

    class GroundTruth(BooleanClassification.GroundTruth[Question]):

        @override
        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[dict[str, Any]]:
                for question, label in self.items():
                    yield {
                        'question': question.label,
                        'question_text': question.to_text(),
                        'label': label}
            return pandas.DataFrame(list(it()))

    @dataclasses.dataclass(kw_only=True)
    class Results(BooleanClassification.Results):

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
                super().digest(),
                self.question.to_json())

        @override
        def _dump(self) -> Iterator[str]:
            yield from self._dump_static(
                (self.question,),
                (self.task_name, self.output, self.error, self.true_label))

        @staticmethod
        def _dump_static(
                objects: Iterable[Question | Question.Answer],
                *tests: tuple[str, str | None, str | None, str | None] | None
        ) -> Iterator[str]:
            for obj in objects:
                if isinstance(obj, Question):
                    yield f'{obj.label}. {obj.to_text()}'
                elif isinstance(obj, Question.Answer):
                    if obj.question:
                        yield (f'{obj.question.label}({obj.label}). '
                               f'{obj.to_text()} : {obj.question.text}')
                    else:
                        yield obj.to_text()
                else:
                    raise TypeError(f'bad object: {obj}')
            for test in tests:
                if not test:
                    continue
                task_name, output, error, true_label = test
                if output is not None:
                    assert error is None
                    line = f'{task_name}: {output}'
                    if true_label:
                        if output == true_label:
                            line += ' ✓'
                        else:
                            line += f' ❌ (expected: {true_label})'
                    yield line
                else:
                    assert error is not None
                    yield f'{task_name}: ***ERROR***: {error}'

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            question=self.input.to_text(),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: BooleanClassification.GroundTruthPair[Question]
    ) -> dict[str, str]:
        question, label = example.input, example.label
        return {'question': question.to_text(),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        return super()._make_results(
            question=self.input,
            **kwargs)


class QuestionYesNo(
        BulkClassification[Question],
        task_name='question-yes-no',
        subtask_class=QuestionYesNo1):
    """Yes/no test (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=QuestionYesNo1.Results):

        @override
        def _to_dataframe(
                self,
                results: BooleanClassification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, QuestionYesNo1.Results)
            yield 'question_label', results.question.label,
            yield 'question_text', results.question.to_text()
