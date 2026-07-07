# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import pandas

from .._model import Variable
from .._typing import Any, Iterator, Self, override
from .classification import BooleanClassification, BulkClassification


class VariableYesNo1(
        BooleanClassification[Variable],
        task_name='variable-yes-no-1'):
    """Yes/no test."""

    class GroundTruth(BooleanClassification.GroundTruth[Variable]):

        @override
        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[dict[str, Any]]:
                for variable, label in self.items():
                    yield {
                        'variable': variable.label,
                        'variable_plain_text': variable.to_plain_text(
                            single_line=True),
                        'label': label}
            return pandas.DataFrame(list(it()))

    @dataclasses.dataclass(kw_only=True)
    class Results(BooleanClassification.Results):

        #: Variable.
        variable: Variable

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                variable=Variable.of_dict(kwargs.pop('variable')),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['variable'] = self.variable.to_dict()
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(), self.variable.to_json())

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            variable=self.input.to_plain_text(single_line=True),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: BooleanClassification.GroundTruthPair[Variable]
    ) -> dict[str, str]:
        variable, label = example.input, example.label
        return {'variable': variable.to_plain_text(single_line=True),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        return super()._make_results(
            variable=self.input, **kwargs)


class VariableYesNo(
        BulkClassification[Variable],
        task_name='variable-yes-no',
        subtask_class=VariableYesNo1):
    """Yes/no test (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=VariableYesNo1.Results):

        @override
        def _to_dataframe(
                self,
                results: BooleanClassification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, VariableYesNo1.Results)
            yield 'variable_label', results.variable.label,
            yield 'variable_plain_text', results.variable.to_plain_text(
                single_line=True)
