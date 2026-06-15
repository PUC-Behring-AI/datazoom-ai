# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from ..model import Variable
from ..typing import Any, Iterator, override, Self
from .classification import BooleanClassification as C
from .classification import BulkClassification as BulkC


class VariableYesNo1(
        C[Variable],
        task_name='variable-yes-no-1',
        default_prompt_templates={
            'pt': 'variable-yes-no-pt.mustache',
            'en': 'variable-yes-no-en.mustache'}):
    """Yes/no test."""

    class GroundTruth(C.GroundTruth[Variable]):
        """Variable yes/no ground-truth mapping."""

        def to_dataframe(self) -> Any:
            """Converts ground-truth to data frame."""
            import pandas

            def it() -> Iterator[dict[str, Any]]:
                for variable, label in self.items():
                    yield {
                        'variable': variable.label,
                        'variable_plain_text': variable.to_plain_text(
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
        """Variable yes/no results."""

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
            example: C.GroundTruthPair[Variable]
    ) -> dict[str, str]:
        variable, label = example.input, example.label
        return {'variable': variable.to_plain_text(single_line=True),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> C.Results:
        return super()._make_results(
            variable=self.input, **kwargs)


class VariableYesNo(
        BulkC[Variable],
        task_name='variable-yes-no',
        subtask_class=VariableYesNo1):
    """Yes/no test (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkC.Results,
            subtask_results_class=VariableYesNo1.Results):
        """Variable yes/no results."""

        @override
        def _to_dataframe(
                self,
                results: C.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, VariableYesNo1.Results)
            yield 'variable_label', results.variable.label,
            yield 'variable_plain_text', results.variable.to_plain_text(
                single_line=True)
