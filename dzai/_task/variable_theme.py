# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

import pandas

from .._model import Variable
from .._typing import Any, Iterator, Self, Sequence, override
from .classification import BulkClassification, Classification
from .task import Task


class VariableTheme1(
        Classification[Variable],
        task_name='variable-theme1'):
    """Theme test."""

    # This is overwritten in the constructor.
    labels = ()

    # Themes.
    themes: tuple[str, ...]

    def __init__(
            self,
            input: Variable,
            themes: Sequence[str],
            **kwargs: Any
    ) -> None:
        super().__init__(input=input, **kwargs)
        if not themes:
            raise ValueError('themes must not be empty')
        self.themes = tuple(themes)
        self.labels = self.themes  # type: ignore

    class GroundTruth(Classification.GroundTruth[Variable]):
        """Variable theme ground-truth mapping."""

        @override
        def to_dataframe(self) -> pandas.DataFrame:
            def it() -> Iterator[dict[str, Any]]:
                for variable, label in self.items():
                    yield {
                        'variable_label': variable.label,
                        'variable_plain_text': variable.to_plain_text(
                            single_line=True),
                        'label': label}
            return pandas.DataFrame(list(it()))

    @dataclasses.dataclass(kw_only=True)
    class Results(Classification.Results):
        """Variable theme results."""

        #: Variable.
        variable: Variable

        #: Themes.
        themes: list[str]

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                variable=Variable.of_dict(kwargs.pop('variable')),
                themes=kwargs.pop('themes'),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['variable'] = self.variable.to_dict()
            t['themes'] = self.themes
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(),
                self.variable.to_json(),
                self.themes)

    def _text_to_label(self, text: str) -> str:
        predicted_label = text.strip().lower()
        for label in self.themes:
            if predicted_label == label.lower():
                return label
        raise ValueError(f'failed to parse label from: {text}')

    @override
    def _parse_llm_output(self, text: str) -> Classification.Label:
        return super()._parse_llm_output(self._text_to_label(text))

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            variable=self.input.to_plain_text(single_line=True),
            themes=', '.join(self.themes),
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: Classification.GroundTruthPair[Variable]
    ) -> dict[str, str]:
        variable, label = example.input, example.label
        return {'variable': variable.to_plain_text(single_line=True),
                'themes': str(self.themes),
                'label': self._text_to_label(label)}

    @override
    def _make_results(self, **kwargs: Any) -> Classification.Results:
        return super()._make_results(
            variable=self.input,
            themes=self.themes,
            **kwargs)


class VariableTheme(
        BulkClassification[Variable],
        task_name='variable-theme',
        subtask_class=VariableTheme1):
    """Theme test (bulk)."""

    themes: tuple[Classification.Label, ...]

    def __init__(
            self,
            input: Sequence[Variable],
            themes: Sequence[Classification.TLabel],
            **kwargs: Any
    ) -> None:
        super().__init__(input=input, **kwargs)
        self.themes = tuple(map(Classification.as_label, themes))

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=VariableTheme1.Results):

        @override
        def _to_dataframe(
                self,
                results: Classification.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, VariableTheme1.Results)
            yield 'variable_label', results.variable.label
            yield 'variable_plain_text', results.variable.to_plain_text(
                single_line=True)
            yield 'themes', str(results.themes)

    def _make_subtask(
            self,
            input: Variable,
            **kwargs: Any
    ) -> Classification[Variable]:
        return super()._make_subtask(input=input, themes=self.themes, **kwargs)

    @override
    def _post_run(
            self,
            results: Task.Results[Sequence[Classification.Results]]
    ) -> Task.Results[Sequence[Classification.Results]]:
        assert isinstance(results, BulkClassification.Results)
        results.labels = self.themes
        return results
