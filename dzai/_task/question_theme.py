# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools

from .._model import Question
from .._typing import Any, Callable, Sequence, override
from .classification import BulkClassification, Classification
from .question_yes_no import QuestionYesNo, QuestionYesNo1
from .task import Task


class QuestionTheme1(
        Classification[Question],
        task_name='question-theme1'):
    """Theme test."""

    class GroundTruth(QuestionYesNo1.GroundTruth):
        pass

    @dataclasses.dataclass(kw_only=True)
    class Results(QuestionYesNo1.Results):
        pass

    # This is overwritten in the constructor.
    labels = ()

    # Themes.
    themes: tuple[Classification.Label, ...]

    def __init__(
            self,
            input: Question,
            themes: Sequence[Classification.TLabel],
            **kwargs: Any
    ) -> None:
        super().__init__(input=input, **kwargs)
        if not themes:
            raise ValueError('themes must not be empty')
        self.themes = tuple(map(Classification.as_label, themes))
        self.labels = tuple(self.themes)  # type: ignore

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
        fmt = functools.partial(Question.to_text, labels=False, sep=' ')
        return self.prompt_template.format(
            question=fmt(self.input),
            themes=', '.join(self.themes),
            examples=[self._generate_llm_input_format_example(ex, fmt)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: tuple[Question, Classification.Label],
            fmt: Callable[[Question], str]
    ) -> dict[str, str]:
        question, label = example
        return {'question': fmt(question),
                'themes': ', '.join(self.themes),
                'label': self._text_to_label(label)}

    @override
    def _make_results(self, **kwargs: Any) -> Classification.Results:
        return super()._make_results(
            question=self.input,
            **kwargs)


class QuestionTheme(
        BulkClassification[Question],
        task_name='question-theme',
        subtask_class=QuestionTheme1):
    """Theme test (bulk)."""

    #: Themes.
    themes: tuple[Classification.Label, ...]

    def __init__(
            self,
            input: Sequence[Question],
            themes: Sequence[Classification.TLabel],
            **kwargs: Any
    ) -> None:
        super().__init__(input=input, **kwargs)
        self.themes = tuple(map(Classification.as_label, themes))

    @dataclasses.dataclass(kw_only=True)
    class Results(
            QuestionYesNo.Results,
            subtask_results_class=QuestionTheme1.Results):
        pass

    def _make_subtask(
            self,
            input: Question,
            **kwargs: Any
    ) -> Classification[Question]:
        return super()._make_subtask(
            input=input, themes=self.themes, **kwargs)

    @override
    def _post_run(
            self,
            results: Task.Results[Sequence[Classification.Results]]
    ) -> Task.Results[Sequence[Classification.Results]]:
        results = super()._post_run(results)
        assert isinstance(results, BulkClassification.Results)
        results.labels = self.themes
        return results
