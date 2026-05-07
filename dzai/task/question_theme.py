# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import re

from ..model import Question
from ..typing import Any, Iterator, override, Self, Sequence
from .classification import BulkClassification as BulkC
from .classification import Classification as C
from .task import Task


class QuestionTheme1(C[Question]):
    """Tests which of the provided themes a question is better sorted into."""
    #: The input with the question to classify.
    input: Question

    # The themes.
    themes: list[str]

    # The labels.
    labels = ()

    # The translation of the themes
    translation: list[str]

    def __init__(
            self,
            input: Question,
            themes: list[str],
            translation: list[str] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(input=input, **kwargs)
        self.themes = themes
        self.translation = translation if translation else []
        self.labels = tuple(themes)  # type: ignore
        self.regex = r'\b(' + '|'.join(itertools.chain(
            self.labels, self.translation)) + r')\b'

    class GroundTruth(C.GroundTruth[Question]):
        """Question theme ground-truth mapping."""

        def to_dataframe(self) -> Any:
            """Converts ground-truth to data frame."""
            import pandas

            def it() -> Iterator[dict[str, Any]]:
                for question, label in self.items():
                    yield {
                        'question_label': question.label,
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
        """Question theme results."""

        #: Question.
        question: Question

        #: Themes.
        themes: list[str]

        @classmethod
        @override
        def _of_kwargs(cls, /, **kwargs: Any) -> Self:
            return super()._of_kwargs(
                question=Question.of_dict(kwargs.pop('question')),
                themes=kwargs.pop('themes'),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['question'] = self.question.to_dict()
            t['themes'] = self.themes
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(),
                self.question.to_json(),
                self.themes
            )

    default_prompt_templates = {
        'pt': C._load_default_prompt_template(
            'question-theme-pt.mustache'),
        'en': C._load_default_prompt_template(
            'question-theme-en.mustache')}

    def _text_to_label(self, text: str) -> str:
        _re_prediction: re.Pattern = re.compile(self.regex, re.IGNORECASE)
        m = _re_prediction.search(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse prediction from: {text}')
        out = m.group(1).lower()
        return out

    @override
    def _parse_llm_output(self, text: str) -> C.Label:
        return super()._parse_llm_output(self._text_to_label(text))

    @override
    def _generate_llm_input(self) -> str:
        return self.prompt_template.format(
            question=self.input.to_plain_text(single_line=True),
            themes=[theme.lower() for theme in self.themes],
            examples=[self._generate_llm_input_format_example(ex)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: C.GroundTruthPair[Question]
    ) -> dict[str, str]:
        question, label = example.input, example.label
        return {'question': question.to_plain_text(single_line=True),
                'themes': str(self.themes),
                'label': self._text_to_label(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> C.Results:
        return super()._make_results(
            question=self.input, themes=self.themes, **kwargs)


class QuestionTheme(BulkC[Question]):
    """Computes question theme for multiple questions."""

    themes: tuple[C.Label, ...]

    def __init__(
            self,
            input: Sequence[Question],
            themes: Sequence[C.TLabel],
            **kwargs: Any
    ) -> None:
        super().__init__(input=input, **kwargs)
        self.themes = tuple(map(C.as_label, themes))

    @classmethod
    @override
    def _get_subtask_class(cls) -> type[C]:
        return QuestionTheme1

    @dataclasses.dataclass
    class Results(BulkC.Results):
        """Question theme results."""

        @classmethod
        @override
        def _get_subtask_results_class(cls) -> type[C.Results]:
            return QuestionTheme1.Results

        @override
        def _to_dataframe(
                self,
                results: C.Results
        ) -> Iterator[tuple[str, Any]]:
            assert isinstance(results, QuestionTheme1.Results)
            yield 'question_label', results.question.label
            yield 'question_plain_text', results.question.to_plain_text(
                single_line=True)
            yield 'themes', str(results.themes)

    def _make_subtask(
            self,
            input: Question,
            **kwargs: Any
    ) -> C[Question]:
        return super()._make_subtask(input=input, themes=self.themes, **kwargs)

    @override
    def _post_run(
            self,
            results: Task.Results[Sequence[C.Results]]
    ) -> Task.Results[Sequence[C.Results]]:
        assert isinstance(results, BulkC.Results)
        results.labels = self.themes
        return results
