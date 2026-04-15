# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import itertools
import re

from ..model import Question
from ..typing import Any, cast, Iterable, override, TypedDict
from .llm_classification_task import ClassificationTask
from .llm_task import LLM_Task


class QuestionTheme(ClassificationTask):
    """Tests whether a question can de sorted into one of the provided themes."""

    default_prompt = {
        'pt': LLM_Task._load_prompt('question-theme-pt.mustache'),
        'en': LLM_Task._load_prompt('question-theme-en.mustache'),
    }

    #: The question to classify.
    question: Question

    # The list of themes
    themes: list[str]

    # The translation of the themes
    translation: list[str]

    class Example(TypedDict):
        question: Question
        themes: list[str]
        prediction: str

    #: Examples.
    examples: list[Example]

    def __init__(
            self,
            question: Question,
            themes: list[str],
            translation: list[str] | None = None,
            examples: Iterable[Example] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.question = question
        self.translation = translation if translation else []
        self.examples = list(examples or [])
        self.classes = tuple(themes) # type:ignore
        self.regex = r'\b(' + '|'.join(itertools.chain(self.classes, self.translation)) + r')\b'

    def _text_to_prediction(self, text: str) -> str:
        _re_prediction: re.Pattern = re.compile(self.regex, re.IGNORECASE)
        
        m = _re_prediction.search(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse prediction from: {text}')
        out = m.group(1).lower()
        return out

    @override
    def _read_input(self) -> str:
        return self.prompt.format(
            question=self.question.to_plain_txt(True),
            themes=[theme.lower() for theme in self.classes],
            examples=[self._read_input_format_example(ex) 
                      for ex in self.examples])

    def _read_input_format_example(self, t: Example) -> dict[str, str]:
        return {
            'question': t['question'].to_plain_txt(True),
            'themes': t['themes'].__str__(),
            'prediction': t['prediction']}

    @override
    def _parse_output(self, text: str) -> str:
        return super()._parse_output(self._text_to_prediction(text))

    class Results(ClassificationTask.Results):
        """Question theme results."""

        #: Question.
        question: dict[str, Any]

    @override
    def run(self) -> Results:
        try:
            results = cast(QuestionTheme.Results, super().run())
            return self._run_patch_results(results)
        except self.RunError as err:
            self._run_patch_results(err.results)  # type: ignore
            raise err

    def _run_patch_results(self, t: Results) -> Results:
        t['question'] = self.question.to_dict()
        return t
