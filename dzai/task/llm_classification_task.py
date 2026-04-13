# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import logging
import re

from langchain_core.prompts import PromptTemplate

from ..typing import Any, cast, ClassVar, Final, override
from .llm_task import LLM_Task

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class ClassificationTask(LLM_Task):
    """LLM-backed classification task."""

    #: Default language.
    default_language: ClassVar[str] = 'en'

    #: Default prompt template indexed by language tag.
    default_prompt: ClassVar[dict[str, PromptTemplate]]

    #: Prompt.
    prompt: PromptTemplate

    #: Prediction classes.
    classes: ClassVar[tuple[str, ...]]

    @abc.abstractmethod
    def __init__(
            self,
            language: str | None = None,
            prompt: PromptTemplate | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.language = language or self.default_language
        self.prompt = prompt or self.default_prompt[self.language]

    @abc.abstractmethod
    def _read_input(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _parse_output(self, text: str) -> str:
        if text not in self.classes:
            raise ValueError(f'no such prediction class: {text}')
        return text

    class Results(LLM_Task.Results):
        """Classification task results."""

        #: The language tag used in the task.
        language: str

        #: The prompt used in the task.
        prompt: str

        #: LLM message model dump (obtained via LangChain).
        message_model_dump: dict[str, Any]

        #: LLM message text (obtained via LangChain).
        message_text: str

        #: The class predicted by the LLM.
        prediction: str | None

        #: Error message.
        error: str | None

    @override
    def run(self) -> Results:
        results = cast(ClassificationTask.Results, super().run())
        prompt = self._read_input()
        message = self._llm.invoke(self._pre_invoke(prompt))
        results['language'] = self.language
        results['prompt'] = prompt
        results['message_model_dump'] = message.model_dump()
        results['message_text'] = message.text
        results['error'] = None
        try:
            prediction = self._parse_output(self._post_invoke(message.text))
        except ValueError as err:
            _logger.error(err)
            results['prediction'] = None
            errmsg = str(err)
            results['error'] = errmsg
            raise self.RunError(errmsg, results) from err
        else:
            assert prediction in self.classes
            results['prediction'] = prediction
            results['error'] = None
        return results


class BooleanClassificationTask(ClassificationTask):
    """LLM-backed boolean (yes/no) classification task."""

    classes = ('yes', 'no')

    _re_prediction: ClassVar[re.Pattern] =\
        re.compile(r'(yes|no|sim|não)', re.IGNORECASE)

    _tr_prediction: ClassVar[dict[str, dict[str, str]]] =\
        {'en': {},
         'pt': {'sim': 'yes', 'não': 'no'}}

    _tr_prediction_inv: ClassVar[dict[str, dict[str, str]]] =\
        {'en': {},
         'pt': {'yes': 'sim', 'no': 'não'}}

    def _prediction_to_text(self, prediction: str) -> str:
        return self._tr_prediction_inv[self.language].get(
            prediction, prediction)

    def _text_to_prediction(self, text: str) -> str:
        m = self._re_prediction.match(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse (yes/no) prediction from: {text}')
        out = m.group(1).lower()
        return self._tr_prediction[self.language].get(out, out)

    @override
    def _parse_output(self, text: str) -> str:
        return super()._parse_output(self._text_to_prediction(text))

    class Results(ClassificationTask.Results):
        """Boolean classification task results."""

    @override
    def run(self) -> Results:
        return cast(BooleanClassificationTask.Results, super().run())
