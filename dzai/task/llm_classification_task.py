# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import logging
import re

from langchain_core.prompts import PromptTemplate

from ..typing import Any, ClassVar, Final, NewType, override
from .llm_task import LLM_Task

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class LLM_ClassificationTask(LLM_Task):
    """LLM-backed classification task."""

    #: Default language.
    default_language: ClassVar[str] = 'en'

    #: Default prompt template indexed by language tag.
    default_prompt_template: ClassVar[dict[str, PromptTemplate]]

    #: Type of classification buckets.
    Class = NewType('Class', str)

    #: Classification buckets.
    classes: ClassVar[tuple[Class, ...]]

    #: Language.
    language: str

    #: Prompt.
    prompt_template: PromptTemplate

    #: The ground truth (actual class).
    ground_truth: Class | None

    @abc.abstractmethod
    def __init__(
            self,
            language: str | None = None,
            prompt_template: PromptTemplate | None = None,
            ground_truth: Class | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.language = language or self.default_language
        self.prompt_template =\
            prompt_template or self.default_prompt_template[self.language]
        self.ground_truth = ground_truth

    @abc.abstractmethod
    def _read_input(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _parse_output(self, text: str) -> str:
        if text not in self.classes:
            raise ValueError(f'no such class: {text}')
        return text

    @dataclasses.dataclass
    class Results(LLM_Task.Results):
        """LLM-backed classification task results."""

        #: The language tag used in the task.
        language: str

        #: The ground truth (actual class).
        ground_truth: LLM_ClassificationTask.Class | None

        #: The prompt string used in the task.
        prompt: str | None

        #: LLM message model dump (obtained via LangChain).
        message_model_dump: dict[str, Any] | None

        #: Message text (obtained via LangChain).
        message_text: str | None

        #: The class predicted by the LLM.
        prediction: str | None

        #: Error message.
        error: str | None

        def __init__(self, task: LLM_ClassificationTask.TTask) -> None:
            assert isinstance(task, LLM_ClassificationTask)
            super().__init__(task)
            self.language = task.language
            self.ground_truth = task.ground_truth
            self.prompt = None
            self.message_model_dump = None
            self.message_text = None
            self.prediction = None
            self.error = None

        @property
        def total_time(self) -> float | None:
            """Total time in seconds."""
            if self.message_model_dump:
                return (self.message_model_dump
                        ['response_metadata']['total_duration'] / 1e9)
            else:
                return None

        @property
        def input_tokens(self) -> int | None:
            """Number of tokens sent to the LLM."""
            if self.message_model_dump:
                return (self.message_model_dump
                        ['usage_metadata']['input_tokens'])
            else:
                return None

        @property
        def output_tokens(self) -> int | None:
            """Number of tokens received from the LLM."""
            if self.message_model_dump:
                return (self.message_model_dump
                        ['usage_metadata']['output_tokens'])
            else:
                return None

    @override
    def _run(
            self,
            results: LLM_ClassificationTask.TResults
    ) -> LLM_ClassificationTask.TResults:
        assert isinstance(results, LLM_ClassificationTask.Results)
        prompt = self._read_input()
        results.prompt = prompt
        message = self._llm.invoke(self._pre_invoke(prompt))
        results.message_model_dump = message.model_dump()
        results.message_text = message.text
        results.error = None
        try:
            prediction = self._parse_output(self._post_invoke(message.text))
        except ValueError as err:
            _logger.error(err)
            results.error = str(err)
            raise self.RunError(results.error, results) from err
        else:
            assert prediction in self.classes
            results.prediction = prediction
        assert results.prediction is not None or results.error is not None
        return results


class LLM_BooleanClassificationTask(LLM_ClassificationTask):
    """LLM-backed boolean (yes/no) classification task."""

    YES: ClassVar[LLM_ClassificationTask.Class] =\
        LLM_ClassificationTask.Class('yes')

    NO: ClassVar[LLM_ClassificationTask.Class] =\
        LLM_ClassificationTask.Class('no')

    classes = (YES, NO)

    _re_prediction: ClassVar[re.Pattern] =\
        re.compile(r'(yes|no|sim|não)', re.IGNORECASE)

    _tr_prediction: ClassVar[dict[
        str, dict[str, LLM_ClassificationTask.Class]]] =\
        {'en': {},
         'pt': {'sim': YES, 'não': NO}}

    _tr_prediction_inv: ClassVar[
        dict[str, dict[LLM_ClassificationTask.Class, str]]] =\
        {'en': {},
         'pt': {YES: 'sim', NO: 'não'}}

    def _prediction_to_text(
            self,
            prediction: LLM_ClassificationTask.Class
    ) -> str:
        return self._tr_prediction_inv[self.language].get(
            prediction, prediction)

    def _text_to_prediction(
            self,
            text: str
    ) -> LLM_ClassificationTask.Class:
        m = self._re_prediction.match(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse (yes/no) prediction from: {text}')
        out = m.group(1).lower()
        prediction = LLM_ClassificationTask.Class(
            self._tr_prediction[self.language].get(out, out))
        assert prediction in self.classes
        return prediction

    @override
    def _parse_output(self, text: str) -> str:
        return super()._parse_output(self._text_to_prediction(text))
