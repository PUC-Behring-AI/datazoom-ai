# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import logging
import re

from langchain_core.prompts import PromptTemplate

from ..typing import Any, ClassVar, Final, override
from .llm_task import LLM_Task

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class ClassificationTask(LLM_Task):
    """LLM-backed classification task."""

    #: Default language.
    default_language: ClassVar[str] = 'en'

    #: Default prompt template indexed by language tag.
    default_prompt: ClassVar[dict[str, PromptTemplate]]

    #: Prompt template.
    prompt: PromptTemplate

    #: Classes.
    classes: ClassVar[tuple[str, ...]]

    #: Element in classes.
    result: str | None = None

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
    def _input(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _output(self, response: str) -> str:
        if response not in self.classes:
            raise ValueError(response)
        return response

    @override
    def run(self) -> None:
        if self.result is None:
            input = self._input()
            self._pre_invoke(input)
            message = self._llm.invoke(input)
            output = message.text
            self._post_invoke(output)
            self.result = self._output(output)


class BooleanClassificationTask(ClassificationTask):
    """LLM-backed boolean classification task."""

    classes = ('yes', 'no')

    _re_output: ClassVar[re.Pattern] =\
        re.compile('(yes|no|sim|não)', re.IGNORECASE)

    _tr_output: ClassVar[dict[str, dict[str, str]]] =\
        {'en': {},
         'pt': {'sim': 'yes', 'não': 'no'}}

    _tr_output_inv: ClassVar[dict[str, dict[str, str]]] =\
        {'en': {},
         'pt': {'yes': 'sim', 'no': 'não'}}

    @override
    def _output(self, response: str) -> str:
        m = self._re_output.match(response.strip())
        if not m:
            raise ValueError(response)
        out = m.group(1).lower()
        return super()._output(
            self._tr_output[self.language].get(out, out))
