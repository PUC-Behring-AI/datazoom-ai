# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from ..typing import Any, Final
from .abc import Task

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class LLM_Task(Task):
    """LLM-backed task."""

    @classmethod
    def _load_prompt(
            cls,
            filename: str,
            format: str = 'mustache'
    ) -> PromptTemplate:
        import importlib
        with importlib.resources.path(  # pyright: ignore
                'dzai.task.prompts') as dir:
            return PromptTemplate.from_file(
                dir / filename, template_format=format)

    @classmethod
    def _mk_llm(
            cls,
            llm: BaseChatModel | None,
            **kwargs: Any
    ) -> BaseChatModel:
        if llm is not None:
            return llm
        else:
            provider = kwargs.pop('provider', 'ollama')
            if provider == 'ollama':
                from langchain_ollama import ChatOllama
                model = kwargs.pop('model', 'llama3.2')
                return ChatOllama(model=model, **kwargs)
            elif provider == 'openai':
                import getpass
                import os

                from langchain_openai import ChatOpenAI
                if 'OPENAI_API_KEY' not in os.environ:
                    os.environ['OPENAI_API_KEY'] = getpass.getpass(
                        'Enter your OpenAI API key: ')
                return ChatOpenAI(**kwargs)
            else:
                raise ValueError(f'bad provider: {provider}')

    #: The underlying language model.
    _llm: BaseChatModel

    def __init__(
            self,
            llm: BaseChatModel | None = None,
            **kwargs: Any
    ) -> None:
        self._llm = self._mk_llm(llm, **kwargs)

    def _llm_describe(self) -> str:
        t = self._llm._get_ls_params()
        params = [t.get('ls_provider'), t.get('ls_model_name')]
        return '<' + ('-'.join(
            filter(bool, params)) or 'unknown') + '>'  # type: ignore

    def _pre_invoke(self, input: str) -> None:
        _logger.debug('invoking model %s with input:\n%s',
                      self._llm_describe(), input)

    def _post_invoke(self, output: str) -> None:
        _logger.debug('model output:\n%s', output)
