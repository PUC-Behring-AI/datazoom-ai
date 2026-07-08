# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import getpass
import os
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from ._typing import Any, Final, cast

__all__ = (
    'BaseChatModel',
    'PromptTemplate',
    'base_chat_model_of_spec',
)

_re_provider_model: Final[re.Pattern[str]] = re.compile(
    r'^(deepseek|google-genai|ollama|openai)(?:-(.*))?$')


def base_chat_model_of_spec(
        llm: BaseChatModel | None = None,
        **kwargs: Any
) -> BaseChatModel:
    """Creates a new base chat model from the given specification."""
    if llm is not None:
        return llm
    provider, model = _parse_provider_model(
        provider_model=kwargs.pop('provider_model', None),
        provider=kwargs.pop('provider', None),
        model=kwargs.pop('model', None))
    if model:
        kwargs['model'] = model
    if provider == 'deepseek':
        from langchain_deepseek import (
            ChatDeepSeek,
        )
        _getpass_api_key('DEEPSEEK_API_KEY', 'DeepSeek API key')
        return cast(BaseChatModel, ChatDeepSeek(**kwargs))
    elif provider == 'google-genai':
        from langchain_google_genai import (
            ChatGoogleGenerativeAI,
        )
        _getpass_api_key('GOOGLE_API_KEY', 'Google API key')
        return cast(BaseChatModel, ChatGoogleGenerativeAI(**kwargs))
    elif provider == 'ollama':
        from langchain_ollama import (
            ChatOllama,
        )
        return cast(BaseChatModel, ChatOllama(**kwargs))
    elif provider == 'openai':
        from langchain_openai import (
            ChatOpenAI,
        )
        _getpass_api_key('OPENAI_API_KEY', 'OpenAI API key')
        return cast(BaseChatModel, ChatOpenAI(**kwargs))
    else:
        raise ValueError(f'bad provider: {provider}')


def _parse_provider_model(
        provider_model: tuple[str, ...] | str | None = None,
        provider: str | None = None,
        model: str | None = None,
) -> tuple[str, str | None]:
    if provider and model:
        return provider, model
    assert not provider or not model
    if not provider_model:
        provider_model = os.getenv('DZAI_LLM', 'ollama-llama3.2')
    assert provider_model
    if isinstance(provider_model, str):
        m = _re_provider_model.match(provider_model)
        if not m:
            raise ValueError(f'bad provider-model: {provider_model}')
        provider_model = tuple(m.groups())
    assert isinstance(provider_model, tuple)
    if not provider:
        if len(provider_model) > 0:
            provider = provider_model[0]
        else:
            raise ValueError('provider must not be empty')
    assert provider
    if not model and len(provider_model) > 1:
        model = provider_model[1]
    return provider, model


def _getpass_api_key(
        name: str,
        description: str
) -> None:
    if name not in os.environ:
        os.environ[name] = getpass.getpass(
            f'Enter your {description}: ')
