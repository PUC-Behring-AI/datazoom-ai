# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import getpass
import os

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from .typing import Any

__all__ = (
    'base_chat_model_of_spec',
    'BaseChatModel',
    'PromptTemplate',
)


def base_chat_model_of_spec(
        llm: BaseChatModel | None = None,
        **kwargs: Any
) -> BaseChatModel:
    """Creates a new base chat model from the given specification."""
    if llm is not None:
        return llm
    if 'provider_model' in kwargs:
        if 'provider' not in kwargs:
            kwargs['provider'] = kwargs['provider_model'][0]
        if 'model' not in kwargs:
            kwargs['model'] = kwargs['provider_model'][1]
        kwargs.pop('provider_model')
    provider = kwargs.pop('provider', 'ollama')
    if provider == 'deepseek':
        from langchain_deepseek import ChatDeepSeek
        _getpass_api_key('DEEPSEEK_API_KEY', 'DeepSeek API key')
        return ChatDeepSeek(**kwargs)
    elif provider == 'google-genai':
        from langchain_google_genai import ChatGoogleGenerativeAI
        return ChatGoogleGenerativeAI(**kwargs)
    elif provider == 'ollama':
        from langchain_ollama import ChatOllama
        return ChatOllama(
            model=kwargs.pop('model', 'llama3.2'), **kwargs)
    elif provider == 'openai':
        from langchain_openai import ChatOpenAI
        _getpass_api_key('OPENAI_API_KEY', 'OpenAI API key')
        return ChatOpenAI(**kwargs)
    else:
        raise ValueError(f'bad provider: {provider}')


def _getpass_api_key(
        name: str,
        description: str
) -> None:
    if name not in os.environ:
        os.environ[name] = getpass.getpass(
            f'Enter your {description}: ')
