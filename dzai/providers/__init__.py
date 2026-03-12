# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""LLM provider integrations for dzai.

This package provides a unified interface for interacting with various
LLM providers (Ollama, OpenAI, Anthropic, etc.) through a common abstraction.

Example:
    >>> from dzai.providers import OllamaProvider, Message
    >>> provider = OllamaProvider(model='llama3.2')
    >>> response = provider.generate('Hello, world!')
    >>> print(response.content)
"""

from __future__ import annotations

from ._base import Message, Provider, ProviderError, Response
from ._ollama import OllamaProvider

__all__ = (
    "Message",
    "OllamaProvider",
    "Provider",
    "ProviderError",
    "Response",
)
