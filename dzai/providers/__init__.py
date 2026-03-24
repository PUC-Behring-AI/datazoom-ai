# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""LLM provider integrations for dzai.

This package provides a unified interface for interacting with various
LLM providers through a common abstraction.  Local inference is supported
via :class:`LMStudioProvider` (recommended on macOS with Apple MLX) and
:class:`OpenAICompatibleProvider` (generic OpenAI-compatible servers such
as Ollama, vLLM, llama.cpp, etc.).

Example:
    >>> from dzai.providers import LMStudioProvider, Message
    >>> provider = LMStudioProvider(model='lmstudio-community/qwen3-4b-mlx')
    >>> response = provider.generate('Hello, world!')
    >>> print(response.content)
"""

from __future__ import annotations

from ._base import Message, Provider, ProviderError, Response
from ._openai_compatible import LMStudioProvider, OpenAICompatibleProvider

__all__ = (
    "LMStudioProvider",
    "Message",
    "OpenAICompatibleProvider",
    "Provider",
    "ProviderError",
    "Response",
)
