# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Abstract provider interface for LLM inference providers.

This module defines the base abstractions that all provider implementations
must follow, ensuring a consistent interface across different LLM backends
(Ollama, OpenAI, Anthropic, etc.).

SRP Compliance:
    - Message: Encapsulates a single chat message
    - Response: Encapsulates a provider response
    - ProviderError: Represents provider-specific errors
    - Provider: Defines the abstract interface for all providers
"""

from __future__ import annotations

import abc
import dataclasses

from ..typing import Any, Literal


@dataclasses.dataclass(frozen=True)
class Message:
    """A single message in a conversation.

    Immutable dataclass representing a message with a role and content.
    Used for multi-turn chat interactions with LLM providers.
    """

    #: Role of the message sender.
    role: Literal["system", "user", "assistant"]

    #: Content of the message.
    content: str


@dataclasses.dataclass(frozen=True)
class Response:
    """Response from an LLM provider.

    Immutable dataclass encapsulating the response from a provider,
    including the generated content and metadata about the model used.
    """

    #: Generated content from the LLM.
    content: str

    #: Model name used for generation.
    model: str

    #: Provider name (e.g., 'ollama', 'openai').
    provider: str


class ProviderError(RuntimeError):
    """Base exception for provider-related errors.

    Raised when a provider encounters an error during inference,
    such as connection failures, model not found, or invalid responses.
    """

    def __init__(
        self,
        message: str,
        provider: str | None = None,
        model: str | None = None,
    ) -> None:
        """Initializes the provider error.

        Parameters:
            message: Error description.
            provider: Name of the provider that raised the error.
            model: Model name being used when the error occurred.
        """
        self.provider = provider
        self.model = model
        super().__init__(message)


class Provider(abc.ABC):
    """Abstract base class for LLM providers.

    Defines the interface that all provider implementations must follow.
    Supports both chat-based interactions (multi-turn conversations) and
    simple generate calls (single prompt completion).

    Subclasses must implement:
        - chat(): Multi-turn conversation with message history
        - generate(): Single prompt completion

    Example:
        >>> from dzai.providers import LMStudioProvider, Message
        >>> provider = LMStudioProvider(model='lmstudio-community/qwen3-4b-mlx')
        >>> response = provider.chat([
        ...     Message(role='system', content='You are helpful.'),
        ...     Message(role='user', content='Hello!'),
        ... ])
        >>> print(response.content)
    """

    @abc.abstractmethod
    def chat(
        self,
        messages: list[Message],
        **kwargs: Any,
    ) -> Response:
        """Sends a chat request to the LLM provider.

        Parameters:
            messages: List of messages forming the conversation history.
            **kwargs: Provider-specific options (e.g., temperature).

        Returns:
            Response containing the generated content and metadata.

        Raises:
            ProviderError: If the request fails or the response is invalid.
        """
        ...

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        **kwargs: Any,
    ) -> Response:
        """Sends a single prompt for completion.

        Parameters:
            prompt: The prompt string to complete.
            **kwargs: Provider-specific options (e.g., temperature).

        Returns:
            Response containing the generated content and metadata.

        Raises:
            ProviderError: If the request fails or the response is invalid.
        """
        ...
