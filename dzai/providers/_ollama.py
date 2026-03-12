# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Ollama provider implementation.

This module provides integration with Ollama for local LLM inference.
Ollama must be installed and running for this provider to work.

SRP Compliance:
    - OllamaProvider: Single responsibility of interfacing with Ollama API

Installation:
    Install ollama Python package:
        pip install ollama

    Or with dzai extras:
        pip install dzai[providers]

Prerequisites:
    - Ollama installed: https://ollama.com/download
    - Ollama server running: ollama serve
    - Model pulled: ollama pull <model>
"""

from __future__ import annotations

import dataclasses

from ..typing import Any
from ._base import Message, Provider, ProviderError, Response


@dataclasses.dataclass
class OllamaProvider(Provider):
    """Ollama provider for local LLM inference.

    Connects to an Ollama server and provides chat and generate capabilities.
    Uses lazy imports to avoid requiring the ollama package unless used.

    Attributes:
        model: Name of the Ollama model to use (e.g., 'llama3.2', 'gemma3').
        host: Ollama server URL. Defaults to 'http://localhost:11434'.

    Example:
        >>> provider = OllamaProvider(model='llama3.2')
        >>> response = provider.generate('Why is the sky blue?')
        >>> print(response.content)

        >>> messages = [Message(role='user', content='Hello!')]
        >>> response = provider.chat(messages)
        >>> print(response.content)
    """

    #: Name of the Ollama model to use.
    model: str

    #: Ollama server URL (default: http://localhost:11434).
    host: str | None = None

    _client: Any = dataclasses.field(default=None, init=False, repr=False)

    def _get_client(self) -> Any:
        """Lazily initializes and returns the Ollama client.

        Returns:
            Configured ollama.Client instance.

        Raises:
            ProviderError: If ollama package is not installed.
        """
        if self._client is not None:
            return self._client

        try:
            import ollama
        except ImportError as err:
            raise ProviderError(
                f"{__name__} requires ollama https://pypi.org/project/ollama/",
                provider="ollama",
                model=self.model,
            ) from err

        if self.host is not None:
            self._client = ollama.Client(host=self.host)
        else:
            self._client = ollama.Client()

        return self._client

    def _message_to_dict(self, message: Message) -> dict[str, str]:
        """Converts a Message to an ollama-compatible dictionary.

        Parameters:
            message: Message to convert.

        Returns:
            Dictionary with 'role' and 'content' keys.
        """
        return {"role": message.role, "content": message.content}

    def chat(
        self,
        messages: list[Message],
        **kwargs: Any,
    ) -> Response:
        """Sends a chat request to Ollama.

        Parameters:
            messages: List of messages forming the conversation history.
            **kwargs: Additional options passed to ollama.Client.chat()
                (e.g., temperature, top_p, num_ctx).

        Returns:
            Response containing the generated content and metadata.

        Raises:
            ProviderError: If the request fails or response is invalid.

        Example:
            >>> provider = OllamaProvider(model='llama3.2')
            >>> messages = [
            ...     Message(role='system', content='You are helpful.'),
            ...     Message(role='user', content='What is 2+2?'),
            ... ]
            >>> response = provider.chat(messages)
        """
        try:
            client = self._get_client()
            ollama_messages = [self._message_to_dict(m) for m in messages]

            result = client.chat(
                model=self.model,
                messages=ollama_messages,
                **kwargs,
            )

            content = result.get("message", {}).get("content", "")
            if not content:
                raise ProviderError(
                    "Empty response content from Ollama",
                    provider="ollama",
                    model=self.model,
                )

            return Response(
                content=content,
                model=self.model,
                provider="ollama",
            )

        except ProviderError:
            raise
        except Exception as err:
            raise ProviderError(
                f"Ollama chat request failed: {err}",
                provider="ollama",
                model=self.model,
            ) from err

    def generate(
        self,
        prompt: str,
        **kwargs: Any,
    ) -> Response:
        """Sends a single prompt for completion to Ollama.

        Parameters:
            prompt: The prompt string to complete.
            **kwargs: Additional options passed to ollama.Client.generate()
                (e.g., temperature, top_p, num_ctx).

        Returns:
            Response containing the generated content and metadata.

        Raises:
            ProviderError: If the request fails or response is invalid.

        Example:
            >>> provider = OllamaProvider(model='llama3.2')
            >>> response = provider.generate('Why is the sky blue?')
        """
        try:
            client = self._get_client()

            result = client.generate(
                model=self.model,
                prompt=prompt,
                **kwargs,
            )

            content = result.get("response", "")
            if not content:
                raise ProviderError(
                    "Empty response content from Ollama",
                    provider="ollama",
                    model=self.model,
                )

            return Response(
                content=content,
                model=self.model,
                provider="ollama",
            )

        except ProviderError:
            raise
        except Exception as err:
            raise ProviderError(
                f"Ollama generate request failed: {err}",
                provider="ollama",
                model=self.model,
            ) from err
