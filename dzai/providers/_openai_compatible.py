# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""OpenAI-compatible provider implementation.

This module provides integration with any server exposing an OpenAI-compatible
REST API, including LM Studio and Ollama.  Uses the ``openai`` SDK with a
custom ``base_url``.

Supported backends:

- **LM Studio** (recommended on macOS, supports Apple MLX):
  ``http://localhost:1234/v1``
- **Ollama** (OpenAI-compatible endpoint):
  ``http://localhost:11434/v1``
- Any other local server (vLLM, llama.cpp, etc.)

Installation:
    Install openai Python package:
        pip install "openai>=1.0"

    Or with dzai extras:
        pip install "dzai[providers]"

Prerequisites:
    - A running local server (LM Studio or Ollama)
    - A model loaded/pulled in that server
"""

from __future__ import annotations

import dataclasses

from ..typing import Any, Final
from ._base import Message, Provider, ProviderError, Response

# Standard openai.chat.completions.create() kwargs forwarded as-is.
# Everything else goes into extra_body (handles vendor-specific params like
# `think`, `ttl`, `draft_model`, etc.).
_OPENAI_CHAT_DIRECT_KEYS: Final[frozenset[str]] = frozenset(
    {
        "frequency_penalty",
        "logit_bias",
        "max_tokens",
        "n",
        "presence_penalty",
        "response_format",
        "seed",
        "stop",
        "stream",
        "temperature",
        "tool_choice",
        "tools",
        "top_p",
        "user",
    }
)


@dataclasses.dataclass
class OpenAICompatibleProvider(Provider):
    """Provider for any OpenAI-compatible local inference server.

    Works with LM Studio, Ollama (via its OpenAI-compatible endpoint),
    vLLM, llama.cpp server, and similar backends.

    Attributes:
        model: Model identifier as recognised by the server.
        base_url: Full base URL including ``/v1`` path.
        api_key: Required by the openai SDK; ignored by local servers.
        think: Qwen3 reasoning toggle forwarded via ``extra_body``.

    Example:
        >>> # LM Studio
        >>> provider = OpenAICompatibleProvider(
        ...     model="lmstudio-community/qwen3-4b-mlx",
        ...     base_url="http://localhost:1234/v1",
        ... )
        >>> response = provider.generate("Why is the sky blue?")

        >>> # Ollama
        >>> provider = OpenAICompatibleProvider(
        ...     model="qwen3:4b",
        ...     base_url="http://localhost:11434/v1",
        ...     think=False,
        ... )
    """

    #: Model identifier (e.g. 'lmstudio-community/qwen3-4b-mlx').
    model: str

    #: Full base URL of the OpenAI-compatible server, including /v1.
    base_url: str

    #: API key placeholder — required by openai SDK; ignored by local servers.
    api_key: str = "not-needed"

    #: Qwen3 reasoning toggle. Set to False to skip the thinking block.
    think: bool | None = None

    _client: Any = dataclasses.field(default=None, init=False, repr=False)

    def _get_client(self) -> Any:
        """Lazily initializes and returns the OpenAI client.

        Returns:
            Configured ``openai.OpenAI`` instance.

        Raises:
            ProviderError: If the openai package is not installed.
        """
        if self._client is not None:
            return self._client

        try:
            import openai
        except ImportError as err:
            raise ProviderError(
                f"{__name__} requires openai https://pypi.org/project/openai/",
                provider="openai-compatible",
                model=self.model,
            ) from err

        self._client = openai.OpenAI(base_url=self.base_url, api_key=self.api_key)
        return self._client

    def chat(
        self,
        messages: list[Message],
        **kwargs: Any,
    ) -> Response:
        """Sends a chat request to the OpenAI-compatible server.

        Standard OpenAI kwargs (temperature, max_tokens, etc.) are forwarded
        directly.  All other kwargs are passed via ``extra_body``, which allows
        vendor-specific parameters (e.g. ``think`` for Qwen3).

        Parameters:
            messages: List of messages forming the conversation history.
            **kwargs: Provider parameters.  Standard OpenAI chat kwargs are
                forwarded as-is; everything else goes into ``extra_body``.

        Returns:
            Response containing the generated content and metadata.

        Raises:
            ProviderError: If the request fails or the response is invalid.
        """
        import openai

        try:
            client = self._get_client()

            extra_body: dict[str, Any] = {}
            if "think" in kwargs:
                extra_body["think"] = kwargs.pop("think")   # per-call override wins
            elif self.think is not None:
                extra_body["think"] = self.think             # fall back to instance setting

            stream = kwargs.pop("stream", False)
            direct_kwargs = {k: v for k, v in kwargs.items() if k in _OPENAI_CHAT_DIRECT_KEYS}

            openai_messages = [{"role": m.role, "content": m.content} for m in messages]

            if stream:
                result = client.chat.completions.create(
                    model=self.model,
                    messages=openai_messages,  # type: ignore[arg-type]
                    extra_body=extra_body or None,
                    stream=True,
                    **direct_kwargs,
                )
                chunks = []
                for chunk in result:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        print(delta, end="", flush=True)
                        chunks.append(delta)
                print()
                content = "".join(chunks)
            else:
                result = client.chat.completions.create(
                    model=self.model,
                    messages=openai_messages,  # type: ignore[arg-type]
                    extra_body=extra_body or None,
                    **direct_kwargs,
                )
                content = result.choices[0].message.content
            if not content:
                raise ProviderError(
                    "Empty response content from server",
                    provider="openai-compatible",
                    model=self.model,
                )

            return Response(
                content=content,
                model=self.model,
                provider="openai-compatible",
            )

        except ProviderError:
            raise
        except openai.APIConnectionError as err:
            raise ProviderError(
                f"Cannot connect to {self.base_url} — is the server running?",
                provider="openai-compatible",
                model=self.model,
            ) from err
        except Exception as err:
            raise ProviderError(
                f"OpenAI-compatible chat request failed: {err}",
                provider="openai-compatible",
                model=self.model,
            ) from err

    def generate(
        self,
        prompt: str,
        **kwargs: Any,
    ) -> Response:
        """Sends a single prompt for completion.

        Wraps the prompt as a user message and delegates to :meth:`chat`.

        Parameters:
            prompt: The prompt string to complete.
            **kwargs: Forwarded to :meth:`chat`.

        Returns:
            Response containing the generated content and metadata.

        Raises:
            ProviderError: If the request fails or the response is invalid.
        """
        return self.chat(
            [Message(role="user", content=prompt)],
            **kwargs,
        )


@dataclasses.dataclass
class LMStudioProvider(Provider):
    """Convenience provider for LM Studio.

    Thin wrapper around :class:`OpenAICompatibleProvider` pre-configured
    for LM Studio's default address.  Recommended on macOS for Apple MLX
    acceleration.

    Attributes:
        model: Model identifier as shown in LM Studio (e.g.
            ``'lmstudio-community/qwen3-4b-mlx'``).
        host: LM Studio server base URL (without ``/v1``).
        api_key: Passed to the openai SDK; any string is accepted by LM Studio.
        think: Qwen3 reasoning toggle forwarded via ``extra_body``.

    Example:
        >>> provider = LMStudioProvider(model="lmstudio-community/qwen3-4b-mlx")
        >>> response = provider.generate("Why is the sky blue?")
        >>> print(response.content)
    """

    #: Model identifier as shown in LM Studio.
    model: str

    #: LM Studio server URL (without /v1). Default: http://localhost:1234.
    host: str = "http://localhost:1234"

    #: API key placeholder — any string is accepted by LM Studio.
    api_key: str = "lm-studio"

    #: Qwen3 reasoning toggle. Set to False to skip the thinking block.
    think: bool | None = None

    _inner: Any = dataclasses.field(default=None, init=False, repr=False)

    def _get_inner(self) -> OpenAICompatibleProvider:
        """Lazily creates the inner :class:`OpenAICompatibleProvider`."""
        if self._inner is None:
            self._inner = OpenAICompatibleProvider(
                model=self.model,
                base_url=f"{self.host}/v1",
                api_key=self.api_key,
                think=self.think,
            )
        return self._inner

    def chat(
        self,
        messages: list[Message],
        **kwargs: Any,
    ) -> Response:
        """Delegates to the inner :class:`OpenAICompatibleProvider`."""
        return self._get_inner().chat(messages, **kwargs)

    def generate(
        self,
        prompt: str,
        **kwargs: Any,
    ) -> Response:
        """Delegates to the inner :class:`OpenAICompatibleProvider`."""
        return self._get_inner().generate(prompt, **kwargs)
