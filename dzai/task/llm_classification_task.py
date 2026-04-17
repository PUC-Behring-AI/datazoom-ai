# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import logging

from langchain_core.prompts import PromptTemplate

from ..typing import (
    Any,
    cast,
    ClassVar,
    Final,
    NewType,
    override,
    TypeAlias,
    TypeVar,
)
from .llm_task import LLM_Task, LLM_TaskInput, LLM_TaskOutput

_logger: Final[logging.Logger] = logging.getLogger(__name__)


#: Type of classification classes.
LLM_ClassificationTaskClass = NewType('LLM_ClassificationTaskClass', str)


@dataclasses.dataclass
class LLM_ClassificationTaskInput(LLM_TaskInput):
    """LLM-backed classification task input."""


@dataclasses.dataclass(kw_only=True)
class LLM_ClassificationTaskOutput(LLM_TaskOutput):
    """LLM-backed classification task output."""

    #: The language tag used in the task.
    language: str

    #: The prompt string used in the task.
    prompt: str

    #: The ground truth (actual class).
    ground_truth: LLM_ClassificationTaskClass | None = None

    #: LLM message model dump (obtained via LangChain).
    message_model_dump: dict[str, Any] | None = None

    #: Message text (obtained via LangChain).
    message_text: str | None = None

    #: The class predicted by the LLM.
    prediction: str | None = None

    #: Error message.
    error: str | None = None

    @property
    def total_duration(self) -> float | None:
        """Total duration in seconds."""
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


TInput = TypeVar('TInput', bound=LLM_ClassificationTaskInput)
TOutput = TypeVar('TOutput', bound=LLM_ClassificationTaskOutput)


class LLM_ClassificationTask(LLM_Task[TInput, TOutput]):
    """LLM-backed classification task."""

    _Input = LLM_ClassificationTaskInput
    _Output = LLM_ClassificationTaskOutput  # type: ignore

    Class = LLM_ClassificationTaskClass
    TClass: TypeAlias = LLM_ClassificationTaskClass

    #: Default language.
    default_language: ClassVar[str] = 'en'

    #: Default prompt template indexed by language tag.
    default_prompt_template: ClassVar[dict[str, PromptTemplate]]

    #: Classification buckets.
    classes: ClassVar[tuple[TClass, ...]]

    #: Language.
    language: str

    #: Prompt.
    prompt_template: PromptTemplate

    #: The ground truth (actual class).
    ground_truth: TClass | None

    @abc.abstractmethod
    def __init__(
            self,
            language: str | None = None,
            prompt_template: PromptTemplate | None = None,
            ground_truth: TClass | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.language = language or self.default_language
        self.prompt_template =\
            prompt_template or self.default_prompt_template[self.language]
        self.ground_truth = ground_truth

    @abc.abstractmethod
    def _read_input(self, input: TInput) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _parse_output(self, text: str) -> str:
        if text not in self.classes:
            raise ValueError(f'no such class: {text}')
        return text

    @override
    def _pre_run(self, input: TInput, /, **kwargs: Any) -> TOutput:
        return cast(TOutput, super()._pre_run(
            input,
            language=self.language,
            ground_truth=self.ground_truth,
            prompt=self._read_input(input),
            **kwargs))

    @override
    def _run(self, input: TInput, output: TOutput) -> None:
        message = self._llm.invoke(self._pre_invoke(output.prompt))
        output.message_model_dump = message.model_dump()
        output.message_text = message.text
        output.error = None
        try:
            prediction = self._parse_output(self._post_invoke(message.text))
        except ValueError as err:
            _logger.error(err)
            output.error = str(err)
            raise self.RunError(
                output.error, input, output) from err  # pyright: ignore
        else:
            assert prediction in self.classes
            output.prediction = prediction
        assert output.prediction is not None or output.error is not None
