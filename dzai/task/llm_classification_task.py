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
    Iterable,
    Iterator,
    NewType,
    override,
    Sequence,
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

    #: The ground-truth (actual class, if known).
    ground_truth: LLM_ClassificationTaskClass | None = None


@dataclasses.dataclass
class LLM_ClassificationTaskOutput(LLM_TaskOutput):
    """LLM-backed classification task output."""

    #: The language tag used in the task.
    language: str

    #: The prompt string used in the task.
    prompt: str

    #: The ground-truth (actual class).
    ground_truth: LLM_ClassificationTaskClass | None = None

    #: LLM message model dump (obtained via LangChain).
    message_model_dump: dict[str, Any] | None = None

    #: Message text (obtained via LangChain).
    message_text: str | None = None

    #: The class predicted by the LLM.
    prediction: str | None = None

    #: Error message.
    error: str | None = None

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['language'] = self.language
        t['prompt'] = self.prompt
        t['ground_truth'] = self.ground_truth
        t['message_model_dump'] = self.message_model_dump
        t['message_text'] = self.message_text
        t['prediction'] = self.prediction
        t['error'] = self.error
        return t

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


TInput = TypeVar(
    'TInput',
    bound=LLM_ClassificationTaskInput,
    default=LLM_ClassificationTaskInput)
TOutput = TypeVar(
    'TOutput',
    bound=LLM_ClassificationTaskOutput,
    default=LLM_ClassificationTaskOutput)


class LLM_ClassificationTask(LLM_Task[TInput, TOutput]):
    """LLM-backed classification task."""

    _Input = LLM_ClassificationTaskInput
    _Output = LLM_ClassificationTaskOutput  # type: ignore

    Input: TypeAlias = LLM_ClassificationTaskInput  # pyright: ignore
    Output: TypeAlias = LLM_ClassificationTaskOutput  # pyright: ignore

    Class = LLM_ClassificationTaskClass
    TClass: TypeAlias = LLM_ClassificationTaskClass

    #: Default language.
    default_language: ClassVar[str] = 'en'

    #: Default prompt templates (indexed by language tag).
    default_prompt_templates: ClassVar[dict[str, PromptTemplate]]

    #: The classes to be used in classification.
    classes: ClassVar[tuple[TClass, ...]]

    #: Examples.
    examples: Sequence[TInput]

    #: Ground-truth (expected class).
    ground_truth: LLM_ClassificationTaskClass | None = None

    #: Language.
    language: str

    #: Prompt template.
    prompt_template: PromptTemplate

    @abc.abstractmethod
    def __init__(
            self,
            examples: Iterable[TInput] | None = None,
            ground_truth: TClass | None = None,
            language: str | None = None,
            prompt_template: PromptTemplate | str | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.examples = self._check_examples(examples)
        self.input.ground_truth = self._check_ground_truth(ground_truth)
        self.language = self._check_language(language)
        self.prompt_template = self._check_prompt_template(
            prompt_template, self.language)

    def _check_examples(
            self,
            examples: Iterable[TInput] | None
    ) -> Sequence[TInput]:
        def it() -> Iterator[TInput]:
            for example in (examples or []):
                assert isinstance(example, self._Input), example
                if example.ground_truth is None:
                    raise ValueError(
                        f'bad example (no ground truth): {example}')
                yield cast(TInput, example)
        return list(it())

    def _check_ground_truth(
            self,
            ground_truth: TClass | None
    ) -> TClass | None:
        return ground_truth

    def _check_language(self, language: str | None) -> str:
        if language is None:
            return self.default_language
        else:
            return language

    def _check_prompt_template(
            self,
            prompt_template: PromptTemplate | str | None,
            language: str
    ) -> PromptTemplate:
        if prompt_template is None:
            return self.default_prompt_templates[language]
        elif isinstance(prompt_template, PromptTemplate):
            return prompt_template
        else:
            return PromptTemplate.from_template(
                prompt_template, format='mustache')

    @abc.abstractmethod
    def _generate_llm_input(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _parse_llm_output(self, text: str) -> TClass:
        if text not in self.classes:
            raise ValueError(f'no such classification class: {text}')
        return cast(LLM_ClassificationTaskClass, text)

    @override
    def _pre_run(self, **kwargs: Any) -> TOutput:
        return super()._pre_run(
            language=self.language,
            ground_truth=self.input.ground_truth,
            prompt=self._generate_llm_input(),
            **kwargs)

    @override
    def _run(self, output: TOutput) -> TOutput:
        message = self._llm.invoke(self._pre_invoke(output.prompt))
        output.message_model_dump = message.model_dump()
        output.message_text = message.text
        output.error = None
        try:
            prediction = self._parse_llm_output(
                self._post_invoke(message.text))
        except ValueError as err:
            _logger.error(err)
            output.error = str(err)
            raise self.RunError(
                output.error, output) from err  # pyright: ignore
        else:
            assert prediction in self.classes
            output.prediction = prediction
        assert output.prediction is not None or output.error is not None
        return output
