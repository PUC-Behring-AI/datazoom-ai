# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import functools
import logging

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from ..typing import (
    Any,
    Callable,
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
from .abc import Task, TaskInput, TaskOutput

_logger: Final[logging.Logger] = logging.getLogger(__name__)


#: Type of classification labels.
ClassificationLabel = NewType('ClassificationLabel', str)


@dataclasses.dataclass
class ClassificationInput(TaskInput):
    """LLM-backed classification task input."""

    #: The actual label (ground-truth, if known).
    actual_label: ClassificationLabel | None = None


@dataclasses.dataclass
class ClassificationOutput(TaskOutput):
    """LLM-backed classification task output."""

    #: LLM model dump (obtained via LangChain).
    model_dump: dict[str, Any]

    #: The language tag used in the task.
    language: str

    #: The prompt string used in the task.
    prompt: str

    #: LLM message model dump (obtained via LangChain).
    message_model_dump: dict[str, Any] | None = None

    #: Message text (obtained via LangChain).
    message_text: str | None = None

    #: The class predicted by the LLM.
    predicted_label: str | None = None

    #: The actual label (ground-truth).
    actual_label: ClassificationLabel | None = None

    #: Error message.
    error: str | None = None

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['model_dump'] = self.model_dump
        t['language'] = self.language
        t['prompt'] = self.prompt
        t['message_model_dump'] = self.message_model_dump
        t['message_text'] = self.message_text
        t['predicted_label'] = self.predicted_label
        t['actual_label'] = self.actual_label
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
    bound=ClassificationInput,
    default=ClassificationInput)
TOutput = TypeVar(
    'TOutput',
    bound=ClassificationOutput,
    default=ClassificationOutput)


class Classification(Task[TInput, TOutput]):
    """LLM-backed classification task."""

    _Input = ClassificationInput
    _Output = ClassificationOutput  # type: ignore

    Input: TypeAlias = ClassificationInput  # pyright: ignore
    Output: TypeAlias = ClassificationOutput  # pyright: ignore

    Label: TypeAlias = ClassificationLabel
    make_label = ClassificationLabel

    #: Default language.
    default_language: ClassVar[str] = 'en'

    #: Default prompt templates (indexed by language tag).
    default_prompt_templates: ClassVar[dict[str, PromptTemplate]]

    #: The labels to be considered in classification.
    labels: ClassVar[tuple[Label, ...]]

    #: Examples.
    examples: Sequence[TInput]

    #: Language.
    language: str

    #: Prompt template.
    prompt_template: PromptTemplate

    #: The underlying language model.
    _llm: BaseChatModel

    @classmethod
    def _load_default_prompt_template(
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
    def _make_llm(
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

    @abc.abstractmethod
    def __init__(
            self,
            examples: Iterable[TInput] | None = None,
            actual_label: Label | None = None,
            language: str | None = None,
            prompt_template: PromptTemplate | str | None = None,
            llm: BaseChatModel | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.examples = self._check_examples(examples)
        self.input.actual_label = self._check_actual_label(actual_label)
        self.language = self._check_language(language)
        self.prompt_template = self._check_prompt_template(
            prompt_template, self.language)
        self._llm = self._make_llm(llm, **kwargs)

    def _check_examples(
            self,
            examples: Iterable[TInput] | None
    ) -> Sequence[TInput]:
        def it() -> Iterator[TInput]:
            for example in (examples or []):
                assert isinstance(example, self._Input), example
                if example.actual_label is None:
                    raise ValueError(
                        f'bad example (no ground truth): {example}')
                yield cast(TInput, example)
        return list(it())

    def _check_actual_label(
            self,
            actual_label: Label | None
    ) -> Label | None:
        return actual_label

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

    @property
    def _llm_provider_and_model_name(self) -> str:
        t = self._llm._get_ls_params()
        return (t.get('ls_provider', 'unknown') + '-'
                + t.get('ls_model_name', 'unknown'))

    def _pre_invoke(self, input: str) -> str:
        _logger.debug(
            'invoking model <%s> with input:\n%s',
            self._llm_provider_and_model_name, input)
        return input

    def _post_invoke(self, output: str) -> str:
        _logger.debug(
            'model <%s> output:\n%s',
            self._llm_provider_and_model_name, output)
        return output

    @abc.abstractmethod
    def _generate_llm_input(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _parse_llm_output(self, text: str) -> Label:
        if text not in self.labels:
            raise ValueError(f'no such classification class: {text}')
        return cast(ClassificationLabel, text)

    @override
    def _pre_run(self, **kwargs: Any) -> TOutput:
        return super()._pre_run(
            model_dump=self._llm.model_dump(),
            language=self.language,
            prompt=self._generate_llm_input(),
            actual_label=self.input.actual_label,
            **kwargs)

    @override
    def _run(self, output: TOutput) -> TOutput:
        message = self._llm.invoke(self._pre_invoke(output.prompt))
        output.message_model_dump = message.model_dump()
        output.message_text = message.text
        output.error = None
        try:
            predicted_label = self._parse_llm_output(
                self._post_invoke(message.text))
        except ValueError as err:
            _logger.error(err)
            output.error = str(err)
            raise self.RunError(
                output.error, output) from err  # pyright: ignore
        else:
            assert predicted_label in self.labels
            output.predicted_label = predicted_label
        assert output.predicted_label is not None or output.error is not None
        return output


@dataclasses.dataclass
class BulkClassificationInput(TaskInput):
    """LLM-backed bulk classification task input."""

    #: Sequence of sub-task inputs.
    inputs: Sequence[ClassificationInput]


@dataclasses.dataclass
class BulkClassificationOutput(TaskOutput):
    """LLM-backed bulk classification task output."""

    #: Sequence of sub-task outputs.
    outputs: Sequence[ClassificationOutput]

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['outputs'] = [out.to_dict() for out in self.outputs]
        return t


TBulkInput = TypeVar(
    'TBulkInput',
    bound=BulkClassificationInput,
    default=BulkClassificationInput)
TBulkOutput = TypeVar(
    'TBulkOutput',
    bound=BulkClassificationOutput,
    default=BulkClassificationOutput)


class BulkClassification(Task[TBulkInput, TBulkOutput]):
    """LLM-backed bulk classification task."""

    _Input = BulkClassificationInput
    _Output = BulkClassificationOutput

    Input: TypeAlias = ClassificationInput  # pyright: ignore
    Output: TypeAlias = ClassificationOutput  # pyright: ignore

    #: Actual labels.
    actual_labels: Sequence[ClassificationInput] | None

    #: Default actual-label to be used if not found in `actual_labels`.
    actual_labels_default: Classification.Label | None

    #: Helper function used to build a subtask from the given input.
    _make_subtask_callback: Callable[[ClassificationInput], Classification]

    def __init__(
            self,
            actual_labels: Iterable[ClassificationInput] | None = None,
            actual_labels_default: Classification.Label | None = None,
            **kwargs: Any,
    ) -> None:
        if actual_labels is None:
            self.actual_labels = None
        else:
            self.actual_labels = list(actual_labels)
        self.actual_labels_default = actual_labels_default
        self._make_subtask_callback = functools.partial(
            self._make_subtask, **kwargs)
        super().__init__(**kwargs)

    @abc.abstractmethod
    def _make_subtask(
            self,
            input: ClassificationInput,
            **kwargs: Any
    ) -> Classification:
        raise NotImplementedError

    @override
    def _pre_run(self, **kwargs: Any) -> TBulkOutput:
        return super()._pre_run(
            outputs=[],
            **kwargs)

    @override
    def _run(self, output: TBulkOutput) -> TBulkOutput:
        try:
            import tqdm
            progress = (lambda x: tqdm.tqdm(list(x)))
        except ImportError:
            progress = (lambda x: x)
        for input in progress(self.input.inputs):
            output.outputs.append(  # type: ignore
                self._make_subtask_callback(input).run())
        return output
