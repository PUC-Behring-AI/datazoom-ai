# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from ..typing import (
    Any,
    Callable,
    cast,
    ClassVar,
    Final,
    Iterable,
    NewType,
    override,
    Sequence,
    TypeAlias,
    TypeVar,
)
from .task import Task

_logger: Final[logging.Logger] = logging.getLogger(__name__)

TInput = TypeVar('TInput')

#: Type of classification labels.
Label = NewType('Label', str)


class Classification(Task[TInput, Label]):
    """LLM-backed classification task."""

    #: Alias for the type of classification labels.
    Label: TypeAlias = Label

    #: Classification label constructor.
    as_label = Label

    @dataclasses.dataclass
    class Results(Task.Results[Label]):
        """LLM-backed classification task output."""

        #: LLM model dump (obtained via LangChain).
        model_dump: dict[str, Any]

        #: The language tag used in the task.
        language: str

        #: The prompt string used in the task.
        prompt: str

        #: Ground-truth (true label, if known).
        ground_truth: Label | None = None

        #: LLM message model dump (obtained via LangChain).
        message_model_dump: dict[str, Any] | None = None

        #: Message text (obtained via LangChain).
        message_text: str | None = None

    #: Default language tag.
    default_language: ClassVar[str] = 'en'

    #: Default prompt templates (indexed by language tag).
    default_prompt_templates: ClassVar[dict[str, PromptTemplate]]

    #: Classification labels (must be set in subclass).
    labels: ClassVar[tuple[Label, ...]]

    #: Examples.
    examples: Sequence[tuple[TInput, Label]]

    #: Ground-truth.
    ground_truth: Label | None

    #: Language tag.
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

    def __init__(
            self,
            input: TInput,
            examples: Iterable[tuple[TInput, Label | str]] | None = None,
            ground_truth: Label | str | None = None,
            language: str | None = None,
            prompt_template: PromptTemplate | str | None = None,
            llm: BaseChatModel | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(input)
        self.examples = self._check_examples(examples)
        self.ground_truth = self._check_ground_truth(ground_truth)
        self.language = self._check_language(language)
        self.prompt_template = self._check_prompt_template(
            prompt_template, self.language)
        self._llm = self._make_llm(llm, **kwargs)

    def _check_examples(
            self,
            examples: Iterable[tuple[TInput, Label | str]] | None
    ) -> Sequence[tuple[TInput, Label]]:
        return examples or []   # type: ignore

    def _check_ground_truth(
            self,
            ground_truth: Label | str | None
    ) -> Label | None:
        return Label(ground_truth) if ground_truth is not None else None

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
            raise ValueError(f'no such classification label: {text}')
        return cast(Label, text)

    @override
    def _make_results(self, /, **kwargs: Any) -> Results:
        return super()._make_results(  # type: ignore
            model_dump=self._llm.model_dump(),
            language=self.language,
            prompt=self._generate_llm_input(),
            ground_truth=self.ground_truth,
            **kwargs)

    @override
    def _run(self) -> Results:
        results = self._make_results()
        message = self._llm.invoke(self._pre_invoke(results.prompt))
        results.message_model_dump = message.model_dump()
        results.message_text = message.text
        try:
            predicted_label = self._parse_llm_output(
                self._post_invoke(message.text))
        except ValueError as err:
            _logger.error(err)
            results.error = str(err)
            raise self.Error(
                results.error, results=results) from err  # pyright: ignore
        else:
            assert predicted_label in self.labels
            results.output = predicted_label  # type: ignore
        assert results.output is not None or results.error is not None
        return results


class BooleanClassification(Classification[TInput]):
    """LLM-backed boolean (yes/no) classification task."""

    #: The "yes" label.
    YES: ClassVar[Classification.Label] = Label('yes')

    #: The "no" label.
    NO: ClassVar[Classification.Label] = Label('no')

    #: Boolean classification labels.
    labels = (NO, YES)

    _re_label: ClassVar[re.Pattern] =\
        re.compile(r'(yes|no|sim|não)', re.IGNORECASE)

    _tr_text_to_label: ClassVar[dict[str, dict[str, Label]]] =\
        {'en': {},
         'pt': {'sim': YES, 'não': NO}}

    _tr_label_to_text: ClassVar[dict[str, dict[Label, str]]] =\
        {'en': {},
         'pt': {YES: 'sim', NO: 'não'}}

    def _label_to_text(self, label: Label) -> str:
        return self._tr_label_to_text[self.language].get(label, label)

    def _text_to_label(self, text: str) -> Label:
        m = self._re_label.match(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse (yes/no) label from: {text}')
        out = m.group(1).lower()
        label = Label(self._tr_text_to_label[self.language].get(out, out))
        assert label in self.labels
        return label

    @override
    def _parse_llm_output(self, text: str) -> Label:
        return super()._parse_llm_output(self._text_to_label(text))


class BulkClassification(
        Task[Sequence[TInput], Sequence[Classification.Results]]):
    """LLM-backed bulk classification task."""

    #: Ground-truth.
    ground_truth: Sequence[tuple[TInput, Label]] | None

    #: Fallback ground-truth (used if input is not found in `ground-truth`).
    ground_truth_fallback: Label | None

    #: Callback used to build a classification task from the given input.
    _classification_task_cb: Callable[[TInput], Classification[TInput]]

    def __init__(
            self,
            input: Sequence[TInput],
            ground_truth: Iterable[tuple[TInput, Label | str]] | None = None,
            ground_truth_fallback: Label | str | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(list(input))
        self.ground_truth = self._check_ground_truth(ground_truth)
        self.ground_truth_fallback = self._check_ground_truth_fallback(
            ground_truth_fallback)
        self._classification_task_cb = self._make_classification_task_cb(
            **kwargs)

    def _check_ground_truth(
            self,
            ground_truth: Iterable[tuple[TInput, Label | str]] | None
    ) -> Sequence[tuple[TInput, Label]] | None:
        if ground_truth is not None:
            return list(ground_truth)  # type: ignore
        else:
            return None

    def _check_ground_truth_fallback(
            self,
            ground_truth_fallback: Label | str | None
    ) -> Label | None:
        return ground_truth_fallback  # type: ignore

    def _make_classification_task_cb(
            self,
            **kwargs: Any
    ) -> Callable[[TInput], Classification[TInput]]:
        assert 'ground_truth' not in kwargs

        def cb(input: TInput) -> Classification[TInput]:
            if self.ground_truth is not None:
                for t in self.ground_truth:
                    if t[0] == input:
                        kwargs['ground_truth'] = t[1]
                        break
                if 'ground_truth' not in kwargs:
                    kwargs['ground_truth'] = self.ground_truth_fallback
            return self._make_classification_task(input, **kwargs)
        return cb

    @abc.abstractmethod
    def _make_classification_task(
            self,
            input: TInput,
            **kwargs: Any
    ) -> Classification[TInput]:
        raise NotImplementedError

    @override
    def _run(self) -> Task.Results[Sequence[Classification.Results]]:
        try:
            import tqdm
            progress = (lambda x: tqdm.tqdm(list(x)))
        except ImportError:
            progress = (lambda x: x)
        results = self._make_results()
        results.output = []
        for input in progress(self.input):
            try:
                res = self._classification_task_cb(input).run()  # type: ignore
            except self.Error as err:
                assert err.results is not None
                res = err.results        # type: ignore
                results.error = str(err)  # last error message
            finally:
                results.output.append(res)  # type: ignore
        return results
