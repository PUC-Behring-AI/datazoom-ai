# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import functools
import itertools
import logging
import re

from langchain_core.language_models import BaseChatModel
from langchain_core.prompts import PromptTemplate

from ..model import Question
from ..typing import (
    Any,
    Callable,
    ClassVar,
    Final,
    Iterable,
    override,
    TypedDict,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


def _load_default_prompt(
        filename: str,
        format: str = 'mustache'
) -> PromptTemplate:
    import importlib
    with importlib.resources.path(  # pyright: ignore
            'dzai.task.prompts') as dir:
        return PromptTemplate.from_file(
            dir / filename, template_format=format)


class Task:
    """Task."""

    @abc.abstractmethod
    def run(self) -> None:
        raise NotImplementedError


class LLM_Task(Task):
    """LLM task."""

    @classmethod
    def _mk_llm(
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

    #: The underlying language model.
    _llm: BaseChatModel

    def __init__(
            self,
            llm: BaseChatModel | None = None,
            **kwargs: Any
    ) -> None:
        self._llm = self._mk_llm(llm, **kwargs)

    def _llm_describe(self) -> str:
        t = self._llm._get_ls_params()
        params = [t.get('ls_provider'), t.get('ls_model_name')]
        return '<' + ('-'.join(
            filter(bool, params)) or 'unknown') + '>'  # type: ignore


class ClassificationTask(LLM_Task):
    """Classification task."""

    #: Default language.
    default_language: ClassVar[str] = 'en'

    #: Default prompt template indexed by language tag.
    default_prompt: ClassVar[dict[str, PromptTemplate]]

    #: Prompt template.
    prompt: PromptTemplate

    #: Classes.
    classes: ClassVar[tuple[str, ...]]

    #: Element in classes.
    result: str | None = None

    @abc.abstractmethod
    def __init__(
            self,
            language: str | None = None,
            prompt: PromptTemplate | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.language = language or self.default_language
        self.prompt = prompt or self.default_prompt[self.language]

    @abc.abstractmethod
    def _input(self) -> str:
        raise NotImplementedError

    @abc.abstractmethod
    def _output(self, response: str) -> str:
        if response not in self.classes:
            raise ValueError(response)
        return response

    def _pre_invoke(self, input: str) -> None:
        _logger.debug('invoking model %s with input:\n%s',
                      self._llm_describe(), input)

    def _post_invoke(self, output: str) -> None:
        _logger.debug('model output:\n%s', output)

    @override
    def run(self) -> None:
        if self.result is None:
            input = self._input()
            self._pre_invoke(input)
            message = self._llm.invoke(input)
            output = message.text
            self._post_invoke(output)
            self.result = self._output(output)


class BooleanClassificationTask(ClassificationTask):
    """Boolean classification task."""

    classes = ('yes', 'no')

    _re_output: ClassVar[re.Pattern] =\
        re.compile('(yes|no|sim|não)', re.IGNORECASE)

    _tr_output: ClassVar[dict[str, dict[str, str]]] =\
        {'en': {},
         'pt': {'sim': 'yes', 'não': 'no'}}

    _tr_output_inv: ClassVar[dict[str, dict[str, str]]] =\
        {'en': {},
         'pt': {'yes': 'sim', 'no': 'não'}}

    @override
    def _output(self, response: str) -> str:
        m = self._re_output.match(response.strip())
        if not m:
            raise ValueError(response)
        out = m.group(1).lower()
        return super()._output(
            self._tr_output[self.language].get(out, out))


class QuestionPairMatch(BooleanClassificationTask):
    """Computes match of a pair of questions."""

    default_prompt = {
        'pt': _load_default_prompt('question-pair-match-pt.mustache'),
        'en': _load_default_prompt('question-pair-match-en.mustache'),
    }

    #: Left question.
    left: Question

    #: Right question.
    right: Question

    #: Example.
    class Example(TypedDict):
        left: Question
        right: Question
        output: str

    #: Examples.
    examples: list[Example]

    def __init__(
            self,
            left: Question,
            right: Question,
            examples: Iterable[Example] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.left = left
        self.right = right
        self.examples = list(examples or [])

    @override
    def _input(self) -> str:
        return self.prompt.format(
            left=self.left.to_plain_txt(True),
            right=self.right.to_plain_txt(True),
            examples=[self._input_format_example(ex)
                      for ex in self.examples])

    def _input_format_example(self, t: Example) -> dict[str, str]:
        return {
            'left': t['left'].to_plain_txt(True),
            'right': t['right'].to_plain_txt(True),
            'output': self._tr_output_inv[self.language].get(
                t['output'], t['output']).upper()}


class QuestionMatch(Task):
    """Computes matches among sets of questions."""

    _mk_pair_match: Callable[[Question, Question], QuestionPairMatch]

    #: Entry in task result.
    class ResultEntry(TypedDict, total=False):
        left: Question
        right: Question
        result: str
        error: BaseException

    #: Matched questions in the given collections.
    result: list[ResultEntry] | None = None

    def __init__(
            self,
            collections: Iterable[Iterable[Question]],
            **kwargs: Any
    ) -> None:
        super().__init__()
        self._mk_pair_match = functools.partial(QuestionPairMatch, **kwargs)
        self.collections = collections

    @override
    def run(self) -> None:
        result = []
        for (X, Y) in itertools.combinations(self.collections, 2):
            for x, y in itertools.product(X, Y):
                t: QuestionMatch.ResultEntry = {'left': x, 'right': y}
                m = self._mk_pair_match(x, y)
                try:
                    m.run()
                    assert m.result is not None
                    t['result'] = m.result
                except BaseException as err:
                    t['error'] = err
                result.append(t)
        self.result = result
