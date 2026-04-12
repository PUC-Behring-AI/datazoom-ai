# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import functools
import itertools
import logging
import re

from langchain_core.language_models import BaseLLM
from langchain_core.prompts import PromptTemplate

from .model import Question
from .typing import Any, Callable, ClassVar, Final, override, Set

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class Task:
    """Task."""

    @abc.abstractmethod
    def run(self) -> None:
        raise NotImplementedError


class LLM_Task(Task):
    """LLM task."""

    @classmethod
    def _mk_llm(cls, llm: BaseLLM | None, **kwargs: Any) -> BaseLLM:
        if llm is not None:
            return llm
        else:
            from langchain_ollama import OllamaLLM
            model = kwargs.pop('model', 'llama3.2')
            return OllamaLLM(model=model, **kwargs)

    #: The underlying language model.
    _llm: BaseLLM

    def __init__(self, llm: BaseLLM | None = None, **kwargs: Any) -> None:
        self._llm = self._mk_llm(llm, **kwargs)

    def _llm_describe(self) -> str:
        t = self._llm._get_ls_params()
        params = [t.get('ls_provider'), t.get('ls_model_name')]
        return '<' + ('-'.join(
            filter(bool, params)) or 'unknown') + '>'  # type: ignore


class ClassificationTask(LLM_Task):
    """Classification task."""

    #: Default prompt template.
    default_prompt: ClassVar[PromptTemplate]

    #: Prompt template.
    prompt: PromptTemplate

    #: Classes.
    classes: ClassVar[list[str]]

    #: Element in classes.
    result: str | None = None

    @abc.abstractmethod
    def __init__(
            self,
            prompt: PromptTemplate | None = None, /,
            **kwargs: Any
    ) -> None:
        super().__init__(**kwargs)
        self.prompt = prompt or self.default_prompt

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
            output = self._llm.invoke(input)
            self._post_invoke(output)
            self.result = self._output(output)


class BooleanClassificationTask(ClassificationTask):
    """Boolean classification task."""

    classes = ['yes', 'no']

    _re_output: Final[re.Pattern] =\
        re.compile('(yes|no|sim|não)', re.IGNORECASE)

    _tr_output: Final[dict[str, str]] =\
        {'sim': 'yes', 'não': 'no'}

    @override
    def _output(self, response: str) -> str:
        m = self._re_output.match(response.strip())
        if not m:
            raise ValueError(response)
        return super()._output(
            self._tr_output.get(m.group(1).lower(), response))


class QuestionMatch(Task):
    """Computes matches among sets of questions."""

    _mk_pair_match: Callable[[Question, Question], QuestionPairMatch]

    #: Matched questions in the given partitions.
    result: list[tuple[Question, Question]] | None = None

    def __init__(
            self,
            partitions: Set[Set[Question]],
            prompt: PromptTemplate | None = None,
            /, **kwargs: Any
    ) -> None:
        super().__init__()
        self._mk_pair_match = functools.partial(
            QuestionPairMatch, prompt=prompt, **kwargs)
        self.partitions = partitions

    @override
    def run(self) -> None:
        result = []
        for (X, Y) in itertools.combinations(self.partitions, 2):
            for x, y in itertools.product(X, Y):
                m = self._mk_pair_match(x, y)
                m.run()
                if m.result == 'yes':
                    result.append((x, y))
        self.result = result


class QuestionPairMatch(BooleanClassificationTask):
    """Computes match of a pair of questions."""

    classes = ['yes', 'no']
    default_prompt = PromptTemplate.from_template(
        template='''\
Aja como um cientista de dados. Você receberá duas perguntas \
cada uma com um conjunto de alternativas de resposta. Responda \
"SIM" se as perguntas tratarem exatamente do mesmo tema e possuírem
alternativas de reposta similares. Caso contrário, responda "NÃO".

Considere os seguintes exemplos:

# EXEMPLO

Pergunta 1: Qual a cor predominante do seu pet?
* Branco
* Cinza
* Marrom
* Outra

Pergunta 2: De que cor é o seu animal de estimação?
* Bege
* Branco
* Verde
* Outra

Saída: SIM

# EXEMPLO

Pergunta 1: Qual é a sua idade?
* Entre 10 e 17 anos
* Entre 18 e 30 anos
* Mais de 30 anos

Pergunta 2: Quantos quartos há na sua casa?
* 1
* 2
* 3 a 5
* Mais de 5

Saída: NÃO

Considerando os examplos acima, complete a saída para as perguntas abaixo. \
Responda apenas com a saída "SIM" ou "NÃO". \
Não inclua nenhum tipo de explicação ou sugestão adicional.

Pergunta 1: {left}

Pergunta 2: {right}

Saída:
        ''')

    #: Left question.
    left: Question

    #: Right question.
    right: Question

    def __init__(
            self,
            left: Question,
            right: Question,
            prompt: PromptTemplate | None = None,
            /, **kwargs: Any
    ) -> None:
        super().__init__(prompt, **kwargs)
        self.left = left
        self.right = right

    @override
    def _input(self) -> str:
        return self.prompt.format(
            left=self.left.to_plain_txt(),
            right=self.right.to_plain_txt())
