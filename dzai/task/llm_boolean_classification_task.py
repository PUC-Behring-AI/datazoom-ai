# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import re

from ..typing import ClassVar, override, TypeAlias, TypeVar
from .llm_classification_task import (
    LLM_ClassificationTask,
    LLM_ClassificationTaskInput,
    LLM_ClassificationTaskOutput,
)


@dataclasses.dataclass
class LLM_BooleanClassificationTaskInput(LLM_ClassificationTaskInput):
    """LLM-backed boolean classification task input."""


@dataclasses.dataclass
class LLM_BooleanClassificationTaskOutput(LLM_ClassificationTaskOutput):
    """LLM-backed boolean classification task output."""


TInput = TypeVar(
    'TInput',
    bound=LLM_BooleanClassificationTaskInput,
    default=LLM_BooleanClassificationTaskInput)
TOutput = TypeVar(
    'TOutput',
    bound=LLM_BooleanClassificationTaskOutput,
    default=LLM_BooleanClassificationTaskOutput)


class LLM_BooleanClassificationTask(
        LLM_ClassificationTask[TInput, TOutput]):
    """LLM-backed boolean (yes/no) classification task."""

    _Input = LLM_BooleanClassificationTaskInput
    _Output = LLM_BooleanClassificationTaskOutput

    Input: TypeAlias = LLM_BooleanClassificationTaskInput  # pyright: ignore
    Output: TypeAlias = LLM_BooleanClassificationTaskOutput  # pyright: ignore

    #: The "yes" class.
    YES: ClassVar[LLM_ClassificationTask.Label] =\
        LLM_ClassificationTask.make_label('yes')

    #: The "no" class.
    NO: ClassVar[LLM_ClassificationTask.Label] =\
        LLM_ClassificationTask.make_label('no')

    #: The two classification labels.
    labels = (NO, YES)

    _re_prediction: ClassVar[re.Pattern] =\
        re.compile(r'(yes|no|sim|não)', re.IGNORECASE)

    _tr_prediction: ClassVar[dict[
        str, dict[str, LLM_ClassificationTask.Label]]] =\
        {'en': {},
         'pt': {'sim': YES, 'não': NO}}

    _tr_prediction_inv: ClassVar[
        dict[str, dict[LLM_ClassificationTask.Label, str]]] =\
        {'en': {},
         'pt': {YES: 'sim', NO: 'não'}}

    def _prediction_to_text(
            self,
            prediction: LLM_ClassificationTask.Label
    ) -> str:
        return self._tr_prediction_inv[self.language].get(
            prediction, prediction)

    def _text_to_prediction(
            self,
            text: str
    ) -> LLM_ClassificationTask.Label:
        m = self._re_prediction.match(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse (yes/no) prediction from: {text}')
        out = m.group(1).lower()
        prediction = LLM_ClassificationTask.make_label(
            self._tr_prediction[self.language].get(out, out))
        assert prediction in self.labels
        return prediction

    @override
    def _parse_llm_output(self, text: str) -> LLM_ClassificationTask.Label:
        return super()._parse_llm_output(self._text_to_prediction(text))
