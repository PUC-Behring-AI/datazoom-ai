# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import re

from ..typing import ClassVar, override, TypeVar
from .llm_classification_task import (
    LLM_ClassificationTask,
    LLM_ClassificationTaskInput,
    LLM_ClassificationTaskOutput,
    LLM_ClassificationTaskParams,
)


@dataclasses.dataclass
class LLM_BooleanClassificationTaskInput(LLM_ClassificationTaskInput):
    """LLM-backed boolean classification task input."""


@dataclasses.dataclass(kw_only=True)
class LLM_BooleanClassificationTaskOutput(LLM_ClassificationTaskOutput):
    """LLM-backed boolean classification task output."""


@dataclasses.dataclass
class LLM_BooleanClassificationTaskParams(LLM_ClassificationTaskParams):
    """LLM-backed boolean classification task parameters."""


TInput = TypeVar('TInput', bound=LLM_BooleanClassificationTaskInput)
TOutput = TypeVar('TOutput', bound=LLM_BooleanClassificationTaskOutput)
TParams = TypeVar('TParams', bound=LLM_BooleanClassificationTaskParams)


class LLM_BooleanClassificationTask(
        LLM_ClassificationTask[TInput, TOutput, TParams]):
    """LLM-backed boolean (yes/no) classification task."""

    _Input = LLM_BooleanClassificationTaskInput
    _Output = LLM_BooleanClassificationTaskOutput
    _Params = LLM_BooleanClassificationTaskParams

    #: The "yes" class.
    YES: ClassVar[LLM_ClassificationTask.TClass] =\
        LLM_ClassificationTask.Class('yes')

    #: The "no" class.
    NO: ClassVar[LLM_ClassificationTask.TClass] =\
        LLM_ClassificationTask.Class('no')

    #: The two classification classes.
    classes = (YES, NO)

    _re_prediction: ClassVar[re.Pattern] =\
        re.compile(r'(yes|no|sim|não)', re.IGNORECASE)

    _tr_prediction: ClassVar[dict[
        str, dict[str, LLM_ClassificationTask.TClass]]] =\
        {'en': {},
         'pt': {'sim': YES, 'não': NO}}

    _tr_prediction_inv: ClassVar[
        dict[str, dict[LLM_ClassificationTask.TClass, str]]] =\
        {'en': {},
         'pt': {YES: 'sim', NO: 'não'}}

    def _prediction_to_text(
            self,
            prediction: LLM_ClassificationTask.TClass
    ) -> str:
        return self._tr_prediction_inv[self.language].get(
            prediction, prediction)

    def _text_to_prediction(
            self,
            text: str
    ) -> LLM_ClassificationTask.TClass:
        m = self._re_prediction.match(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse (yes/no) prediction from: {text}')
        out = m.group(1).lower()
        prediction = LLM_ClassificationTask.Class(
            self._tr_prediction[self.language].get(out, out))
        assert prediction in self.classes
        return prediction

    @override
    def _parse_output(self, params: TParams, text: str) -> str:
        return super()._parse_output(params, self._text_to_prediction(text))
