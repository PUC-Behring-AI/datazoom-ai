# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import re

from ..typing import ClassVar, override, TypeVar
from .llm_classification_task import (
    LLM_ClassificationTask,
    LLM_ClassificationTaskResults,
)


@dataclasses.dataclass(kw_only=True)
class LLM_BooleanClassificationTaskResults(LLM_ClassificationTaskResults):
    """LLM-backed boolean classification task results."""


TResults = TypeVar('TResults', bound=LLM_BooleanClassificationTaskResults)


class LLM_BooleanClassificationTask(LLM_ClassificationTask[TResults]):
    """LLM-backed boolean (yes/no) classification task."""

    _Results = LLM_BooleanClassificationTaskResults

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
    def _parse_output(self, text: str) -> str:
        return super()._parse_output(self._text_to_prediction(text))
