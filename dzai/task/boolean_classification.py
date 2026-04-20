# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import re

from ..typing import ClassVar, override, TypeAlias, TypeVar
from .classification import (
    Classification,
    ClassificationInput,
    ClassificationOutput,
)


@dataclasses.dataclass
class BooleanClassificationInput(ClassificationInput):
    """LLM-backed boolean classification task input."""


@dataclasses.dataclass
class BooleanClassificationOutput(ClassificationOutput):
    """LLM-backed boolean classification task output."""


TInput = TypeVar(
    'TInput',
    bound=BooleanClassificationInput,
    default=BooleanClassificationInput)
TOutput = TypeVar(
    'TOutput',
    bound=BooleanClassificationOutput,
    default=BooleanClassificationOutput)


class BooleanClassification(
        Classification[TInput, TOutput]):
    """LLM-backed boolean (yes/no) classification task."""

    _Input = BooleanClassificationInput
    _Output = BooleanClassificationOutput

    Input: TypeAlias = BooleanClassificationInput  # pyright: ignore
    Output: TypeAlias = BooleanClassificationOutput  # pyright: ignore

    #: The "yes" class.
    YES: ClassVar[Classification.Label] =\
        Classification.make_label('yes')

    #: The "no" class.
    NO: ClassVar[Classification.Label] =\
        Classification.make_label('no')

    #: The two classification labels.
    labels = (NO, YES)

    _re_label: ClassVar[re.Pattern] =\
        re.compile(r'(yes|no|sim|não)', re.IGNORECASE)

    _tr_text_to_label: ClassVar[dict[
        str, dict[str, Classification.Label]]] =\
        {'en': {},
         'pt': {'sim': YES, 'não': NO}}

    _tr_label_to_text: ClassVar[
        dict[str, dict[Classification.Label, str]]] =\
        {'en': {},
         'pt': {YES: 'sim', NO: 'não'}}

    def _label_to_text(self, label: Classification.Label) -> str:
        return self._tr_label_to_text[self.language].get(label, label)

    def _text_to_label(self, text: str) -> Classification.Label:
        m = self._re_label.match(text.strip())
        if m is None:
            raise ValueError(
                f'failed to parse (yes/no) label from: {text}')
        out = m.group(1).lower()
        label = Classification.make_label(
            self._tr_text_to_label[self.language].get(out, out))
        assert label in self.labels
        return label

    @override
    def _parse_llm_output(self, text: str) -> Classification.Label:
        return super()._parse_llm_output(self._text_to_label(text))
