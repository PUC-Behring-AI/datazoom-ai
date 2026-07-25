# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from .._typing import Sequence, TypeVar
from .itemization import Itemization

TAnswer_co = TypeVar(
    'TAnswer_co', bound='Question.Answer',  # pyright: ignore
    default='Question.Answer', covariant=True)  # pyright: ignore


@dataclasses.dataclass(frozen=True)
class Question(Itemization[TAnswer_co], item_class='Answer'):
    """Question object."""

    @dataclasses.dataclass(frozen=True)
    class Answer(Itemization.Item):
        """Answer object."""

        @property
        def question(self) -> Question | None:
            """The parent question."""
            assert self.parent is None or isinstance(self.parent, Question)
            return self.parent

    @property
    def answers(self) -> Sequence[TAnswer_co]:
        """The question answers."""
        return self.children


TValue_co = TypeVar(
    'TValue_co', bound='Variable.Value',      # pyright: ignore
    default='Variable.Value', covariant=True)  # pyright: ignore


@dataclasses.dataclass(frozen=True)
class Variable(Question[TValue_co], item_class='Value'):
    """Variable object."""

    @dataclasses.dataclass(frozen=True)
    class Value(Question.Answer):
        """Value object."""

        @property
        def variable(self) -> Variable | None:
            """The parent variable."""
            assert self.parent is None or isinstance(self.parent, Variable)
            return self.parent

    @property
    def values(self) -> Sequence[TValue_co]:
        """The variable values."""
        return self.children
