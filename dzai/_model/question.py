# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from .._typing import Sequence, TypeVar
from .itemization import Itemization

TAnswer = TypeVar(
    'TAnswer', bound='Question.Answer',  # pyright: ignore
    default='Question.Answer', covariant=True)  # pyright: ignore


@dataclasses.dataclass(unsafe_hash=True)
class Question(Itemization[TAnswer], item_class='Answer'):
    """Question object."""

    @dataclasses.dataclass(unsafe_hash=True)
    class Answer(Itemization.Item):
        """Answer object."""

        @property
        def question(self) -> Question | None:
            """The parent question."""
            assert self.parent is None or isinstance(self.parent, Question)
            return self.parent

    @property
    def answers(self) -> Sequence[TAnswer]:
        """The question answers."""
        return self.children


TValue = TypeVar(
    'TValue', bound='Variable.Value',         # pyright: ignore
    default='Variable.Value', covariant=True)  # pyright: ignore


@dataclasses.dataclass(unsafe_hash=True)
class Variable(Question[TValue], item_class='Value'):
    """Variable object."""

    @dataclasses.dataclass(unsafe_hash=True)
    class Value(Question.Answer):
        """Value object."""

        @property
        def variable(self) -> Variable | None:
            """The parent variable."""
            assert self.parent is None or isinstance(self.parent, Variable)
            return self.parent

    @property
    def values(self) -> Sequence[TValue]:
        """The variable values."""
        return self.children
