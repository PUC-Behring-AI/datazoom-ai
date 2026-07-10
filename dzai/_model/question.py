# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from .._typing import Sequence
from .itemization import Itemization


@dataclasses.dataclass(order=True, unsafe_hash=True)
class Question(Itemization, item_class='Answer'):
    """Question object."""

    @dataclasses.dataclass(order=True, unsafe_hash=True)
    class Answer(Itemization.Item):
        """Answer object."""

        @property
        def question(self) -> Question | None:
            """The parent question."""
            assert self.parent is None or isinstance(self.parent, Question)
            return self.parent

    @property
    def answers(self) -> Sequence[Question.Answer]:
        """The question answers."""
        return self.items       # type: ignore


@dataclasses.dataclass(order=True, unsafe_hash=True)
class Variable(Question, item_class='Value'):
    """Variable object."""

    @dataclasses.dataclass(order=True, unsafe_hash=True)
    class Value(Question.Answer):
        """Value object."""

        @property
        def variable(self) -> Variable | None:
            """The parent variable."""
            assert self.parent is None or isinstance(self.parent, Variable)
            return self.parent

    @property
    def values(self) -> Sequence[Variable.Value]:
        """The variable values."""
        return self.items       # type: ignore
