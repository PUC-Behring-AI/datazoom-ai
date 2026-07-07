# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

from .._typing import Sequence, cast
from .itemization import Itemization, xdataclass


@xdataclass
class Question(Itemization, item_class='Answer'):
    """Question object."""

    @xdataclass
    class Answer(Itemization.Item):
        """Answer object."""

        @property
        def question(self) -> Question | None:
            """The parent question (if any)."""
            assert self.parent is None or isinstance(self.parent, Question)
            return self.parent

        @question.setter
        def question(self, question: Question | None) -> None:
            self.parent = question

    @property
    def answers(self) -> Sequence[Question.Answer]:
        """The question answers."""
        return cast(Sequence[Question.Answer], self.items)


@xdataclass
class Variable(Question, item_class='Value'):
    """Variable object."""

    @xdataclass
    class Value(Question.Answer):
        """Value object."""

        @property
        def variable(self) -> Variable | None:
            """The parent variable (if any)."""
            assert self.parent is None or isinstance(self.parent, Variable)
            return self.parent

        @variable.setter
        def variable(self, variable: Variable | None) -> None:
            self.parent = variable

    @property
    def values(self) -> Sequence[Variable.Value]:
        """The variable values."""
        return cast(Sequence[Variable.Value], self.items)
