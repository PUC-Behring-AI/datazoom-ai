# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from .itemization import Itemization


@dataclasses.dataclass
class Variable(Itemization, item_class='Value'):
    """A variable together with its possible values."""

    def __hash__(self) -> int:
        return hash(self.label)

    @property
    def values(self) -> list[Variable.Value]:
        """The child values."""
        return self.items       # type: ignore

    @dataclasses.dataclass
    class Value(Itemization.Item):
        """Value item."""

        def __hash__(self) -> int:
            if self.parent is not None:
                return hash((self.parent, self.label))
            else:
                return hash(self.label)

        @property
        def variable(self) -> Variable | None:
            """The parent variable (if any)."""
            assert self.parent is None or isinstance(self.parent, Variable)
            return self.parent

        @variable.setter
        def variable(self, variable: Variable | None) -> None:
            self.parent = variable
