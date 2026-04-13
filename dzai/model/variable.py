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

    @dataclasses.dataclass
    class Value(Itemization.Item):
        """Value item."""
