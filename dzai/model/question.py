# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses

from .itemization import Itemization


@dataclasses.dataclass
class Question(Itemization, item_class='Answer'):
    """A categorical question together with its possible answers."""

    def __hash__(self) -> int:
        return hash(self.label)

    @dataclasses.dataclass
    class Answer(Itemization.Item):
        """Answer item."""
