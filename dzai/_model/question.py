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

    @property
    def answers(self) -> list[Question.Answer]:
        """The child answers."""
        return self.items       # type: ignore

    @dataclasses.dataclass
    class Answer(Itemization.Item):
        """Answer item."""

        def __hash__(self) -> int:
            if self.parent is not None:
                return hash((self.parent, self.label))
            else:
                return hash(self.label)

        @property
        def question(self) -> Question | None:
            """The parent question (if any)."""
            assert self.parent is None or isinstance(self.parent, Question)
            return self.parent

        @question.setter
        def question(self, question: Question | None) -> None:
            self.parent = question
