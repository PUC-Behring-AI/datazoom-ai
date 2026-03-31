from __future__ import annotations
from .answer import Answer

import dataclasses
import enum


@dataclasses.dataclass
class Question:
    """Text question."""

    class Type(enum.Enum):
        """Question type."""

        MULTIPLE_CHOICE = enum.auto()
        TEXT = enum.auto()
        UNKNOWN = enum.auto()
 
        @classmethod
        def ofName(cls, name: str) -> Question.Type:
            for value in iter(cls):
                if value.name == name:
                    return value
            raise ValueError('bad question type: ' + name)

    #: Document type.
    type: Type

    #: Question label.
    label: str

    #: Question text.
    text: str

    #: Question answers.
    answers: list[Answer] | None

    #: Question comments.
    comments: list[str] | None