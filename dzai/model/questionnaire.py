from __future__ import annotations
import dataclasses

from .question import Question


@dataclasses.dataclass
class Questionnaire:

    year: str
    questions: list[Question]
