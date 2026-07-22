# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

# import dataclasses

# from .._typing import Any, Self, Set
# from .question import Question


# @dataclasses.dataclass(order=True)
# class QuestionSet(Set[Question]):
#     """Question set."""

#     #: The underlying question set.
#     data: set[Question]

#     @classmethod
#     def check(cls, value: Any) -> Self:
#         """Coerces value to question set."""
#         if isinstance(value, cls):
#             return value
#         else:
#             return cls(map(Question.check, value))

#     @classmethod
#     def of_dict(cls, t: dict[str, Any]) -> Self:
#         """Converts dictionary to question set."""
#         return cls(data=t['data'])

#     def to_dict(self) -> dict[str, Any]:
#         """Converts question set to dictionary."""
#         return {
#             'type': type(self).__name__,
#             'data': sorted(self.data)}
