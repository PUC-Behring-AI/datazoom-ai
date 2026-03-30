from __future__ import annotations
import dataclasses  

@dataclasses.dataclass
class Answer:

    label: str
    text: str
    comment: str | None = None
