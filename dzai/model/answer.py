# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import re
from typing import TYPE_CHECKING

from .object import Object, Markdown
from ..typing import Final, Iterator, Self, Sequence

if TYPE_CHECKING:  # pragma: no cover
    from .question import Question


@dataclasses.dataclass
class Answer(Object):
    """Answer of a question."""

    #: Parent question.
    question: Question

    #: Answer label.
    label: str

    #: Answer text.
    text: str

    #: Answer comments.
    comments: Sequence[str]

    @classmethod
    def of_markdown(cls, text: str) -> Self:
        return cls._of_markdown(cls._load_markdown(text))

    _re_heading: Final[re.Pattern] = re.compile(r'Variable\s+(.*?)\.(.*)')
    _re_item: Final[re.Pattern] = re.compile(r'(\(.*?\))?(.*)')
    _re_map: Final[re.Pattern] = re.compile('\d*:=(\d+,?)*\??')

    @classmethod
    def _of_markdown(cls, md: Markdown) -> Iterator[Self]:
        it = iter(md)
        for t in it:
            try:
                if (t['type'] == 'heading'
                    and t['children'][0]['type'] == 'text'):
                    m = cls._re_heading.match(t['children'][0]['raw'])
                    if m is not None:
                        label, text = map(str.strip, m.groups())
                        saved_it, it = itertools.tee(it, 2)
                        t = next(it)
                        try:
                            children: list[str] = []
                            for child in t['children']:
                                m = cls._re_item.match(
                                    child['children'][0]['children'][0]['raw'])
                                cmap, ctext = map(str.strip, m.groups())
                                print(cmap, ctext)
                        except:
                            it = saved_it
                            continue
            except KeyError:
                continue
