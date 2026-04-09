# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import re
from typing import TYPE_CHECKING

from ..typing import Sequence
from .object import Object

if TYPE_CHECKING:  # pragma: no cover
    from .questionnaire import Questionnaire


@dataclasses.dataclass
class Variable(Object):
    """Variable derived from a questionnaire."""

    #: Variable id.
    label: str

    #: Variable text.
    text: str

    @dataclasses.dataclass
    class Value:
        """Variable value."""

        #: Parent variable.
        variable: Variable

        #: Value label.
        label: str

        #: Value text.
        text: str

        #: Value comments.
        comments: Sequence[str] = Object._mk_empty_list()

        #: Value metadata.
        metadata: dict[str, Any] = Object._mk_empty_dict()

    #: Variable values.
    values: Sequence[Value] = Object._mk_empty_list()

    #: Variable comments.
    comments: Sequence[str] = Object._mk_empty_list()

    #: Variable metadata.
    metadata: dict[str, Any] = Object._mk_empty_dict()

    @classmethod
    def of_markdown(cls, text: str) -> Self:
        return next(cls._of_markdown(cls._load_markdown(text)))

    _re_heading: Final[re.Pattern] = re.compile(r'Variable\s+(.*?)\.(.*)')
    _re_item: Final[re.Pattern] = re.compile(r'(?:\((.*?)\))?(.*)')
    _re_mapping: Final[re.Pattern] = re.compile('(.*?):=(.*)')

    @classmethod
    def _of_markdown(cls, md: Markdown) -> Iterator[Self]:
        it = iter(md)
        for t in it:
            try:
                if (t['type'] == 'heading'
                    and t['children'][0]['type'] == 'text'):
                    s = t['children'][0]['raw']
                    m = cls._re_heading.match(s)
                    if m is None:
                        continue
                    var = Variable(*map(str.strip, m.groups()))
                    saved_it, it = itertools.tee(it, 2)
                    t = next(it)
                    try:
                        children: list[str] = []
                        for child in t['children']:
                            s = child['children'][0]['children'][0]['raw']
                            m = cls._re_item.match(s)
                            assert m is not None
                            s, text = map(
                                str.strip, m.groups())
                            m = cls._re_mapping.match(s)
                            if m is None:
                                raise ValueError(
                                    f'bad mapping specification: "{s}"')
                            label, mapping = m.groups()
                            var.values.append(var.Value(
                                var, label, text,
                                metadata={'mapping': mapping}))
                    except (KeyError, IndexError):
                        it = saved_it
                        continue
                    else:
                        yield var
            except (KeyError, IndexError):
                continue
