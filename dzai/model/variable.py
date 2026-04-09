# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import re

from ..typing import Any, cast, Final, Iterator, override, Self, Sequence
from .object import Object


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
        comments: Sequence[str] = Object._mk_empty_list()  # pyright: ignore

        #: Value metadata.
        metadata: dict[str, Any] = Object._mk_empty_dict()  # pyright: ignore

        def __str__(self) -> str:
            def it() -> Iterator[str]:
                yield f'* ({self.label}) {self.text}'
                for comm in self.comments:
                    yield f'// {comm}'
                for k, v in self.metadata.items():
                    yield f'// ({k}:{v})'
            return ' '.join(it())

    #: Variable values.
    values: Sequence[Value] = Object._mk_empty_list()  # pyright: ignore

    #: Variable comments.
    comments: Sequence[str] = Object._mk_empty_list()  # pyright: ignore

    #: Variable metadata.
    metadata: dict[str, Any] = Object._mk_empty_dict()  # pyright: ignore

    def __str__(self) -> str:
        def it() -> Iterator[str]:
            yield f'# Variable {self.label}. {self.text}'
            for value in self.values:
                yield str(value)
            for comm in self.comments:
                yield ''
                yield f'// {comm}'
        return '\n'.join(it())

    _re_heading: Final[re.Pattern] = re.compile(r'Variable\s+(.*?)\.(.*)')
    _re_item: Final[re.Pattern] = re.compile(r'(?:\((.*?)\))?(.*)')
    _re_coloneq: Final[re.Pattern] = re.compile('(.*?):=(.*)')

    @classmethod
    @override
    def _of_markdown(cls, md: Object.Markdown) -> Iterator[Self]:
        assert isinstance(md.tree, list)
        it = iter(md.tree)
        for t in it:
            try:
                if t['type'] == 'heading':
                    m = cls._re_heading.match(t['children'][0]['raw'])
                    if m is None:
                        continue
                    label, text = map(str.strip, m.groups())
                    var = Variable(
                        label=label,
                        text=text,
                        comments=list(md.resolve_footnotes_raw(t['children'])))
                    saved_it, it = itertools.tee(it, 2)
                    t = next(it)
                    try:
                        for x in t['children']:
                            s = ' '.join(md.raw(x))
                            m = cls._re_item.match(s)
                            assert m is not None
                            s, text = map(str.strip, m.groups())
                            m = cls._re_coloneq.match(s)
                            if m is None:
                                raise ValueError(f'bad ":=" notation: {s}')
                            label, coloneq = m.groups()
                            assert isinstance(var.values, list)
                            var.values.append(var.Value(
                                var, label, text,
                                comments=list(md.resolve_footnotes_raw(x)),
                                metadata={'map': coloneq}))
                    except (KeyError, IndexError):
                        it = saved_it
                        continue
                    else:
                        yield cast(Self, var)
            except (KeyError, IndexError):
                continue
