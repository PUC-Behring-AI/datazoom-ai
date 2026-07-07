# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import re

from .._typing import Any, ClassVar, Iterator, Self, cast, override
from .object import Object


@dataclasses.dataclass(order=True)
class Itemization(Object):
    """An itemization object together with its sequence of items."""

    @dataclasses.dataclass(order=True)
    class Item(Object):
        """Item in an itemization."""

        #: Parent itemization (if any).
        parent: Itemization | None = dataclasses.field(
            default_factory=type(None), compare=False)

        def to_markdown(self, quoted: bool = False, heading: int = 1) -> str:
            footnotes: list[str] = []

            def it() -> Iterator[str]:
                if quoted:
                    yield '> '
                yield f'* ({self.label}) {self.text}'
                for cmt in self.comments:
                    yield f' [^{len(footnotes) + 1}]'
                    footnotes.append(cmt)
                for i, text in enumerate(footnotes, 1):
                    if quoted:
                        yield '\n>\n>'
                    else:
                        yield '\n\n'
                    yield f'[^{i}]: {text}'
                yield '\n'
            return ''.join(it())

        def _repr_markdown_(self) -> str:
            return self.to_markdown(quoted=False, heading=0)

    #: Concrete subclasses.
    _itemization_classes: ClassVar[list[type[Itemization]]] = []  # noqa: RUF008

    #: Concrete class to be used for items.
    _item_class: ClassVar[type[Item] | None] = None

    @classmethod
    def __init_subclass__(cls, /, item_class: str) -> None:
        cls._itemization_classes.append(cls)
        cls._item_class = getattr(cls, item_class)
        cls._md_re_heading = re.compile(rf'{cls.__name__}\s+(\S+)\.(.*)')

    @classmethod
    def _iterate_other_itemization_classes(cls) -> Iterator[type[Itemization]]:
        for other_cls in cls._itemization_classes:
            if other_cls != cls:
                yield other_cls

    #: Itemization items (children).
    items: list[Item] = dataclasses.field(default_factory=list)  # pyright: ignore

    def add_item(self, item: Item) -> None:
        """Adds item to itemization."""
        assert self._item_class is not None
        assert isinstance(item, self._item_class)
        item.parent = self
        self.items.append(item)

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        obj = super().of_dict(t)

        def it() -> Iterator[Itemization.Item]:
            for x in t.get('items', []):
                assert cls._item_class is not None
                item = cls._item_class.of_dict(x)
                item.parent = obj
                yield item
        obj.items = list(it())
        return obj

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['items'] = [x.to_dict() for x in self.items]
        return t

    def to_plain_text(self, single_line: bool = False) -> str:
        """Converts itemization to plain text representation."""
        return (' ' if single_line else '\n').join(itertools.chain(
            (self.text,), ('* ' + item.text for item in self.items)))

    #: Patterns used to parse the Markdown representation.
    _md_re_heading: ClassVar[re.Pattern[str] | None] = None
    _md_re_item: ClassVar[re.Pattern[str]] = re.compile(r'(?:\((.*?)\))?(.*)')
    _md_re_coloneq: ClassVar[re.Pattern[str]] = re.compile('(.*?):=(.*)')

    class _Skip(BaseException):
        pass

    @classmethod
    def _md_match_heading(cls, s: str) -> tuple[type[Itemization], str, str]:
        for ty in cls._itemization_classes:
            assert ty._md_re_heading is not None
            m = ty._md_re_heading.match(s)
            if m is not None:
                return ty, *map(str.strip, m.groups())  # type: ignore
        raise cls._Skip

    @classmethod
    def _md_match_item(cls, s: str) -> tuple[str, str]:
        m = cls._md_re_item.match(s)
        if m is None:
            raise cls._Skip
        return tuple(map(str.strip, m.groups()))  # type: ignore

    @classmethod
    @override
    def _of_markdown(cls, md: Object._Markdown) -> Iterator[Self]:
        assert isinstance(md.tree, list)
        seen: list[tuple[int, type[Itemization], str]] = []  # seen sections
        it = iter(md.tree)
        for t in it:
            try:
                label: str
                text: str
                s: str
                if t['type'] == 'heading':
                    level = t['attrs']['level']
                    while seen and level <= seen[-1][0]:
                        seen.pop()
                    s = t['children'][0]['raw']
                    ty, label, text = cls._md_match_heading(s)
                    seen.append((level, ty, label))
                    if cls is not Itemization and cls != ty:
                        raise cls._Skip
                    obj = ty(label=label, text=text, comments=list(
                        md.resolve_footnotes_raw(t['children'])))
                    saved_it, it = itertools.tee(it, 2)
                    t = next(it)
                    try:
                        for x in t['children']:
                            metadata: dict[str, Any] = {}
                            s = ''.join(md.raw(x))
                            label, text = ty._md_match_item(s)
                            m = ty._md_re_coloneq.match(label)
                            if m is not None:
                                k, v = m.groups()
                                label = k
                                if v:
                                    if len(seen) > 1:
                                        v = f'{seen[-2][2]}({v})'
                                    metadata['map'] = v
                            assert ty._item_class is not None
                            obj.add_item(ty._item_class(
                                label=label, text=text, comments=list(
                                    md.resolve_footnotes_raw(x)),
                                metadata=metadata))
                    except (KeyError, IndexError, cls._Skip):
                        it = saved_it
                        continue
                    else:
                        yield cast(Self, obj)
            except (KeyError, IndexError, cls._Skip):
                continue

    def to_markdown(self, quoted: bool = False, heading: int = 1) -> str:
        footnotes: list[str] = []

        def it() -> Iterator[str]:
            if quoted:
                yield '> '
            yield f'{"#" * heading} '
            if not heading:
                yield '**'
            yield f'{type(self).__name__} {self.label}. '
            yield self.text
            if not heading:
                yield '**'
            for cmt in self.comments:
                yield f' [^{len(footnotes) + 1}]'
                footnotes.append(cmt)
            for item in self.items:
                yield '\n'
                if quoted:
                    yield '> '
                yield f'* ({item.label or ""}) {item.text}'
                for cmt in item.comments:
                    yield f' [^{len(footnotes) + 1}]'
                    footnotes.append(cmt)
            for i, text in enumerate(footnotes, 1):
                if quoted:
                    yield '\n>\n>'
                else:
                    yield '\n\n'
                yield f'[^{i}]: {text}'
            yield '\n'
        return ''.join(it())

    def _repr_markdown_(self) -> str:
        return self.to_markdown(quoted=False, heading=0)
