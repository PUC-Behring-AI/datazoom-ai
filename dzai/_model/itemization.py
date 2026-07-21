# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import re
import typing

from .._typing import (
    Any,
    Callable,
    Iterable,
    Iterator,
    Self,
    Sequence,
    cast,
    override,
)
from .object import Object


@dataclasses.dataclass(order=True, unsafe_hash=True)
class Itemization(Object):
    """Itemization object."""

    @dataclasses.dataclass(order=True, unsafe_hash=True)
    class Item(Object):
        """Item in an itemization."""

        @classmethod
        def parse_full_label(
                cls,
                s: str,
                _re: re.Pattern[str] = re.compile(r'^(.*?)(\(.*\))?$')
        ) -> tuple[str | None, str]:
            """Parses item full label."""
            m = _re.match(s)
            if m is None:
                raise ValueError(f'bad full label: {s}')
            parent_label, item_label = m.groups()
            assert parent_label is not None
            if item_label is None:
                return None, parent_label
            else:
                return parent_label, item_label[1:-1]

        #: Parent itemization.
        parent: Itemization | None =\
            dataclasses.field(default_factory=lambda: None, compare=False)

        @property
        def full_label(self) -> str:
            """The full label of item."""
            if self.parent:
                return f'{self.parent.label}({self.label})'
            else:
                return self.label

        @override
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
                        yield '\n>\n> '
                    else:
                        yield '\n\n'
                    yield f'[^{i}]: {text}'
                yield '\n'
            return ''.join(it())

    #: Concrete subclasses.
    _itemization_classes: typing.ClassVar[set[Any]] = set()

    #: Concrete class to be used for items.
    _item_class: typing.ClassVar[type[Item] | None] = None

    @classmethod
    def __init_subclass__(cls, /, item_class: str) -> None:
        cls._itemization_classes.add(cls)
        cls._item_class = getattr(cls, item_class)
        cls._md_re_heading = re.compile(rf'{cls.__name__}\s+(\S+)\.(.*)')

    def _add_item(self, item: Item) -> None:
        assert self._item_class is not None
        assert isinstance(item, self._item_class)
        item.parent = self
        self.items = tuple(itertools.chain(self.items, (item,)))

    #: Itemization items (children).
    items: Sequence[Item] = dataclasses.field(default_factory=tuple)

    def __post_init__(self) -> None:
        assert self._item_class is not None
        items = self.items
        self.items = ()
        for item in items:
            self._add_item(self._item_class.check(item))

    @classmethod
    def combined_product(
            cls,
            collections: Iterable[Iterable[Self]]
    ) -> Iterator[tuple[Self, Self]]:
        """Computes the combined product of collections."""
        for x, y in itertools.combinations(collections, 2):
            yield from itertools.product(x, y)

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
        obj.items = tuple(it())
        return obj

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['items'] = [x.to_dict() for x in self.items]
        return t

    @override
    def to_text(
            self,
            text: bool | None = True,
            items: bool | None = True,
            question_sep: str | Callable[[str], str] = (
                lambda s: '?' if s[-1].isalpha() else ''),
            item_sep: str = ' '
    ) -> str:
        def it() -> Iterator[str]:
            if text:
                if isinstance(question_sep, str):
                    yield self.text + question_sep
                elif callable(question_sep):
                    yield self.text + question_sep(self.text)
                else:
                    raise ValueError(
                        f'bad question separator: {question_sep}')
            if items:
                yield from ('* ' + item.text for item in self.items)
        return item_sep.join(it())

    #: Patterns used to parse the Markdown representation.
    _md_re_heading: typing.ClassVar[re.Pattern[str] | None] = None

    _md_re_item: typing.ClassVar[re.Pattern[str]] =\
        re.compile(r'(?:\((.*?)\))?(.*)')

    _md_re_coloneq: typing.ClassVar[re.Pattern[str]] =\
        re.compile('(.*?):=(.*)')

    class _Skip(BaseException):
        pass

    @classmethod
    def _md_match_heading(cls, s: str) -> tuple[type[Itemization], str, str]:
        for ty in cls._itemization_classes:
            assert ty._md_re_heading is not None
            m = ty._md_re_heading.match(s)
            if m is not None:
                return ty, *map(str.strip, m.groups())  # pyright: ignore
        raise cls._Skip

    @classmethod
    def _md_match_item(cls, s: str) -> tuple[str, str]:
        m = cls._md_re_item.match(s)
        assert m is not None    # this match should always succeed
        label, text = m.groups()
        if label and text:
            return tuple(map(str.strip, (label, text)))  # type: ignore
        else:
            raise cls._Skip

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
                            try:
                                label, text = ty._md_match_item(s)
                            except cls._Skip:
                                continue
                            else:
                                assert label is not None
                                assert text is not None
                            m = ty._md_re_coloneq.match(label)
                            if m is not None:
                                k, v = m.groups()
                                label = k
                                if v:
                                    if len(seen) > 1:
                                        v = f'{seen[-2][2]}({v})'
                                    metadata['map'] = v
                            assert ty._item_class is not None
                            obj._add_item(ty._item_class(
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

    @override
    def to_markdown(self, quoted: bool = False, heading: int = 1) -> str:
        footnotes: list[str] = []

        def it() -> Iterator[str]:
            if quoted:
                yield '> '
            if heading:
                yield f'{"#" * heading} '
            else:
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
                    yield '\n>\n> '
                else:
                    yield '\n\n'
                yield f'[^{i}]: {text}'
            yield '\n'
        return ''.join(it())
