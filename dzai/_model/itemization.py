# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools
import pathlib
import re
import typing

from .._typing import (
    Any,
    Callable,
    Iterator,
    Self,
    Sequence,
    TypeAlias,
    TypeVar,
    cast,
    override,
)
from .object import Object

_MD_Tree: TypeAlias = str | dict[str, Any] | list[dict[str, Any]]


@dataclasses.dataclass(unsafe_hash=True)
class _MD_Object(Object):
    """Base class for markdown objects."""

    #: Object label.
    label: str

    #: Object text.
    text: str

    @override
    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented
        elif type(self) is type(other):
            return (self.label, self.text) < (other.label, other.text)
        else:
            return not issubclass(type(self), type(other))

    @property
    def full_label(self) -> str:
        """The full label of object."""
        return self.get_full_label()

    def get_full_label(self) -> str:
        """Gets the full label of object."""
        return self.label

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        return cls(
            label=t['label'],
            text=t['text'],
            metadata=t.get('metadata', {}))

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            'type': type(self).__name__,
            'label': self.label,
            'text': self.text,
            'metadata': self.metadata}

    @dataclasses.dataclass
    class _Markdown:
        """Markdown tree."""

        #: The underlying tree.
        tree: _MD_Tree

        @classmethod
        def parse(cls, text: str) -> Self:
            import mistune as mt
            return cls(mt.create_markdown(
                renderer=None, plugins=['footnotes'])(text))

        @property
        def footnotes(self) -> _MD_Tree:
            if (isinstance(self.tree, list) and
                self.tree[-1]['type'] == 'footnotes'):
                return cast(_MD_Tree, self.tree[-1]['children'])
            return []

        def dfs(
                self,
                tree: _MD_Tree | None = None
        ) -> Iterator[dict[str, Any]]:
            tree = tree if tree is not None else self.tree
            assert tree is not None
            if isinstance(tree, list):
                for t in tree:
                    if 'children' in t:
                        yield from self.dfs(t['children'])
                    else:
                        yield t
            elif isinstance(tree, dict):
                yield from self.dfs([tree])

        def raw(self, tree: _MD_Tree | None = None) -> Iterator[str]:
            return (t['raw'] for t in self.dfs(tree)
                    if 'type' in t and t['type'] == 'text' and 'raw' in t)

        def resolve_footnote(self, key: _MD_Tree) -> _MD_Tree:
            try:
                if isinstance(key, dict):
                    key = key['raw']
                for t in self.footnotes:
                    if isinstance(t, dict) and t['attrs']['key'] == key:
                        return t
            except BaseException:  # noqa
                pass
            return ''

        def resolve_footnotes(self, tree: _MD_Tree) -> _MD_Tree:
            if isinstance(tree, str):
                return tree
            else:
                return [
                    self.resolve_footnote(t)  # type: ignore
                    for t in self.dfs(tree)
                    if 'type' in t and t['type'] == 'footnote_ref']

        def resolve_footnotes_raw(self, tree: _MD_Tree) -> Iterator[str]:
            return self.raw(self.resolve_footnotes(tree))

    @classmethod
    def _of_markdown(
            cls,
            md: _Markdown, /,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        raise NotImplementedError  # pragma: nocover

    @classmethod
    def of_markdown(
            cls,
            text: str, /,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        """Loads objects from Markdown text."""
        yield from cls._of_markdown(
            cls._Markdown.parse(text), exclusive=exclusive)

    @classmethod
    def of_markdown_file(
            cls,
            path: pathlib.Path | str, /,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        """Loads objects from Markdown file."""
        with open(path, 'r', encoding='utf-8') as fp:
            try:
                for obj in cls.of_markdown(fp.read(), exclusive=exclusive):
                    obj.metadata['file'] = str(path)
                    yield obj
            except ValueError as err:
                raise ValueError(f'{path}: {err.args[0]}')

    @classmethod
    def of_markdown_dir(
            cls,
            path: pathlib.Path | str, /,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        """Loads objects from Markdown files in directory."""
        f = functools.partial(cls.of_markdown_file, exclusive=exclusive)
        yield from itertools.chain(*map(
            f, sorted(pathlib.Path(path).rglob('*.md'))))

    def to_markdown(self, quoted: bool = False, heading: int = 1) -> str:
        """Converts object to Markdown string."""
        raise NotImplementedError  # pragma: nocover

    def _repr_markdown_(self) -> str:
        return self.to_markdown(quoted=False, heading=0)  # pragma: nocover

    def to_text(self) -> str:
        """Converts object to plain text string."""
        return self.text


TItem = TypeVar(
    'TItem', bound='Itemization.Item', covariant=True)  # pyright: ignore


@dataclasses.dataclass(unsafe_hash=True)
class Itemization(_MD_Object, Sequence[TItem]):  # pyright: ignore
    """Itemization object."""

    @dataclasses.dataclass
    class Item(_MD_Object):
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
                raise ValueError(f'bad full label: {s}')  # pragma: nocover
            parent_label, item_label = m.groups()
            assert parent_label is not None
            if item_label is None:
                return None, parent_label
            else:
                return parent_label, item_label[1:-1]

        #: Parent itemization.
        parent: Itemization | None =\
            dataclasses.field(compare=False, default_factory=lambda: None)

        @override
        def digest(self) -> str:
            return self._hexdigest(type(self).__name__, self.label, self.text)

        @override
        def get_full_label(self) -> str:
            if self.parent:
                return f'{self.parent.label}({self.label})'
            else:
                return super().get_full_label()

        @override
        def to_markdown(self, quoted: bool = False, heading: int = 1) -> str:
            footnotes: list[str] = []

            def it() -> Iterator[str]:
                if quoted:
                    yield '> '
                yield f'* ({self.label}) {self.text}'
                for cmt in self.metadata.get('footnotes', ()):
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
    _item_class: typing.ClassVar[type[TItem] | None] = None  # pyright: ignore

    @classmethod
    def __init_subclass__(cls, /, item_class: str) -> None:
        cls._itemization_classes.add(cls)
        cls._item_class = getattr(cls, item_class)
        cls._md_re_heading = re.compile(rf'{cls.__name__}\s+(\S+)\.(.*)')

    #: Itemization children (items).
    children: Sequence[TItem] = dataclasses.field(default_factory=tuple)

    def __post_init__(self) -> None:
        assert self._item_class is not None
        saved_children = self.children
        self.children = ()      # reset children
        for child in saved_children:
            self._add(self._item_class.check(child))

    def __len__(self) -> int:
        return len(self.children)

    @typing.overload
    def __getitem__(self, key: int) -> TItem:
        ...

    @typing.overload
    def __getitem__(self, key: slice) -> Sequence[TItem]:
        ...

    @typing.overload
    def __getitem__(self, key: str) -> TItem:
        ...

    def __getitem__(self, key: int | slice | str) -> Sequence[TItem] | TItem:
        if isinstance(key, str):
            for child in self.children:
                if child.label == key:
                    return child
            raise KeyError(key)
        else:
            return self.children[key]

    def __iter__(self) -> Iterator[TItem]:
        return iter(self.children)

    def _add(self, child: Any) -> None:
        assert self._item_class is not None
        assert isinstance(child, self._item_class)
        child.parent = self
        self.children = tuple(itertools.chain(self.children, (child,)))

    @override
    def digest(self) -> str:
        return self._hexdigest(
            type(self).__name__, self.label, self.text, *(
                item.digest() for item in self.children))

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        type_ = t.get('type', cls.__name__)
        if type_ != cls.__name__:
            for constr in cls._itemization_classes:
                if constr.__name__ == type_:
                    return cast(Self, constr.of_dict(t))  # reroute
            raise ValueError(f'bad type: {type_}')
        obj = super().of_dict(t)

        def it() -> Iterator[TItem]:
            for x in t.get('children', []):
                assert cls._item_class is not None
                item = cls._item_class.of_dict(x)
                item.parent = obj
                yield item
        obj.children = tuple(it())
        return obj

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['children'] = [x.to_dict() for x in self.children]
        return t

    @override
    def to_text(
            self,
            text: bool | None = True,
            children: bool | None = True,
            question_sep: str | Callable[[str], str] = (
                lambda s: '?' if s[-1].isalpha() else ''),
            item_sep: str = ' '
    ) -> str:
        def it() -> Iterator[str]:
            if text:
                if callable(question_sep):
                    yield self.text + question_sep(self.text)
                else:
                    yield self.text + question_sep
            if children:
                yield from ('* ' + item.text for item in self.children)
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
    def _of_markdown(
            cls,
            md: _MD_Object._Markdown,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        assert isinstance(md.tree, list)
        exclusive = True if exclusive is None else bool(exclusive)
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
                    if (not issubclass(ty, cls)
                            or (exclusive and ty != cls)):
                        raise cls._Skip
                    fns = list(md.resolve_footnotes_raw(t['children']))
                    obj = ty(
                        label=label,
                        text=text,
                        metadata={'footnotes': fns} if fns else {})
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
                                    metadata['maps-to'] = v
                            assert ty._item_class is not None  # pyright: ignore
                            fns = list(md.resolve_footnotes_raw(x))
                            if fns:
                                metadata['footnotes'] = fns
                            obj._add(ty._item_class(  # pyright: ignore
                                label=label, text=text, metadata=metadata))
                    except (KeyError, IndexError, cls._Skip):
                        it = saved_it
                        continue
                    else:
                        yield obj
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
            for cmt in self.metadata.get('footnotes', ()):
                yield f' [^{len(footnotes) + 1}]'
                footnotes.append(cmt)
            for item in self.children:
                yield '\n'
                if quoted:
                    yield '> '
                yield f'* ({item.label or ""}) {item.text}'
                for cmt in item.metadata.get('footnotes', ()):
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
