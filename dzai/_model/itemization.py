# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools
import json
import logging
import pathlib
import re
import typing

from .._typing import (
    Any,
    Callable,
    Final,
    Iterator,
    Literal,
    Self,
    Sequence,
    TypeAlias,
    TypeVar,
    cast,
    override,
)
from .object import Object

_MD_Tree: TypeAlias = str | dict[str, Any] | list[dict[str, Any]]

_logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclasses.dataclass(frozen=True)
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

        def resolve_metadata(
                self,
                tree: _MD_Tree,
                _is_metadata: Callable[[str], bool] = (
                    lambda x: x.startswith('{') and x.endswith('}'))
        ) -> dict[str, Any]:
            it1, it2 = itertools.tee(self.resolve_footnotes_raw(tree))
            metadata = dict(itertools.chain(*(
                json.loads(mt).items()
                for mt in filter(_is_metadata, it1))))
            footnotes = list(itertools.filterfalse(_is_metadata, it2))
            if footnotes:
                metadata['footnotes'] = (
                    metadata.get('footnotes', []) + footnotes)
            return metadata

    @classmethod
    def of_markdown(
            cls,
            data: pathlib.Path | str | None = None, *,
            path: pathlib.Path | str | None = None,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        """Loads objects from Markdown."""
        if data is not None:
            if isinstance(data, str):
                yield from cls._of_markdown_data(data, exclusive=exclusive)
            elif isinstance(data, pathlib.Path):
                yield from cls._of_markdown_path(data, exclusive=exclusive)
            else:
                raise TypeError(f'bad data: {data}')
        if path is not None:
            yield from cls._of_markdown_path(path, exclusive=exclusive)

    @classmethod
    def _of_markdown_path(
            cls,
            path: pathlib.Path | str,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        path = pathlib.Path(path)
        if path.is_dir():
            f = functools.partial(cls._of_markdown_path, exclusive=exclusive)
            yield from itertools.chain(*map(f, sorted(path.rglob('*.md'))))
        else:
            with open(path, 'r', encoding='utf-8') as fp:
                try:
                    for obj in cls._of_markdown_data(
                            fp.read(), exclusive=exclusive):
                        obj.metadata['path'] = str(path)
                        yield obj
                except ValueError as err:
                    raise ValueError(f'{path}: {err.args[0]}')

    @classmethod
    def _of_markdown_data(
            cls,
            data: str,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        yield from cls._of_markdown(
            cls._Markdown.parse(data), exclusive=exclusive)

    @classmethod
    def _of_markdown(
            cls,
            md: _Markdown,
            exclusive: bool | None = None
    ) -> Iterator[Self]:
        raise NotImplementedError  # pragma: nocover

    def to_markdown(
            self, *,
            quoted: bool | None = None,
            heading: int | None = None,
            offset: int | None = None
    ) -> str:
        """Converts object to Markdown."""
        raise NotImplementedError  # pragma: nocover

    def _repr_markdown_(self) -> str:
        return self.to_markdown(quoted=False, heading=0)  # pragma: nocover

    def to_text(self, **kwargs: Any) -> str:
        """Converts object to plain text."""
        return self.text


TItem_co = TypeVar(
    'TItem_co', bound='Itemization.Item', covariant=True)  # pyright: ignore


@dataclasses.dataclass(frozen=True)
class Itemization(_MD_Object, Sequence[TItem_co]):  # pyright: ignore
    """Itemization object."""

    @dataclasses.dataclass(frozen=True)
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
            dataclasses.field(compare=True, default=None)

        @override
        def digest(self) -> str:
            return self._hexdigest(
                type(self).__name__, self.label, self.text,
                self.parent.digest() if self.parent is not None else '')

        @override
        def get_full_label(self) -> str:
            if self.parent:
                return f'{self.parent.label}({self.label})'
            else:
                return super().get_full_label()

        @override
        def to_text(
                self, *,
                label: bool | Literal['short', 'full', 'none'] | None = None,
                text: bool | None = None,
                text_suffix: str | Callable[[str], str] = '',
                **kwargs: Any,
        ) -> str:
            if label is None:
                label = 'short'
            elif not isinstance(label, str):
                label = bool(label)
            if isinstance(label, bool):
                label = 'none' if not label else 'short'
            assert isinstance(label, str)
            prefix: str
            if label == 'short':
                prefix = f'({self.label}) '
            elif label == 'full':
                prefix = f'{self.full_label}. '
            else:
                prefix = ''
            text = text if text is not None else True
            if text:
                suffix = (text_suffix(self.text)
                      if callable(text_suffix) else text_suffix)
                return prefix + self.text + suffix
            else:
                return prefix

        @override
        def to_markdown(
                self, *,
                quoted: bool | None = None,
                heading: int | None = None,
                offset: int | None = None
        ) -> str:
            quoted = quoted if quoted is not None else False
            heading = heading if heading is not None else 1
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
    _item_class: typing.ClassVar[type[TItem_co] | None] = None  # pyright: ignore

    @classmethod
    def __init_subclass__(cls, *, item_class: str) -> None:
        cls._itemization_classes.add(cls)
        cls._item_class = getattr(cls, item_class)
        cls._md_re_heading = re.compile(rf'{cls.__name__}\s+(\S+)\.(.*)')

    #: Itemization children (items).
    children: Sequence[TItem_co] =\
        dataclasses.field(
            ###
            # IMPORTANT: We do not compare children when testing
            # `Itemization` for equality.  We do this to avoid cycles, as
            # `Itemization.Item.__eq__()` calls `Itemization.__eq__()`.  A
            # more expensive alternative would be to define custom
            # `__eq__()` and `__hash__()` dunders.
            ###
            compare=False, default_factory=tuple)

    def __post_init__(self) -> None:
        assert self._item_class is not None
        item_class = self._item_class

        def it() -> Iterator[Itemization.Item]:
            seen: set[str] = set()
            for x in map(item_class.check, self.children):
                if x.label not in seen:
                    seen.add(x.label)
                    yield x
                else:
                    _logger.warning(
                        'duplicated item label in %s ignored: %s',
                        self.label, x.label)
        object.__setattr__(self, 'children', tuple(
            item_class.check(x).copy(parent=self) for x in it()))

    def __len__(self) -> int:
        return len(self.children)

    @typing.overload
    def __getitem__(self, key: int) -> TItem_co:
        ...

    @typing.overload
    def __getitem__(self, key: slice) -> Sequence[TItem_co]:
        ...

    @typing.overload
    def __getitem__(self, key: str) -> TItem_co:
        ...

    def __getitem__(
            self,
            key: int | slice | str
    ) -> Sequence[TItem_co] | TItem_co:
        if isinstance(key, str):
            for child in self.children:
                if child.label == key:
                    return child
            raise KeyError(key)
        else:
            return self.children[key]

    def __iter__(self) -> Iterator[TItem_co]:
        return iter(self.children)

    @override
    def digest(self) -> str:
        ###
        # See the IMPORTANT comment above.  The same policy applies for
        # digest().
        ###
        return self._hexdigest(type(self).__name__, self.label, self.text)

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

        def it() -> Iterator[TItem_co]:
            for x in t.get('children', []):
                assert cls._item_class is not None
                item = cls._item_class.of_dict(x)
                yield item
        return obj.copy(children=it())

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['children'] = [x.to_dict() for x in self.children]
        return t

    @override
    def to_text(
            self, *,
            label: bool | None = None,
            text: bool | None = None,
            children: bool | None = None,
            children_labels: bool | None = None,
            labels: bool | None = None,
            text_suffix: str | Callable[[str], str] = (
                lambda s: '?' if s[-1].isalnum() else ''),
            sep: str | None = None,
            **kwargs: Any,
    ) -> str:
        if labels is not None:
            label, children_labels = labels, labels
        else:
            label = label if label is not None else True
            children_labels = children_labels if label is not None else True
        text = text if text is not None else True
        children = children if children is not None else True
        sep = sep or '\n'

        def it() -> Iterator[str]:
            nonlocal label, text, children, children_labels, labels, sep
            if text:
                prefix = self.label + '. ' if label else ''
                suffix = (text_suffix(self.text)
                          if callable(text_suffix) else text_suffix)
                yield prefix + self.text + suffix
            if children:
                for child in self.children:
                    prefix = '* ' + (
                        f'({child.label}) ' if children_labels else '')
                    suffix = ''
                    yield prefix + child.text + suffix
        return sep.join(it())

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
                    obj = ty(
                        label=label,
                        text=text,
                        metadata=md.resolve_metadata(t['children']))
                    children: list[Itemization.Item] = []
                    saved_it, it = itertools.tee(it, 2)
                    t = next(it)
                    try:
                        for x in t['children']:
                            s = ''.join(md.raw(x))
                            try:
                                label, text = ty._md_match_item(s)
                            except cls._Skip:
                                continue
                            else:
                                assert label is not None
                                assert text is not None
                            metadata: dict[str, Any] = {}
                            m = ty._md_re_coloneq.match(label)
                            if m is not None:
                                k, v = m.groups()
                                label = k
                                if v:
                                    metadata['maps-to'] = []
                                    for ref in v.split(','):
                                        if len(seen) > 1:
                                            ref = f'{seen[-2][2]}({ref})'
                                        metadata['maps-to'].append(ref)
                            assert ty._item_class is not None  # pyright: ignore
                            children.append(ty._item_class(  # pyright: ignore
                                label=label,
                                text=text,
                                metadata={
                                    **md.resolve_metadata(x), **metadata}))
                    except (KeyError, IndexError, cls._Skip):
                        it = saved_it
                        yield obj
                        continue
                    else:
                        yield obj.copy(children=children)
            except (KeyError, IndexError, cls._Skip):
                continue

    @override
    def to_markdown(
            self, *,
            quoted: bool | None = None,
            heading: int | None = None,
            offset: int | None = None
    ) -> str:
        quoted = quoted if quoted is not None else False
        heading = heading if heading is not None else 1
        offset = offset if offset is not None else 0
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
            if self.metadata:
                for fn in self.metadata.get('footnotes', ()):
                    yield f' [^{len(footnotes) + offset + 1}]'
                    footnotes.append(fn)
                mt = {k: v for k, v in self.metadata.items()
                      if k != 'footnotes'}
                if mt:
                    yield f' [^{len(footnotes) + offset + 1}]'
                    footnotes.append(json.dumps(mt, ensure_ascii=False))
            for item in self.children:
                yield '\n'
                if quoted:
                    yield '> '
                yield f'* ({item.label or ""}) {item.text}'
                if item.metadata:
                    for fn in item.metadata.get('footnotes', ()):
                        yield f' [^{len(footnotes) + offset + 1}]'
                        footnotes.append(fn)
                    mt = {k: v for k, v in item.metadata.items()
                          if k != 'footnotes'}
                    if mt:
                        yield f' [^{len(footnotes) + offset + 1}]'
                        footnotes.append(json.dumps(mt, ensure_ascii=False))
            for i, text in enumerate(footnotes, 1):
                if quoted:
                    yield '\n>\n> '
                else:
                    yield '\n\n'
                yield f'[^{i + offset}]: {text}'
            yield '\n'
        return ''.join(it())
