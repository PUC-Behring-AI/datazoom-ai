# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import pathlib
import re

from .typing import Any, cast, ClassVar, Iterator, override, Self, TypeAlias

_Markdown: TypeAlias = str | dict[str, Any] | list[dict[str, Any]]

__all__ = (
    'Question',
    'Variable',
)


@dataclasses.dataclass
class Object:
    """Base class for model objects."""

    #: Object label.
    label: str

    #: Object text.
    text: str

    #: Variable comments.
    comments: list[str] = dataclasses.field(
        default_factory=list, compare=False)

    #: Variable metadata.
    metadata: dict[str, Any] = dataclasses.field(
        default_factory=dict, compare=False)

    def __str__(self) -> str:
        import pprint
        return pprint.pformat(self)

    @classmethod
    def of_dict(cls, t: dict[str, Any]) -> Self:
        """Converts dictionary to model object."""
        return cls(
            label=t['label'],
            text=t['text'],
            comments=t.get('comments', []),
            metadata=t.get('metadata', {}))

    def to_dict(self) -> dict[str, Any]:
        """Converts model object to dictionary."""
        return {
            'type': type(self).__name__,
            'label': self.label,
            'text': self.text,
            'comments': self.comments,
            'metadata': self.metadata}

    @classmethod
    def of_json(cls, s: str) -> Self:
        """Converts JSON string to model object."""
        import json
        return cls.of_dict(json.loads(s))

    def to_json(self) -> str:
        """Converts model object to JSON string."""
        import json
        return json.dumps(self.to_dict())

    @dataclasses.dataclass
    class Markdown:
        """Markdown tree."""

        #: Internal tree.
        tree: _Markdown

        @classmethod
        def parse(cls, text: str) -> Self:
            """Parses text into Markdown tree."""
            import mistune as mt
            return cls(mt.create_markdown(
                renderer=None, plugins=['footnotes'])(text))

        @property
        def foonotes(self) -> _Markdown:
            if isinstance(self.tree, list):
                if self.tree[-1]['type'] == 'footnotes':
                    return self.tree[-1]['children']
            return []

        def dfs(
                self,
                tree: _Markdown | None = None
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

        def raw(self, tree: _Markdown | None = None) -> Iterator[str]:
            return (t['raw'] for t in self.dfs(tree)  # type: ignore
                    if 'type' in t and t['type'] == 'text' and 'raw' in t)

        def resolve_footnote(self, key: _Markdown) -> _Markdown:
            try:
                if isinstance(key, dict):
                    key = key['raw']
                for t in self.foonotes:
                    if isinstance(t, dict) and t['attrs']['key'] == key:
                        return t
            except BaseException:
                pass
            return ''

        def resolve_footnotes(self, tree: _Markdown) -> _Markdown:
            if isinstance(tree, str):
                return tree
            else:
                return [self.resolve_footnote(t)  # type: ignore
                        for t in self.dfs(tree)
                        if 'type' in t
                        and t['type'] == 'footnote_ref']

        def resolve_footnotes_raw(self, tree: _Markdown) -> Iterator[str]:
            return self.raw(self.resolve_footnotes(tree))

    @classmethod
    def _of_markdown(cls, md: Markdown) -> Iterator[Self]:
        raise NotImplementedError

    @classmethod
    def of_markdown(cls, text: str) -> Iterator[Self]:
        """Loads model objects from Markdown string."""
        yield from cls._of_markdown(cls.Markdown.parse(text))

    @classmethod
    def of_markdown_file(cls, path: pathlib.Path | str) -> Iterator[Self]:
        """Loads model objects from Markdown file."""
        with open(path) as fp:
            try:
                for obj in cls.of_markdown(fp.read()):
                    obj.metadata['file'] = str(path)
                    yield obj
            except ValueError as err:
                raise ValueError(f'{path}: {err.args[0]}')

    @classmethod
    def of_markdown_dir(cls, path: pathlib.Path | str) -> Iterator[Self]:
        """Loads model objects from Markdown files in directory."""
        yield from itertools.chain(*map(
            cls.of_markdown_file, pathlib.Path(path).rglob('*.md')))


@dataclasses.dataclass
class Itemization(Object):
    """Itemization object (i.e., sequence of items)."""

    @dataclasses.dataclass
    class Item(Object):
        """Item in an itemization."""

        #: Parent itemization (if any).
        parent: Itemization | None = dataclasses.field(
            default_factory=type(None), compare=False)

    #: Itemization children.
    children: list[Item] = dataclasses.field(default_factory=list)

    #: Concrete subclasses.
    _itemization_classes: ClassVar[list[type[Itemization]]] = []

    #: Concrete class to be used for items.
    _item_class: ClassVar[type[Item]]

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

    def add_child(self, child: Item) -> None:
        """Adds child item to itemization."""
        assert isinstance(child, self._item_class)
        child.parent = self
        self.children.append(child)  # type: ignore

    def add_comment(self, comment: str) -> None:
        """Adds comment to itemization."""
        self.comments.append(comment)

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        obj = super().of_dict(t)

        def it() -> Iterator[Itemization.Item]:
            for x in t.get('children', []):
                child = cls._item_class.of_dict(x)
                child.parent = obj
                yield child
        obj.children = list(it())
        return obj

    @override
    def to_dict(self) -> dict[str, Any]:
        t = super().to_dict()
        t['children'] = [x.to_dict() for x in self.children]
        return t

    #: Markdown patterns.
    _md_re_heading: ClassVar[re.Pattern]
    _md_re_item: ClassVar[re.Pattern] = re.compile(r'(?:\((.*?)\))?(.*)')
    _md_re_coloneq: ClassVar[re.Pattern] = re.compile('(.*?):=(.*)')

    class _Skip(BaseException):
        pass

    @classmethod
    def _md_match_heading(cls, s: str) -> tuple[str, str]:
        m = cls._md_re_heading.match(s)
        if m is None:
            raise cls._Skip
        return tuple(map(str.strip, m.groups()))  # type: ignore

    @classmethod
    def _md_match_item(cls, s: str) -> tuple[str, str]:
        m = cls._md_re_item.match(s)
        if m is None:
            raise cls._Skip
        return tuple(map(str.strip, m.groups()))  # type: ignore

    @classmethod
    @override
    def _of_markdown(cls, md: Object.Markdown) -> Iterator[Self]:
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
                    try:
                        label, text = cls._md_match_heading(s)
                    except cls._Skip as skip:
                        for other in cls._iterate_other_itemization_classes():
                            try:
                                other_label, _ = other._md_match_heading(s)
                                seen.append((level, other, other_label))
                            except cls._Skip:
                                pass
                        raise skip
                    obj = cls(label=label, text=text, comments=list(
                        md.resolve_footnotes_raw(t['children'])))
                    saved_it, it = itertools.tee(it, 2)
                    t = next(it)
                    try:
                        for x in t['children']:
                            metadata = {}
                            s = ' '.join(md.raw(x))
                            label, text = cls._md_match_item(s)
                            m = cls._md_re_coloneq.match(label)
                            if m is not None:
                                k, v = m.groups()
                                label = k
                                if v:
                                    if seen:
                                        v = f'{seen[-1][2]}({v})'
                                    metadata['map'] = v
                            obj.add_child(cls._item_class(
                                label=label, text=text, comments=list(
                                    md.resolve_footnotes_raw(x)),
                                metadata=metadata))
                    except (KeyError, IndexError, cls._Skip):
                        it = saved_it
                        continue
                    else:
                        yield cast(Self, obj)
                    seen.append((level, cls, label))
            except (KeyError, IndexError, cls._Skip):
                continue


@dataclasses.dataclass
class Variable(Itemization, item_class='Value'):
    """Variable derived from a questionnaire."""

    @dataclasses.dataclass
    class Value(Itemization.Item):
        """Variable value."""


@dataclasses.dataclass
class Question(Itemization, item_class='Answer'):
    """Question in questionnaire."""

    @dataclasses.dataclass
    class Answer(Itemization.Item):
        """Answer alternative."""
