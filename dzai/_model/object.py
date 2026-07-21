# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import itertools
import json
import pathlib

from .._typing import Any, Iterable, Iterator, Self, TypeAlias, cast

_MD: TypeAlias = str | dict[str, Any] | list[dict[str, Any]]


@dataclasses.dataclass(order=True)
class Object:
    """Base class for model objects."""

    #: Object label.
    label: str

    #: Object text.
    text: str

    #: Attached comments.
    comments: list[str] =\
        dataclasses.field(default_factory=list, compare=False)

    #: Attached metadata.
    metadata: dict[str, Any] =\
        dataclasses.field(default_factory=dict, compare=False)

    @classmethod
    def check(cls, value: Any) -> Self:
        """Coerces value to object."""
        if isinstance(value, cls):
            return value
        elif isinstance(value, dict):
            return cls.of_dict(value)
        elif isinstance(value, str):
            return cls.of_json(value)
        else:
            raise TypeError(f'bad {cls.__name__}: {value}')

    @classmethod
    def combined_product(
            cls,
            collections: Iterable[Iterable[Self]]
    ) -> Iterator[tuple[Self, Self]]:
        """Computes the combined product of collections."""
        for x, y in itertools.combinations(collections, 2):
            yield from itertools.product(x, y)

    @classmethod
    def _hexdigest(cls, arg: Any, *args: Any) -> str:
        import hashlib
        import json
        s = json.dumps(list(itertools.chain((arg,), args)))
        return hashlib.sha256(s.encode('utf-8')).hexdigest()

    def digest(self) -> str:
        """Computes digest identifier for object."""
        return self._hexdigest(type(self).__name__, self.label, self.text)

    @classmethod
    def of_dict(cls, t: dict[Any, Any]) -> Self:
        """Converts dictionary to object."""
        return cls(
            label=t['label'],
            text=t['text'],
            comments=t.get('comments', []),
            metadata=t.get('metadata', {}))

    def to_dict(self) -> dict[str, Any]:
        """Converts object to dictionary."""
        return {
            'type': type(self).__name__,
            'label': self.label,
            'text': self.text,
            'comments': self.comments,
            'metadata': self.metadata}

    @classmethod
    def of_json(cls, s: str, /, **kwargs: Any) -> Self:
        """Converts JSON string to object."""
        return cls.of_dict(json.loads(s))

    def to_json(self, /, **kwargs: Any) -> str:
        """Converts object to JSON string."""
        return json.dumps(self.to_dict(), **kwargs)

    @dataclasses.dataclass
    class _Markdown:
        """Markdown tree."""

        #: The underlying tree.
        tree: _MD

        @classmethod
        def parse(cls, text: str) -> Self:
            import mistune as mt
            return cls(mt.create_markdown(
                renderer=None, plugins=['footnotes'])(text))

        @property
        def footnotes(self) -> _MD:
            if (isinstance(self.tree, list) and
                self.tree[-1]['type'] == 'footnotes'):
                return cast(_MD, self.tree[-1]['children'])
            return []

        def dfs(
                self,
                tree: _MD | None = None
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

        def raw(self, tree: _MD | None = None) -> Iterator[str]:
            return (t['raw'] for t in self.dfs(tree)
                    if 'type' in t and t['type'] == 'text' and 'raw' in t)

        def resolve_footnote(self, key: _MD) -> _MD:
            try:
                if isinstance(key, dict):
                    key = key['raw']
                for t in self.footnotes:
                    if isinstance(t, dict) and t['attrs']['key'] == key:
                        return t
            except BaseException:  # noqa
                pass
            return ''

        def resolve_footnotes(self, tree: _MD) -> _MD:
            if isinstance(tree, str):
                return tree
            else:
                return [
                    self.resolve_footnote(t)  # type: ignore
                    for t in self.dfs(tree)
                    if 'type' in t and t['type'] == 'footnote_ref']

        def resolve_footnotes_raw(self, tree: _MD) -> Iterator[str]:
            return self.raw(self.resolve_footnotes(tree))

    @classmethod
    def _of_markdown(cls, md: _Markdown) -> Iterator[Self]:
        raise NotImplementedError  # pragma: nocover

    @classmethod
    def of_markdown(cls, text: str) -> Iterator[Self]:
        """Loads objects from Markdown string."""
        yield from cls._of_markdown(cls._Markdown.parse(text))

    @classmethod
    def of_markdown_file(cls, path: pathlib.Path | str) -> Iterator[Self]:
        """Loads objects from Markdown file."""
        with open(path, 'r', encoding='utf-8') as fp:
            try:
                for obj in cls.of_markdown(fp.read()):
                    obj.metadata['file'] = str(path)
                    yield obj
            except ValueError as err:
                raise ValueError(f'{path}: {err.args[0]}')

    @classmethod
    def of_markdown_dir(cls, path: pathlib.Path | str) -> Iterator[Self]:
        """Loads objects from Markdown files in directory."""
        yield from itertools.chain(*map(
            cls.of_markdown_file, sorted(pathlib.Path(path).rglob('*.md'))))

    def to_markdown(self, quoted: bool = False, heading: int = 1) -> str:
        """Converts object to Markdown string."""
        raise NotImplementedError  # pragma: nocover

    def _repr_markdown_(self) -> str:
        return self.to_markdown(quoted=False, heading=0)

    def to_text(self) -> str:
        """Converts object to plain text string."""
        return self.text
