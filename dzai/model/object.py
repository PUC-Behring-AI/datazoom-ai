# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import itertools
import pathlib

from ..typing import Any, Iterator, Self, TypeAlias

Tree: TypeAlias = str | dict[str, Any] | list[dict[str, Any]]


@dataclasses.dataclass
class Object:
    """Base class for model objects."""

    _mk_empty_dict =\
        (lambda: dataclasses.field(default_factory=dict))  # type: ignore

    _mk_empty_list =\
        (lambda: dataclasses.field(default_factory=list))  # type: ignore

    @dataclasses.dataclass
    class Markdown:

        tree: Tree

        @classmethod
        def parse(cls, text: str) -> Self:
            import mistune as mt
            return cls(mt.create_markdown(
                renderer=None, plugins=['footnotes'])(text))

        @property
        def foonotes(self) -> Tree:
            if isinstance(self.tree, list):
                if self.tree[-1]['type'] == 'footnotes':
                    return self.tree[-1]['children']
            return []

        def dfs(self, tree: Tree | None = None) -> Iterator[dict[str, Any]]:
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

        def raw(self, tree: Tree | None = None) -> Iterator[str]:
            return (t['raw'] for t in self.dfs(tree)  # type: ignore
                    if 'type' in t and t['type'] == 'text' and 'raw' in t)

        def resolve_footnote(self, key: Tree) -> Tree:
            try:
                if isinstance(key, dict):
                    key = key['raw']
                for t in self.foonotes:
                    if isinstance(t, dict) and t['attrs']['key'] == key:
                        return t
            except BaseException:
                pass
            return ''

        def resolve_footnotes(self, tree: Tree) -> Tree:
            if isinstance(tree, str):
                return tree
            else:
                return [self.resolve_footnote(t)  # type: ignore
                        for t in self.dfs(tree)
                        if 'type' in t
                        and t['type'] == 'footnote_ref']

        def resolve_footnotes_raw(self, tree: Tree) -> Iterator[str]:
            return self.raw(self.resolve_footnotes(tree))

    @classmethod
    @abc.abstractmethod
    def _of_markdown(cls, md: Markdown) -> Iterator[Self]:
        raise NotImplementedError

    @classmethod
    def of_markdown(cls, text: str) -> Iterator[Self]:
        yield from cls._of_markdown(cls.Markdown.parse(text))

    @classmethod
    def of_markdown_file(cls, path: pathlib.Path | str) -> Iterator[Self]:
        with open(path) as fp:
            try:
                yield from cls.of_markdown(fp.read())
            except ValueError as err:
                raise ValueError(f'{path}: {err.args[0]}')

    @classmethod
    def of_markdown_dir(cls, path: pathlib.Path | str) -> Iterator[Self]:
        yield from itertools.chain(*map(
            cls.of_markdown_file, pathlib.Path(path).rglob('*.md')))
