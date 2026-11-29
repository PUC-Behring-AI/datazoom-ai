# Copyright (C) 2026 PUC-Rio/PUC-Behring AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import itertools
import pathlib

import networkx

from .._typing import (
    Any,
    Iterable,
    Iterator,
    Mapping,
    Self,
    Set,
    TypeAlias,
    TypeVar,
    override,
)
from .object import Object
from .question import Question

TG_nx = TypeVar('TG_nx', bound=networkx.Graph)

TAnswer: TypeAlias = Question.Answer
TObject = TypeVar('TObject', bound=Question[TAnswer] | TAnswer)


@dataclasses.dataclass(frozen=True)
class Graph(Object, Mapping[TObject, Set[TObject]]):
    """Object graph."""

    @classmethod
    @override
    def check(cls, value: Any) -> Self:
        if isinstance(value, cls):
            return value
        else:
            try:
                return cls(value)
            except TypeError as err:
                raise TypeError(f'bad {cls.__name__}: {value}') from err

    @classmethod
    def of_edges(
            cls,
            edges: Iterable[tuple[TObject, TObject]],
            nodes: Iterable[TObject] | None = None
    ) -> Self:
        """Constructs graph from edges specification."""
        adj: dict[TObject, set[TObject]] = collections.defaultdict(set)
        for u in (nodes or ()):
            adj[u] = set()
        for u, v in edges:
            adj[u].add(v)
        return cls(adj)

    #: Adjacency table.
    adj: Mapping[TObject, Set[TObject]] =\
        dataclasses.field(compare=False, default_factory=dict)

    #: Set of notes.
    nodes: Set[TObject] =\
        dataclasses.field(compare=True, init=False, repr=False)

    #: Set of edges.
    edges: Set[tuple[TObject, TObject]] =\
        dataclasses.field(compare=True, init=False, repr=False)

    def __post_init__(self) -> None:
        adj = self.adj
        object.__setattr__(self, 'adj', {})
        for u, vs in dict(self.adj).items():
            self._add_node(Object.check(u))  # type: ignore
            for v in vs:
                self._add_edge(u, Object.check(v))  # type: ignore
        object.__setattr__(self, 'adj', adj)
        self._refresh()

    def _add_node(self, u: TObject) -> None:
        if u not in self.adj:
            self.adj[u] = set()  # type: ignore

    def _add_edge(self, u: TObject, v: TObject) -> None:
        self._add_node(u)
        self._add_node(v)
        self.adj[u].add(v)      # type: ignore

    def _refresh(self) -> None:
        object.__setattr__(     # noqa: PLC2801
            self, 'nodes', frozenset(itertools.chain(
                self.adj, *self.adj.values())))
        object.__setattr__(     # noqa: PLC2801
            self, 'edges', frozenset(itertools.chain(
                *([(k, v) for v in vs]
                  for k, vs in self.adj.items()))))

    def __getitem__(self, key: TObject) -> Set[TObject]:
        return self.adj[key]

    def __iter__(self) -> Iterator[TObject]:
        return iter(self.adj)

    def __len__(self) -> int:
        return len(self.adj)

    @override
    def __lt__(self, other: Any) -> bool:
        if not isinstance(other, type(self)):
            return NotImplemented  # pragma: no cover
        else:
            return self.edges < other.edges

    def _dump(self) -> None:    # pragma: no cover
        print(f'-- adj ({len(self.adj)}) --')
        for k, vs in self.adj.items():
            print(k.full_label, '->', ', '.join(v.full_label for v in vs))

    @override
    def digest(self) -> str:
        return self._hexdigest(
            type(self).__name__,
            *(self._hexdigest(k.digest(), *(v.digest() for v in vs))
              for k, vs in self.adj.items()))

    @classmethod
    @override
    def of_dict(cls, t: dict[str, Any]) -> Self:
        ###
        # FIXME: This is broken for `Itemization.Item` objects!
        ###
        adj: dict[Question, set[Question]] = collections.defaultdict(set)
        for u in t.get('nodes', ()):
            adj[Question.of_dict(u)] = set()
        for u, v in t.get('edges', ()):
            adj[Question.of_dict(u)].add(Question.of_dict(v))
        return cls(adj, metadata=t.get('metadata', {}))  # type: ignore

    @override
    def to_dict(self) -> dict[str, Any]:
        return {
            'type': type(self).__name__,
            'nodes': [u.to_dict() for u in self.nodes],
            'edges': [[u.to_dict(), v.to_dict()] for u, v in self.edges],
            'metadata': self.metadata}

    def to_nx_digraph(self) -> networkx.DiGraph:
        """Converts graph to Networkx digraph."""
        return self._to_nx_graph_tail(networkx.DiGraph())

    def to_nx_graph(self) -> networkx.Graph:
        """Converts graph to Networkx graph."""
        return self._to_nx_graph_tail(networkx.Graph())

    def _to_nx_graph_tail(self, g: TG_nx) -> TG_nx:
        for x in self.nodes:
            g.add_node(x)
        for u, v in self.edges:
            g.add_edge(u, v)
        return g

    def to_pydot(self) -> Any:
        import pydot
        g = pydot.Dot(
            graph_type='digraph',
            ranksep=2.0,
            rankdir='LR')
        it = iter(
                {x for x in self.nodes if hasattr(x, 'children')} |
                {x.parent for x in self.nodes  # pyright: ignore
                 if hasattr(x, 'parent')})
        for x in it:
            assert isinstance(x, Question)
            g.add_node(pydot.Node(
                x.digest(),
                shape='Mrecord',
                label=self._mk_pydot_label(x)))
        for u, v in self.edges:
            g.add_edge(pydot.Edge(
                (f'{u.parent.digest()}:{u.parent.index(u)}'  # pyright: ignore
                 if hasattr(u, 'parent') and u.parent        # pyright: ignore
                 else f'{u.digest()}:_'),
                (f'{v.parent.digest()}:{v.parent.index(v)}'  # pyright: ignore
                 if hasattr(v, 'parent') and v.parent        # pyright: ignore
                 else f'{v.digest()}:_'),
                arrowsize=.75))
        return g

    @classmethod
    def _mk_pydot_label(cls, obj: Question) -> str:
        assert isinstance(obj, Question)

        def it() -> Iterator[str]:
            yield '<_>' + cls._mk_pydot_label_fmt(
                obj.to_text(children=False))
            for i, child in enumerate(obj):
                yield f'<{i}>' + cls._mk_pydot_label_fmt(
                    child.to_text(label='short'))
        return ' | '.join(it())

    @classmethod
    def _mk_pydot_label_fmt(
            cls,
            text: str
    ) -> str:
        import textwrap
        return textwrap.fill(cls._mk_pydot_label_escape(
            text.strip()), width=35) + r'\l'

    @classmethod
    def _mk_pydot_label_escape(
            cls,
            text: str,
            tr: dict[int, str] = str.maketrans({  # noqa: B008
                '<': '&lt;',
                '>': '&gt;',
                '\n': r'\l',
            })
    ) -> str:
        return text.translate(tr)

    def write_svg(
            self,
            path: pathlib.Path | str,
            **kwargs: Any
    ) -> None:
        """Writes graph to SVG."""
        self.to_pydot(**kwargs).write_svg(path)

    def is_acyclic(self) -> bool:
        """Tests whether directed graph is a acyclic."""
        return bool(networkx.is_directed_acyclic_graph(
            self.to_nx_digraph()))

    def reverse(self) -> Self:
        """Computes the reverse of graph."""
        return type(self).of_edges(
            ((v, u) for u, v in self.edges), self.nodes)

    def transitive_closure(self) -> Self:
        """Computes the transitive closure of graph."""
        g = networkx.transitive_closure(
            self.to_nx_digraph(), reflexive=None)           # pyright: ignore
        return Graph.of_edges(edges=g.edges, nodes=g.nodes)  # type: ignore

    def transitive_reduction(self) -> Self:
        """Computes the transitive reduction of graph."""
        g = networkx.transitive_reduction(self.to_nx_digraph())
        return Graph.of_edges(edges=g.edges, nodes=g.nodes)  # type: ignore
