# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
import itertools
import logging

import networkx

from .._model import Graph, Question
from .._typing import (
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Self,
    Sequence,
    TypeAlias,
    override,
)
from .classification import BooleanClassification, BulkClassification
from .question_match import QuestionMatch1

TInput: TypeAlias = tuple[Question.Answer, Question.Answer]

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class AnswerMatch1(
        BooleanClassification[TInput],
        task_name='answer-match1'):
    """Answer match."""

    class GroundTruth(BooleanClassification.GroundTruth[TInput]):

        @classmethod
        @override
        def format(
                cls,
                input: TInput, *,
                verbose: bool | None = None,
                **kwargs: Any
        ) -> str:
            if verbose:
                return '\n'.join(
                    a.to_text(label=False) +
                    (' : ' + a.parent.to_text(sep=" ")) if a.parent else ''
                    for a in input)
            else:
                return ', '.join(a.full_label for a in input)

        _csv_input_slice = slice(0, 2)
        _csv_label_slice = slice(2, 3)
        _csv_header = ('left', 'right', 'label')

        @classmethod
        @override
        def _csv_write_input(cls, input: TInput) -> Iterator[Sequence[str]]:
            left, right = input
            yield left.full_label, right.full_label

        @classmethod
        @override
        def _read_csv(
                cls,
                row: Sequence[str], *,
                read_input: Callable[
                    [Sequence[str]], Iterator[TInput]],
                read_label: Callable[
                    [Sequence[str]], Iterator[AnswerMatch1.Label]]
        ) -> Iterator[tuple[TInput, AnswerMatch1.Label]]:
            for left, right in read_input(row[cls._csv_input_slice]):
                (spec,) = row[cls._csv_label_slice]
                if spec == '<-':
                    yield (right, left), AnswerMatch1.YES
                elif spec == '->':
                    yield (left, right), AnswerMatch1.YES
                elif spec == '=' or spec == '<->':
                    yield (left, right), AnswerMatch1.YES
                    yield (right, left), AnswerMatch1.YES
                else:
                    for label in read_label((spec,)):
                        yield (left, right), label

        def __init__(
                self,
                entries: Iterable[tuple[TInput, BooleanClassification.Label]],
        ) -> None:
            def it() -> Iterator[tuple[TInput, AnswerMatch1.Label]]:
                for (left, right), label in entries:
                    yield ((Question.Answer.check(left),
                            Question.Answer.check(right)),
                           AnswerMatch1.check_label(label))
            super().__init__(it())

        @classmethod
        def of_graph(
                cls,
                g: Graph[Question.Answer],
                label: AnswerMatch1.TLabel | None = None
        ) -> Self:
            """Converts answer graph to ground-truth."""
            label = (AnswerMatch1.check_label(
                label) if label is not None else AnswerMatch1.YES)
            return cls(((u, v), label) for u, v in g.edges)

        def to_graph(self) -> Graph[Question.Answer]:
            """Converts ground-truth to answer graph."""
            return self._to_graph(self.items())

        @classmethod
        def _to_graph(
                cls,
                entries: Iterable[tuple[TInput, BooleanClassification.TLabel]]
        ) -> Graph[Question.Answer]:
            def it_edges() -> Iterator[
                    tuple[Question.Answer, Question.Answer]]:
                for (left, right), label in entries:
                    if (BooleanClassification.as_label(label)
                            == QuestionMatch1.YES):
                        yield left, right

            def it_nodes() -> Iterator[Question.Answer]:
                for (left, right), _ in entries:
                    assert left.parent is not None
                    assert right.parent is not None
                    yield from left.parent
                    yield from right.parent
            return Graph[Question.Answer].of_edges(it_edges(), it_nodes())

        def to_pydot(
                self,
                reduce: bool = True
        ) -> Any:
            """Converts ground-truth to PyDot graph."""
            if not reduce:
                return self.to_graph().to_pydot()
            else:
                ###
                # Because the original graph is not a DAG we first condense
                # it into clusters then compute the transitive reduction
                # over the condensed graph.  Later we re-clustering the
                # resulting graph by references to the same questions.
                ###
                import pydot
                g = self.to_graph().to_nx_digraph()
                h = networkx.condensation(g)
                r = networkx.DiGraph()
                r.add_nodes_from(h.nodes)
                r.add_edges_from(h.edges)
                r = networkx.transitive_reduction(h)
                tr = {i: list(t['members']) for i, t in h.nodes.data()}
                dot = pydot.Dot(
                    graph_type='digraph',
                    compound='true',
                    rankdir='LR')
                cluster_by_obj = {}
                for cluster in self._to_pydot_clusterize_by_question(r, tr):
                    label = ', '.join(sorted([
                        type(q).__name__[0] + q.label for q in cluster]))
                    tooltip = '\n\n'.join(q.to_text() for q in cluster)
                    cl = pydot.Cluster(label, label=label, tooltip=tooltip)
                    dot.add_subgraph(cl)  # type: ignore
                    for q in cluster:
                        cluster_by_obj[q] = cl
                        for a in q:
                            cluster_by_obj[a] = cl
                for i, vs in tr.items():
                    for a in vs:
                        cluster_by_obj[a].add_node(pydot.Node(
                            i, shape='none', margin=0,  # pyright: ignore
                            label=self._to_pydot_mk_label(vs)))
                for u, v in r.edges:
                    cl = cluster_by_obj[tr[u][0]]
                    assert cl == cluster_by_obj[tr[v][0]]
                    cl.add_edge(pydot.Edge(u, v, arrowsize=.75))
                return dot

        @classmethod
        def _to_pydot_clusterize_by_question(
                cls,
                r: networkx.DiGraph,
                tr: dict[int, list[Question.Answer]]
        ) -> Any:
            g = networkx.Graph()
            for conn in networkx.connected_components(r.to_undirected()):
                nodes = [(a.parent if hasattr(a, 'parent') else a)
                         for a in itertools.chain(*map(
                                 tr.__getitem__, conn))]
                assert nodes is not None
                g.add_nodes_from(nodes)
                if len(nodes) > 1:
                    g.add_edges_from(itertools.pairwise(nodes))
            return list(networkx.connected_components(g))

        @classmethod
        def _to_pydot_mk_label(cls, vs: list[Question.Answer]) -> str:
            f = cls._to_pydot_mk_label_typeset

            def it() -> Iterator[str]:
                yield '<'
                yield '<TABLE border="0" cellborder="1" cellspacing="0">'
                for a in vs:
                    assert a.parent is not None
                    yield '<TR align="left">'
                    ###
                    # TODO: Add href!
                    ###
                    tooltip = html.escape(a.parent.to_text(sep=' '))
                    path = a.parent.metadata.get('path')
                    href = f' href="{path}"' if path else ''
                    yield f'<TD align="left" tooltip="{tooltip}"{href}>'
                    yield f(a)
                    yield '</TD></TR>'
                yield '</TABLE>'
                yield '>'
            return ''.join(it())

        @classmethod
        def _to_pydot_mk_label_typeset(cls, a: Question.Answer) -> str:
            assert a.parent is not None
            label, text, question = (
                type(a.parent).__name__[0] + a.full_label,
                cls._to_pydot_mk_label_wrap(a.to_text(label=False)),
                cls._to_pydot_mk_label_wrap(
                    a.parent.to_text(label=False, children=False)))

            def it() -> Iterator[str]:
                yield f'<FONT POINT-SIZE="9">{label}</FONT><BR align="left"/>'
                yield f'<B>{text}</B>'
                yield f'<FONT color="gray">{question}</FONT>'
            return ''.join(it())

        @classmethod
        def _to_pydot_mk_label_wrap(cls, text: str) -> str:
            import textwrap
            import html
            br = r'<BR align="left"/>'
            lines = textwrap.wrap(text, width=30)
            escaped_lines = [html.escape(line) for line in lines]
            return br.join(escaped_lines) + br

    @dataclasses.dataclass(kw_only=True)
    class Results(BooleanClassification.Results):
        """Answer pair match results."""

        #: Left answer.
        left: Question.Answer

        #: Right answer.
        right: Question.Answer

        #: Whether question match test is enabled.
        question_match_test: bool

        #: Question match test results.
        question_match: QuestionMatch1.Results | None = None

        @classmethod
        @override
        def _of_kwargs(cls, **kwargs: Any) -> Self:
            question_match = kwargs.pop('question_match')
            left_parent = Question.of_dict(kwargs.pop('left_question'))
            left = left_parent._item_class.of_dict(  # type: ignore
                kwargs.pop('left_answer')).copy(parent=left_parent)
            right_parent = Question.of_dict(kwargs.pop('right_question'))
            right = right_parent._item_class.of_dict(  # type: ignore
                kwargs.pop('right_answer')).copy(parent=right_parent)
            return super()._of_kwargs(
                left=left,
                right=right,
                question_match=(QuestionMatch1.Results.of_dict(
                    question_match) if question_match else None),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            assert self.left.question is not None
            assert self.right.question is not None
            t['left_question'] = self.left.question.to_dict()
            t['left_answer'] = self.left.to_dict()
            t['right_question'] = self.right.question.to_dict()
            t['right_answer'] = self.right.to_dict()
            t['question_match_test'] = self.question_match_test
            t['question_match'] = (
                self.question_match.to_dict()
                if self.question_match is not None else None)
            return t

        @override
        def digest(self) -> str:
            assert self.left.question is not None
            assert self.right.question is not None
            return self._hexdigest(
                super().digest(),
                self.left.question.to_json(),
                self.left.to_json(),
                self.right.question.to_json(),
                self.right.to_json(),
                self.question_match_test)

        @override
        def to_ground_truth(self) -> AnswerMatch1.GroundTruth:
            return self.task_class.GroundTruth(  # type: ignore
                (((self.left, self.right), self.output),))

        @override
        def _dump(self) -> Iterator[str]:
            from .question_yes_no import QuestionYesNo1
            yield from QuestionYesNo1.Results._dump_static(
                (self.left, self.right), *self._dump_test_helper())

        def _dump_test_helper(self) -> Iterator[
                tuple[str, str | None, str | None, str | None]]:
            if self.question_match:
                yield from self.question_match._dump_test_helper()
            yield (self.task_name, self.output, self.error, self.true_label)

    # Question match task constructor.
    question_match_task_constr: Callable[..., QuestionMatch1] | None

    def __init__(
            self,
            input: TInput,
            question_match_test: Callable[..., QuestionMatch1] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(input, **kwargs)
        if not question_match_test:
            self.question_match_task_constr = None
        elif callable(question_match_test):
            self.question_match_task_constr = question_match_test
        else:
            raise ValueError(
                f'bad question match test: {question_match_test}')

    @override
    def _generate_llm_input(self) -> str:
        left, right = self.input
        assert left.question is not None
        assert right.question is not None
        fmt = functools.partial(Question.to_text, labels=False, sep=' ')
        return self.prompt_template.format(
            left_question=fmt(left.question),
            left_answer=left.text,
            right_question=fmt(right.question),
            right_answer=right.text,
            examples=[self._generate_llm_input_format_example(ex, fmt)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: tuple[TInput, BooleanClassification.Label],
            fmt: Callable[[Question], str]
    ) -> dict[str, str]:
        (left, right), label = example
        assert left.question is not None
        assert right.question is not None
        return {
            'left_question': fmt(left.question),
            'left_answer': left.text,
            'right_question': fmt(right.question),
            'right_answer': right.text,
            'label': label}

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        return super()._make_results(
            left=self.input[0],
            right=self.input[1],
            question_match_test=self.question_match_task_constr is not None,
            **kwargs)

    @override
    def _run(self, results: Any) -> Results:
        assert isinstance(results, AnswerMatch1.Results)
        left, right = self.input
        try:
            if self.question_match_task_constr:
                question_match = self.question_match_task_constr(
                    (left.question, right.question)).run()
                assert isinstance(question_match, QuestionMatch1.Results)
                results.question_match = question_match
                if question_match.error:
                    raise self.Error(
                        question_match.error,
                        results=results)  # pyright: ignore
                if question_match.output != self.YES:
                    results.output = self.NO
                    return results  # question mismatch
        except self.Error as err:
            _logger.error(err)
            results.error = str(err)
            raise err from None
        return super()._run(results)  # type: ignore


class AnswerMatch(
        BulkClassification[TInput],
        task_name='answer-match',
        subtask_class=AnswerMatch1):
    """Answer match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=AnswerMatch1.Results):
        pass
