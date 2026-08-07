# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import functools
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
from .question_theme import QuestionTheme1
from .question_yes_no import QuestionYesNo1

TInput: TypeAlias = frozenset[Question]

_logger: Final[logging.Logger] = logging.getLogger(__name__)


class QuestionMatch1(
        BooleanClassification[TInput],
        task_name='question-match1'):
    """Question match."""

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
                return '\n'.join(q.to_text(sep=' ') for q in sorted(input))
            else:
                return ', '.join(q.full_label for q in sorted(input))

        _csv_input_slice = slice(0, 2)
        _csv_label_slice = slice(2, 3)
        _csv_header = ('left', 'right', 'label')

        @classmethod
        @override
        def _csv_write_input(
                cls,
                input: frozenset[Question]
        ) -> Iterator[Sequence[str]]:
            left, right, *_ = sorted(input)
            yield left.full_label, right.full_label

        def __init__(
                self,
                entries: Iterable[tuple[
                    TInput | Iterable[Question],
                    BooleanClassification.TLabel]]
        ) -> None:
            def it() -> Iterator[tuple[TInput, QuestionMatch1.Label]]:
                for input, label in entries:
                    yield (frozenset(map(Question.check, input)),  # type: ignore
                           QuestionMatch1.check_label(label))
            super().__init__(it())
            ###
            # IMPORTANT: We must compute the transitive closure over the
            # undirected graph.
            ###
            g = networkx.transitive_closure(self.to_graph().to_nx_graph())
            self.extend(
                (frozenset((u, v)), QuestionMatch1.YES) for u, v in g.edges)

        def to_graph(self) -> Graph[Question]:
            """Converts ground-truth to question graph."""
            return self._to_graph(self.items())

        @classmethod
        def _to_graph(
                cls,
                entries: Iterable[tuple[TInput, BooleanClassification.TLabel]]
        ) -> Graph[Question]:
            def it() -> Iterator[tuple[Question, Question]]:
                for input, label in entries:
                    if (BooleanClassification.check_label(label)
                            == QuestionMatch1.YES):
                        src, *rest = sorted(input, key=lambda x: x.label)
                        for tgt in rest:
                            yield src, tgt
            return Graph[Question].of_edges(it())

        def to_pydot(self, reduce: bool = True) -> Any:  # pragma: no cover
            """Converts ground-truth to PyDot graph."""
            if not reduce:
                return self.to_graph().transitive_reduction().to_pydot()
            else:
                import pydot
                dot = pydot.Dot(
                    graph_type='graph',
                    rankdir='LR')
                g = self.to_graph().transitive_reduction().to_nx_graph()
                cluster_by_question = {}
                for cluster in networkx.connected_components(g):
                    label = ', '.join(sorted([
                        type(q).__name__[0] + q.label for q in cluster]))
                    tooltip = '\n\n'.join(q.to_text() for q in cluster)
                    cl = pydot.Cluster(label, label=label, tooltip=tooltip)
                    dot.add_subgraph(cl)  # type: ignore
                    for q in cluster:
                        cluster_by_question[q] = cl
                for u in g.nodes:
                    cluster_by_question[u].add_node(pydot.Node(
                        u.digest(), shape='none', margin=0,
                        label=self._to_pydot_mk_label(u),
                        tooltip=u.to_text()))
                for u, v in g.edges:
                    cl = cluster_by_question[u]
                    assert cl == cluster_by_question[v]
                    cl.add_edge(pydot.Edge(u.digest(), v.digest()))
                return dot

        @classmethod
        def _to_pydot_mk_label(cls, q: Question) -> str:
            w = cls._to_pydot_mk_label_wrap
            br = '<BR align="left"/>'

            def it() -> Iterator[str]:
                yield '<'
                yield '<TABLE border="0" cellborder="1" cellspacing="0">'
                yield '<TR align="left">'
                path = q.metadata.get('path')
                href = f' href="{path}"' if path else ''
                yield f'<TD align="left"{href}>'
                # label
                yield '<FONT POINT-SIZE="10">'
                yield type(q).__name__[0] + q.full_label
                yield '</FONT>'
                yield br
                # text
                yield f'<B>{w(q.to_text(label=False, children=False))}</B>'
                yield '</TD></TR>'
                # children
                yield '<TR align="left"><TD align="left">'
                yield '<TABLE border="0" cellborder="0" cellspacing="0">'
                for a in q:
                    yield '<TR align="left">'
                    yield f'<TD valign="top" align="right">({a.label})</TD>'
                    yield f'<TD valign="top" align="left">{w(a.text)}</TD>'
                    yield '</TR>'
                yield '</TABLE></TD></TR>'
                yield '</TABLE>'
                yield '>'
            return ''.join(it())

        @classmethod
        def _to_pydot_mk_label_wrap(cls, text: str) -> str:
            import textwrap
            br = r'<BR align="left"/>'
            return (textwrap.fill(text, width=30).replace('\n', br) + br)

    @dataclasses.dataclass(kw_only=True)
    class Results(BooleanClassification.Results):
        """Question pair match results."""

        #: Left question.
        left: Question

        #: Right question.
        right: Question

        #: Whether theme test is enabled.
        theme_test: bool

        #: Left question theme test results.
        theme_left: QuestionTheme1.Results | None = None

        #: Right question theme test results.
        theme_right: QuestionTheme1.Results | None = None

        #: Whether yes-no test is enabled.
        yes_no_test: bool

        #: Left question yes/no test results.
        yes_no_left: QuestionYesNo1.Results | None = None

        #: Right question yes/no test results.
        yes_no_right: QuestionYesNo1.Results | None = None

        @classmethod
        @override
        def _of_kwargs(cls, **kwargs: Any) -> Self:
            theme_left = kwargs.pop('theme_left')
            theme_right = kwargs.pop('theme_right')
            yes_no_left = kwargs.pop('yes_no_left')
            yes_no_right = kwargs.pop('yes_no_right')
            return super()._of_kwargs(
                left=Question.of_dict(kwargs.pop('left')),
                right=Question.of_dict(kwargs.pop('right')),
                theme_test=kwargs.pop('theme_test'),
                theme_left=(QuestionTheme1.Results.of_dict(
                    theme_left) if theme_left else None),
                theme_right=(QuestionTheme1.Results.of_dict(
                    theme_right) if theme_right else None),
                yes_no_test=kwargs.pop('yes_no_test'),
                yes_no_left=(QuestionYesNo1.Results.of_dict(
                    yes_no_left) if yes_no_left else None),
                yes_no_right=(QuestionYesNo1.Results.of_dict(
                    yes_no_right) if yes_no_right else None),
                **kwargs)

        @override
        def to_dict(self) -> dict[str, Any]:
            t = super().to_dict()
            t['left'] = self.left.to_dict()
            t['right'] = self.right.to_dict()
            t['theme_test'] = self.theme_test
            t['theme_left'] = (
                self.theme_left.to_dict()
                if self.theme_left is not None else None)
            t['theme_right'] = (
                self.theme_right.to_dict()
                if self.theme_right is not None else None)
            t['yes_no_test'] = self.yes_no_test
            t['yes_no_left'] = (
                self.yes_no_left.to_dict()
                if self.yes_no_left is not None else None)
            t['yes_no_right'] = (
                self.yes_no_right.to_dict()
                if self.yes_no_right is not None else None)
            return t

        @override
        def digest(self) -> str:
            return self._hexdigest(
                super().digest(),
                self.left.to_json(),
                self.right.to_json(),
                self.theme_test,
                self.yes_no_test)

        @override
        def to_ground_truth(self) -> QuestionMatch1.GroundTruth:
            return self.task_class.GroundTruth(  # type: ignore
                (((self.left, self.right), self.output),))

        @override
        def _dump(self) -> Iterator[str]:
            yield from QuestionYesNo1.Results._dump_static(
                (self.left, self.right), *self._dump_test_helper())

        def _dump_test_helper(self) -> Iterator[
                tuple[str, str | None, str | None, str | None]]:
            left = f' ({self.left.full_label})'
            right = f' ({self.right.full_label})'
            if self.theme_left:
                yield (self.theme_left.task_name + left,
                       self.theme_left.output,
                       self.theme_left.error,
                       self.theme_left.true_label)
            if self.theme_right:
                yield (self.theme_right.task_name + right,
                       self.theme_right.output,
                       self.theme_right.error,
                       self.theme_right.true_label)
            if self.yes_no_left:
                yield (self.yes_no_left.task_name + left,
                       self.yes_no_left.output,
                       self.yes_no_left.error,
                       self.yes_no_left.true_label)
            if self.yes_no_right:
                yield (self.yes_no_right.task_name + right,
                       self.yes_no_right.output,
                       self.yes_no_right.error,
                       self.yes_no_right.true_label)
            yield (self.task_name, self.output, self.error, self.true_label)

    # Theme task constructor.
    theme_task_constr: Callable[..., QuestionTheme1] | None

    # Yes/no task constructor.
    yes_no_task_constr: Callable[..., QuestionYesNo1] | None

    def __init__(
            self,
            input: TInput,
            theme_test: Callable[..., QuestionTheme1] | None = None,
            yes_no_test: Callable[..., QuestionYesNo1] | None = None,
            **kwargs: Any
    ) -> None:
        super().__init__(frozenset(input), **kwargs)
        if not theme_test:
            self.theme_task_constr = None
        elif callable(theme_test):
            self.theme_task_constr = theme_test
        else:
            raise ValueError(f'bad theme test: {theme_test}')
        if yes_no_test is None:
            self.yes_no_task_constr = None
        elif callable(yes_no_test):
            self.yes_no_task_constr = yes_no_test
        else:
            raise ValueError(f'bad yes-no test: {yes_no_test}')

    @property
    def left(self) -> Question:
        """The first input question."""
        return self.unpack()[0]

    @property
    def right(self) -> Question:
        """The second input question."""
        return self.unpack()[1]

    def unpack(self) -> tuple[Question, Question]:
        """Unpacks the first and second input questions."""
        assert self.input
        if len(self.input) >= 2:
            left, right, *_ = sorted(self.input)
            return left, right
        else:
            ###
            # FIXME: This should not be possible!
            ###
            left = next(iter(self.input))
            _logger.warning(
                'left and right are the same: %s', left.full_label)
            return left, left

    @override
    def _generate_llm_input(self) -> str:
        fmt = functools.partial(Question.to_text, labels=False, sep=' ')
        left, right = self.unpack()
        return self.prompt_template.format(
            left=fmt(left),
            right=fmt(right),
            examples=[self._generate_llm_input_format_example(ex, fmt)
                      for ex in self.examples])

    def _generate_llm_input_format_example(
            self,
            example: tuple[TInput, BooleanClassification.Label],
            fmt: Callable[[Question], str]
    ) -> dict[str, str]:
        input, label = example
        left, right = sorted(input)
        return {'left': fmt(left),
                'right': fmt(right),
                'label': self._label_to_text(label).upper()}

    @override
    def _make_results(self, **kwargs: Any) -> BooleanClassification.Results:
        left, right = self.unpack()
        return super()._make_results(
            left=left,
            right=right,
            theme_test=self.theme_task_constr is not None,
            yes_no_test=self.yes_no_task_constr is not None,
            **kwargs)

    @override
    def _run(self, results: Any) -> Results:
        assert isinstance(results, QuestionMatch1.Results)
        left, right = self.unpack()
        try:
            if self.theme_task_constr:
                theme_left = self.theme_task_constr(left).run()
                assert isinstance(theme_left, QuestionTheme1.Results)
                results.theme_left = theme_left
                if theme_left.error:
                    raise self.Error(
                        theme_left.error, results=results)  # pyright: ignore
                theme_right = self.theme_task_constr(right).run()
                assert isinstance(theme_right, QuestionTheme1.Results)
                results.theme_right = theme_right
                if theme_right.error:
                    raise self.Error(
                        theme_right.error, results=results)  # pyright: ignore
                if theme_left.output != theme_right.output:
                    results.output = self.NO
                    return results  # theme mismatch
            if self.yes_no_task_constr:
                yes_no_left = self.yes_no_task_constr(left).run()
                assert isinstance(yes_no_left, QuestionYesNo1.Results)
                results.yes_no_left = yes_no_left
                if yes_no_left.error:
                    raise self.Error(
                        yes_no_left.error, results=results)  # pyright: ignore
                yes_no_right = self.yes_no_task_constr(right).run()
                assert isinstance(yes_no_right, QuestionYesNo1.Results)
                results.yes_no_right = yes_no_right
                if yes_no_right.error:
                    raise self.Error(
                        yes_no_right.error, results=results)  # pyright: ignore
                if yes_no_left.output != yes_no_right.output:
                    results.output = self.NO
                    return results  # yes/no mismatch
        except self.Error as err:
            _logger.error(err)
            results.error = str(err)
            raise err from None
        return super()._run(results)  # type: ignore


class QuestionMatch(
        BulkClassification[TInput],
        task_name='question-match',
        subtask_class=QuestionMatch1):
    """Question match (bulk)."""

    @dataclasses.dataclass(kw_only=True)
    class Results(
            BulkClassification.Results,
            subtask_results_class=QuestionMatch1.Results):
        pass
