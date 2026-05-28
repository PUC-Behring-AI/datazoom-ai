# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import functools
import importlib
import itertools
import logging
import pathlib
import re

import pandas

from ..model import Itemization, Question, Variable
from ..task import AnswerPairMatch as APM
from ..task import AnswerPairMatch1 as APM1
from ..task import QuestionPairMatch as QPM
from ..task import QuestionPairMatch1 as QPM1
from ..task import QuestionTheme as QT
from ..task import QuestionTheme1 as QT1
from ..task import QuestionYesNo as QYN
from ..task import QuestionYesNo1 as QYN1
from ..task import QuestionYesNoStrict as QYNS
from ..task import QuestionYesNoStrict1 as QYNS1
from ..typing import (
    Any,
    Callable,
    cast,
    ClassVar,
    Final,
    Iterable,
    Iterator,
    override,
    Self,
    Set,
    TypeVar,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


T = TypeVar('T')

with importlib.resources.path('dzai.census_br') as dir:  # pyright: ignore
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'
    _DATA_DIR_GOLD: Final[pathlib.Path] = _DATA_DIR / 'gold'


@dataclasses.dataclass
class CensusBR:
    """The Census BR dataset."""

    #: Singleton instance.
    _instance: ClassVar[CensusBR | None] = None

    #: Flag that indicates whether singleton instance was initialized.
    _instance_init_called: ClassVar[bool] = False

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        assert cls._instance is not None
        return cast(Self, cls._instance)

    #: All questions.
    questions: Set[Question]

    #: Questions by label.
    questions_by_label: dict[str, Question]

    #: Questions by year.
    questions_by_year: dict[int, Set[Question]]

    #: All answers.
    answers: Set[Question.Answer]

    #: Answers by label.
    answers_by_label: dict[str, Question.Answer]

    #: Answers by year.
    answers_by_year: dict[int, Set[Question.Answer]]

    #: All variables.
    variables: Set[Variable]

    #: Variables by label.
    variables_by_label: dict[str, Variable]

    #: Variables by year.
    variables_by_year: dict[int, Set[Variable]]

    _re_split_label: ClassVar[re.Pattern] = re.compile(r'^(\d+)\.(.*)')

    def __init__(self) -> None:
        if self._instance_init_called:
            return              # nothing to do
        self.questions = set()
        self.questions_by_label = {}
        self.questions_by_year = collections.defaultdict(set)
        self.answers = set()
        self.answers_by_label = {}
        self.answers_by_year = collections.defaultdict(set)
        self.variables = set()
        self.variables_by_label = {}
        self.variables_by_year = collections.defaultdict(set)
        num_qs, num_as, num_vs = 0, 0, 0
        for obj in Itemization.of_markdown_dir(_DATA_DIR):
            if isinstance(obj, Question):
                self.questions.add(obj)  # type: ignore
                self.questions_by_label[obj.label] = obj
                num_qs += 1
                for answer in obj.answers:
                    self.answers.add(answer)
                    self.answers_by_label[
                        f'{obj.label}({answer.label})'] = answer
                    num_as += 1
            elif isinstance(obj, Variable):
                self.variables.add(obj)  # type: ignore
                self.variables_by_label[obj.label] = obj
                num_vs += 1
            else:
                _logger.warn(
                    'unexpected itemization type: %s', type(obj))
                continue
            m = self._re_split_label.match(obj.label)
            if m is None:
                _logger.warn('cannot determine year of %s', obj)
                continue
            year = int(m.group(1))
            obj.metadata['year'] = int(year)
            if isinstance(obj, Question):
                self.questions_by_year[year].add(obj)  # type: ignore
                for answer in obj.answers:
                    self.answers_by_year[year].add(answer)  # type: ignore
            elif isinstance(obj, Variable):
                self.variables_by_year[year].add(obj)  # type: ignore
            else:
                raise RuntimeError('should not get here')
        _logger.debug(
            'loaded %d questions, %d answers, %d variables from %s',
            num_qs, num_as, num_vs, _DATA_DIR)
        type(self)._instance_init_called = True

    def __str__(self) -> str:
        f: Callable[[float], str] = (lambda x: f'{x:.1f}')

        def it() -> Iterator[str]:
            stats, count, mean = self.to_summary_dataframes()
            yield stats.to_string(index=False, float_format=f)
            yield ''
            yield count.to_string(float_format=f)
            yield ''
            yield mean.to_string(float_format=f)
        return '\n'.join(it())

    def to_summary_dataframes(
            self
    ) -> tuple[pandas.DataFrame, pandas.DataFrame, pandas.DataFrame]:
        """Census BR summary dataframes."""
        def it() -> Iterator[dict[str, int | float]]:
            for year in self.questions_by_year:
                qs = self.questions_by_year[year]
                vs = self.variables_by_year[year]
                num_qs = len(qs)
                num_vs = len(vs)
                num_as = sum(len(q.items) for q in qs)
                num_ws = sum(len(v.items) for v in vs)
                yield {
                    'year': year,
                    'questions': num_qs,
                    'answers': num_as,
                    'answers/question': num_as/num_qs,
                    'variables': num_vs,
                    'values': num_ws,
                    'values/variable': (num_ws/num_vs
                                        if num_vs > 0 else float('nan'))}
        df = pandas.DataFrame(list(it()))
        df_sum = df[[
            'questions', 'answers',
            'variables', 'values']].sum().to_frame(name='sum')
        df_mean = df[[
            'questions', 'answers', 'answers/question',
            'variables', 'values', 'values/variable']].mean().to_frame(
                name='mean')
        return df, df_sum, df_mean

    def to_markdown(self) -> str:
        def it() -> Iterator[str]:
            stats, count, mean = self.to_summary_dataframes()
            yield stats.to_markdown(
                index=False,
                floatfmt=('.0f', '.0f', '.0f', '.1f', '.0f', '.0f', '.1f'))
            yield ''
            yield count.to_markdown()
            yield ''
            yield mean.to_markdown(floatfmt=(None, '.1f'))
        return '\n'.join(it())

    def _repr_markdown_(self) -> str:
        return self.to_markdown()

    def Q(self, label: str) -> Question:
        """The question with the given label."""
        return self.questions_by_label[label]

    def Qs(self, *labels: str) -> Iterator[Question]:
        """The questions with the given labels."""
        return map(self.Q, labels)

    def A(self, label: str) -> Question.Answer:
        """The answer with the given label."""
        return self.answers_by_label[label]

    def As(self, *labels: str) -> Iterator[Question.Answer]:
        """The answers with the given labels."""
        return map(self.A, labels)

    @functools.cached_property
    def Q1970(self) -> Set[Question]:
        """The 1970 questions."""
        return set(self.questions_by_year[1970])

    @functools.cached_property
    def Q1980(self) -> Set[Question]:
        """The 1980 questions."""
        return set(self.questions_by_year[1980])

    @functools.cached_property
    def Q1991(self) -> Set[Question]:
        """The 1991 questions."""
        return set(self.questions_by_year[1991])

    @functools.cached_property
    def Q2000(self) -> Set[Question]:
        """The 2000 questions."""
        return set(self.questions_by_year[2000])

    @functools.cached_property
    def Q2010(self) -> Set[Question]:
        """The 2010 questions."""
        return set(self.questions_by_year[2010])

    @functools.cached_property
    def Q2022(self) -> Set[Question]:
        """The 2022 questions."""
        return set(self.questions_by_year[2022])

    def V(self, label: str) -> Variable:
        """The variable with the given label."""
        return self.variables_by_label[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:
        """The variables with the given labels."""
        return map(self.V, labels)

    @functools.cached_property
    def V1970(self) -> Set[Variable]:
        """The 1970 variables."""
        return set(self.variables_by_year[1970])

    @functools.cached_property
    def V1980(self) -> Set[Variable]:
        """The 1980 variables."""
        return set(self.variables_by_year[1980])

    @functools.cached_property
    def V1991(self) -> Set[Variable]:
        """The 1991 variables."""
        return set(self.variables_by_year[1991])

    @functools.cached_property
    def V2000(self) -> Set[Variable]:
        """The 2000 variables."""
        return set(self.variables_by_year[2000])

    @functools.cached_property
    def V2010(self) -> Set[Variable]:
        """The 2010 variables."""
        return set(self.variables_by_year[2010])

    @functools.cached_property
    def V2022(self) -> Set[Variable]:
        """The 2022 variables."""
        return set(self.variables_by_year[2022])

    class AnswerPairMatch1(
            APM1,
            task_name='census-br:answer-pair-match1'):
        """Census BR: Answer similarity. """

        class GroundTruth(APM1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> CensusBR.AnswerPairMatch1.GroundTruth:
                import csv
                seen = set()
                census = CensusBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            CensusBR.AnswerPairMatch1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            if t['left'] != '*' and t['right'] != '*':
                                pair = cls._get_ground_truth_pair_class()(
                                    (census.A(t['left']),
                                     census.A(t['right'])),
                                    APM1.Label(t['label']))
                                if pair in seen:
                                    _logger.warn(
                                        f'duplicated entry in {path}: {t}')
                                else:
                                    yield pair
                                    seen.add(pair)
                    return cls(it()).symmetric()  # type: ignore

        @classmethod
        def common_sense_ground_truth(
                cls,
                fallback_label: APM1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> CensusBR.AnswerPairMatch1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'answer-pair-match-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: CensusBR.AnswerPairMatch1.GroundTruth,
                fallback_label: APM1.TLabel,
                fallback_years: Iterable[int]
        ) -> CensusBR.AnswerPairMatch1.GroundTruth:
            def it() -> Iterator[
                    CensusBR.AnswerPairMatch1.GroundTruthPair]:
                census = CensusBR()
                for x, y in itertools.combinations([
                        census.answers_by_year[y]
                        for y in fallback_years], 2):
                    for pair in itertools.product(x, y):
                        yield gt._get_ground_truth_pair_class()(
                            pair, gt.get(pair, QPM1.Label(
                                fallback_label)))
                yield from gt.pairs()
            return type(gt)(it())

    class AnswerPairMatch(
            APM,
            task_name='census-br:answer-pair-match'):
        """Census BR: Answer similarity (bulk)."""
        @classmethod
        @override
        def _get_subtask_class(cls) -> type[APM1]:
            return CensusBR.AnswerPairMatch1

    class QuestionPairMatch1(
            QPM1,
            task_name='census-br:question-pair-match1'):
        """Census BR: Question similarity."""

        class GroundTruth(QPM1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> CensusBR.QuestionPairMatch1.GroundTruth:
                import csv
                seen = set()
                census = CensusBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            CensusBR.QuestionPairMatch1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            if t['left'] != '*' and t['right'] != '*':
                                pair = cls._get_ground_truth_pair_class()(
                                    (census.Q(t['left']),
                                     census.Q(t['right'])),
                                    QPM1.Label(t['label']))
                                if pair in seen:
                                    _logger.warn(
                                        f'duplicated entry in {path}: {t}')
                                else:
                                    yield pair
                                    seen.add(pair)
                    return cls(it()).symmetric()  # type: ignore

        @classmethod
        def common_sense_ground_truth(
                cls,
                fallback_label: QPM1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022
                )
        ) -> CensusBR.QuestionPairMatch1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'question-pair-match-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: CensusBR.QuestionPairMatch1.GroundTruth,
                fallback_label: QPM1.TLabel,
                fallback_years: Iterable[int]
        ) -> CensusBR.QuestionPairMatch1.GroundTruth:
            def it() -> Iterator[
                    CensusBR.QuestionPairMatch1.GroundTruthPair]:
                census = CensusBR()
                for x, y in itertools.combinations([
                        census.questions_by_year[y]
                        for y in fallback_years], 2):
                    for pair in itertools.product(x, y):
                        yield gt._get_ground_truth_pair_class()(
                            pair, gt.get(pair, QPM1.Label(
                                fallback_label)))
                yield from gt.pairs()
            return type(gt)(it())

    class QuestionPairMatch(
            QPM,
            task_name='census-br:question-pair-match'):
        """Census BR: Question similarity (bulk)."""
        @classmethod
        @override
        def _get_subtask_class(cls) -> type[QPM1]:
            return CensusBR.QuestionPairMatch1

    class PairwiseQuestionMatch(
            QuestionPairMatch,
            task_name='census-br:pairwise-question-match'):
        """Census BR: Question similarity (collection, bulk)."""

    class QuestionTheme1(
            QT1,
            task_name='census-br:question-theme-1'):
        """Census BR: Theme test."""

        class GroundTruth(QT1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> CensusBR.QuestionTheme1.GroundTruth:
                import csv
                seen = set()
                census = CensusBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            CensusBR.QuestionTheme1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                census.Q(t['question']),
                                QT1.Label(t['label']))
                            if pair in seen:
                                _logger.warn(
                                    f'duplicated entry in {path}: {t}')
                            else:
                                yield pair
                                seen.add(pair)
                    return cls(it())  # type: ignore

        @classmethod
        def common_sense_ground_truth(
                cls,
                fallback_label: QT1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> CensusBR.QuestionTheme1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'question-theme-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: CensusBR.QuestionTheme1.GroundTruth,
                fallback_label: QT1.TLabel,
                fallback_years: Iterable[int]
        ) -> CensusBR.QuestionTheme1.GroundTruth:
            def it() -> Iterator[
                    CensusBR.QuestionTheme1.GroundTruthPair]:
                census = CensusBR()
                questions_it = itertools.chain(
                    *(census.questions_by_year[y] for y in fallback_years))
                for question in questions_it:
                    if question not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            question, QT1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class QuestionTheme(
            QT,
            task_name='census-br:question-theme'):
        """Census BR: Theme test (bulk)."""
        @classmethod
        @override
        def _get_subtask_class(cls) -> type[QT1]:
            return CensusBR.QuestionTheme1

    class QuestionThemeMoreThemes1(
            QT1,
            task_name='census-br:question-theme-more-themes1'):
        """Census BR: Theme test (more themes)."""

        class GroundTruth(QT1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> CensusBR.QuestionThemeMoreThemes1.GroundTruth:
                import csv
                seen = set()
                census = CensusBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            CensusBR.QuestionThemeMoreThemes1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                census.Q(t['question']),
                                QT1.Label(t['label']))
                            if pair in seen:
                                _logger.warn(
                                    f'duplicated entry in {path}: {t}')
                            else:
                                yield pair
                                seen.add(pair)
                    return cls(it())  # type: ignore

        @classmethod
        def common_sense_ground_truth(
                cls,
                fallback_label: QT1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (2010, 2022)
        ) -> CensusBR.QuestionThemeMoreThemes1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'question-theme-common-sense-more-themes.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: CensusBR.QuestionThemeMoreThemes1.GroundTruth,
                fallback_label: QT1.TLabel,
                fallback_years: Iterable[int]
        ) -> CensusBR.QuestionThemeMoreThemes1.GroundTruth:
            def it() -> Iterator[
                    CensusBR.QuestionThemeMoreThemes1.GroundTruthPair]:
                census = CensusBR()
                questions_it = itertools.chain(
                    *(census.questions_by_year[y] for y in fallback_years))
                for question in questions_it:
                    if question not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            question, QT1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class QuestionThemeMoreThemes(
            QT,
            task_name='census-br:question-theme-more-themes'):
        """Census BR: Theme test (more themes, bulk)."""
        @classmethod
        @override
        def _get_subtask_class(cls) -> type[QT1]:
            return CensusBR.QuestionThemeMoreThemes1

    class QuestionYesNo1(
            QYN1,
            task_name='census-br:question-yes-no1'):
        """Census BR: Yes/no test."""

        class GroundTruth(QYN1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> CensusBR.QuestionYesNo1.GroundTruth:
                import csv
                seen = set()
                census = CensusBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            CensusBR.QuestionYesNo1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                census.Q(t['question']),
                                QYN1.Label(t['label']))
                            if pair in seen:
                                _logger.warn(
                                    f'duplicated entry in {path}: {t}')
                            else:
                                yield pair
                                seen.add(pair)
                    return cls(it())  # type: ignore

        @classmethod
        def common_sense_ground_truth(
                cls,
                fallback_label: QYN1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> CensusBR.QuestionYesNo1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'question-yes-no-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: CensusBR.QuestionYesNo1.GroundTruth,
                fallback_label: QYN1.TLabel,
                fallback_years: Iterable[int]
        ) -> CensusBR.QuestionYesNo1.GroundTruth:
            def it() -> Iterator[
                    CensusBR.QuestionYesNo1.GroundTruthPair]:
                census = CensusBR()
                questions_it = itertools.chain(
                    *(census.questions_by_year[y] for y in fallback_years))
                for question in questions_it:
                    if question not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            question, QYN1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class QuestionYesNo(
            QYN,
            task_name='census-br:question-yes-no'):
        """Census BR: Yes/no test (bulk)."""
        @classmethod
        @override
        def _get_subtask_class(cls) -> type[QYN1]:
            return CensusBR.QuestionYesNo1

    class QuestionYesNoStrict1(
            QYNS1,
            task_name='census-br:question-yes-no-strict1'):
        """Census BR: Strict yes/no test."""

        class GroundTruth(QYNS1.GroundTruth):
            """Census BR single question yes/no strict ground-truth mapping."""

            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> CensusBR.QuestionYesNoStrict1.GroundTruth:
                import csv
                seen = set()
                census = CensusBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            CensusBR.QuestionYesNoStrict1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                census.Q(t['question']),
                                QYNS1.Label(t['label']))
                            if pair in seen:
                                _logger.warn(
                                    f'duplicated entry in {path}: {t}')
                            else:
                                yield pair
                                seen.add(pair)
                    return cls(it())  # type: ignore

        @classmethod
        def common_sense_ground_truth(
                cls,
                fallback_label: QYNS1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> CensusBR.QuestionYesNoStrict1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'question-yes-no-common-sense-basic.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: CensusBR.QuestionYesNoStrict1.GroundTruth,
                fallback_label: QYNS1.TLabel,
                fallback_years: Iterable[int]
        ) -> CensusBR.QuestionYesNoStrict1.GroundTruth:
            def it() -> Iterator[
                    CensusBR.QuestionYesNoStrict1.GroundTruthPair]:
                census = CensusBR()
                questions_it = itertools.chain(
                    *(census.questions_by_year[y] for y in fallback_years))
                for question in questions_it:
                    if question not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            question, QYNS1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class QuestionYesNoStrict(
            QYNS,
            task_name='census-br:question-yes-no-strict'):
        """Census BR: Strict yes/no test (bulk)."""
        @classmethod
        @override
        def _get_subtask_class(cls) -> type[QYNS1]:
            return CensusBR.QuestionYesNoStrict1
