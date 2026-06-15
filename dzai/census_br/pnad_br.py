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

from ..model import Itemization, Variable
from ..task import ValuePairMatch as WPM
from ..task import ValuePairMatch1 as WPM1
from ..task import VariablePairMatch as VPM
from ..task import VariablePairMatch1 as VPM1
from ..task import VariableTheme as VT
from ..task import VariableTheme1 as VT1
from ..task import VariableYesNo as VYN
from ..task import VariableYesNo1 as VYN1
from ..task import VariableYesNoStrict as VYNS
from ..task import VariableYesNoStrict1 as VYNS1
from ..typing import (
    Any,
    Callable,
    cast,
    ClassVar,
    Final,
    Iterable,
    Iterator,
    Self,
    Set,
    TypeVar,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


T = TypeVar('T')

with importlib.resources.path('dzai.pnad_br') as dir:  # pyright: ignore
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'
    _DATA_DIR_GOLD: Final[pathlib.Path] = _DATA_DIR / 'gold'


@dataclasses.dataclass
class PnadBR:
    """The Pnad BR dataset."""

    #: Singleton instance.
    _instance: ClassVar[PnadBR | None] = None

    #: Flag that indicates whether singleton instance was initialized.
    _instance_init_called: ClassVar[bool] = False

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        assert cls._instance is not None
        return cast(Self, cls._instance)

    #: All variables.
    variables: Set[Variable]

    #: Variables by label.
    variables_by_label: dict[str, Variable]

    #: Variables by year.
    variables_by_year: dict[int, Set[Variable]]

    #: All values.
    values: Set[Variable.Value]

    #: Values by label.
    values_by_label: dict[str, Variable.Value]

    #: Values by year.
    values_by_year: dict[int, Set[Variable.Value]]

    _re_split_label: ClassVar[re.Pattern] = re.compile(r'^(\d+)\.(.*)')

    def __init__(self) -> None:
        if self._instance_init_called:
            return              # nothing to do
        self.variables = set()
        self.variables_by_label = {}
        self.variables_by_year = collections.defaultdict(set)
        self.values = set()
        self.values_by_label = {}
        self.values_by_year = collections.defaultdict(set)
        num_vs, num_ws = 0, 0
        for obj in Itemization.of_markdown_dir(_DATA_DIR):
            if isinstance(obj, Variable):
                self.variables.add(obj)  # type: ignore
                self.variables_by_label[obj.label] = obj
                num_vs += 1
                for value in obj.values:
                    self.values.add(value)
                    self.values_by_label[
                        f'{obj.label}({value.label})'] = value
                    num_ws += 1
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
            if isinstance(obj, Variable):
                self.variables_by_year[year].add(obj)  # type: ignore
                for value in obj.values:
                    self.values_by_year[year].add(value)  # type: ignore
            else:
                raise RuntimeError('should not get here')
        _logger.debug(
            'loaded %d variables, %d values from %s',
            num_vs, num_ws, _DATA_DIR)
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
        """Pnad BR summary dataframes."""
        def it() -> Iterator[dict[str, int | float]]:
            for year in self.variables_by_year:
                vs = self.variables_by_year[year]
                num_vs = len(vs)
                num_ws = sum(len(v.items) for v in vs)
                yield {
                    'year': year,
                    'variables': num_vs,
                    'values': num_ws,
                    'values/variable': (num_ws/num_vs
                                        if num_vs > 0 else float('nan'))}
        df = pandas.DataFrame(list(it()))
        df_sum = df[[
            'variables', 'values']].sum().to_frame(name='sum')
        df_mean = df[[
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

    def V(self, label: str) -> Variable:
        """The variable with the given label."""
        return self.variables_by_label[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:
        """The variables with the given labels."""
        return map(self.V, labels)

    def W(self, label: str) -> Variable.Value:
        """The value with the given label."""
        return self.values_by_label[label]

    def Ws(self, *labels: str) -> Iterator[Variable.Value]:
        """The values with the given labels."""
        return map(self.W, labels)

    # TODO: CHECK YEARS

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

    class ValuePairMatch1(
            WPM1,
            task_name='pnad-br:value-pair-match1'):
        """Pnad BR: Value similarity. """

        class GroundTruth(WPM1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> PnadBR.ValuePairMatch1.GroundTruth:
                import csv
                seen = set()
                pnad = PnadBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            PnadBR.ValuePairMatch1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            if t['left'] != '*' and t['right'] != '*':
                                pair = cls._get_ground_truth_pair_class()(
                                    (pnad.W(t['left']),
                                     pnad.W(t['right'])),
                                    WPM1.Label(t['label']))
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
                fallback_label: WPM1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> PnadBR.ValuePairMatch1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'value-pair-match-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: PnadBR.ValuePairMatch1.GroundTruth,
                fallback_label: WPM1.TLabel,
                fallback_years: Iterable[int]
        ) -> PnadBR.ValuePairMatch1.GroundTruth:
            def it() -> Iterator[
                    PnadBR.ValuePairMatch1.GroundTruthPair]:
                pnad = PnadBR()
                for x, y in itertools.combinations([
                        pnad.values_by_year[y]
                        for y in fallback_years], 2):
                    for pair in itertools.product(x, y):
                        yield gt._get_ground_truth_pair_class()(
                            pair, gt.get(pair, VPM1.Label(
                                fallback_label)))
                yield from gt.pairs()
            return type(gt)(it())

    class ValuePairMatch(
            WPM,
            task_name='pnad-br:value-pair-match',
            subtask_class=ValuePairMatch1):
        """Pnad BR: Value similarity (bulk)."""

    class VariablePairMatch1(
            VPM1,
            task_name='pnad-br:variable-pair-match1'):
        """Pnad BR: Variable similarity."""

        class GroundTruth(VPM1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> PnadBR.VariablePairMatch1.GroundTruth:
                import csv
                seen = set()
                pnad = PnadBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            PnadBR.VariablePairMatch1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            if t['left'] != '*' and t['right'] != '*':
                                pair = cls._get_ground_truth_pair_class()(
                                    (pnad.V(t['left']),
                                     pnad.V(t['right'])),
                                    VPM1.Label(t['label']))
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
                fallback_label: VPM1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022
                )
        ) -> PnadBR.VariablePairMatch1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'variable-pair-match-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: PnadBR.VariablePairMatch1.GroundTruth,
                fallback_label: VPM1.TLabel,
                fallback_years: Iterable[int]
        ) -> PnadBR.VariablePairMatch1.GroundTruth:
            def it() -> Iterator[
                    PnadBR.VariablePairMatch1.GroundTruthPair]:
                pnad = PnadBR()
                for x, y in itertools.combinations([
                        pnad.variables_by_year[y]
                        for y in fallback_years], 2):
                    for pair in itertools.product(x, y):
                        yield gt._get_ground_truth_pair_class()(
                            pair, gt.get(pair, VPM1.Label(
                                fallback_label)))
                yield from gt.pairs()
            return type(gt)(it())

    class VariablePairMatch(
            VPM,
            task_name='pnad-br:variable-pair-match',
            subtask_class=VariablePairMatch1):
        """Pnad BR: Variable similarity (bulk)."""

    class PairwiseVariableMatch(
            VariablePairMatch,
            task_name='pnad-br:pairwise-variable-match'):
        """Pnad BR: Variable similarity (collection, bulk)."""

    class VariableTheme1(
            VT1,
            task_name='pnad-br:variable-theme-1'):
        """Pnad BR: Theme test."""

        class GroundTruth(VT1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> PnadBR.VariableTheme1.GroundTruth:
                import csv
                seen = set()
                pnad = PnadBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            PnadBR.VariableTheme1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                pnad.V(t['variable']),
                                VT1.Label(t['label']))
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
                fallback_label: VT1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> PnadBR.VariableTheme1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'variable-theme-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: PnadBR.VariableTheme1.GroundTruth,
                fallback_label: VT1.TLabel,
                fallback_years: Iterable[int]
        ) -> PnadBR.VariableTheme1.GroundTruth:
            def it() -> Iterator[
                    PnadBR.VariableTheme1.GroundTruthPair]:
                pnad = PnadBR()
                variables_it = itertools.chain(
                    *(pnad.variables_by_year[y] for y in fallback_years))
                for variable in variables_it:
                    if variable not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            variable, VT1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class VariableTheme(
            VT,
            task_name='pnad-br:variable-theme',
            subtask_class=VariableTheme1):
        """Pnad BR: Theme test (bulk)."""

    class VariableThemeMoreThemes1(
            VT1,
            task_name='pnad-br:variable-theme-more-themes1'):
        """Pnad BR: Theme test (more themes)."""

        class GroundTruth(VT1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> PnadBR.VariableThemeMoreThemes1.GroundTruth:
                import csv
                seen = set()
                pnad = PnadBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            PnadBR.VariableThemeMoreThemes1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                pnad.V(t['variable']),
                                VT1.Label(t['label']))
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
                fallback_label: VT1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (2010, 2022)
        ) -> PnadBR.VariableThemeMoreThemes1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'variable-theme-common-sense-more-themes.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: PnadBR.VariableThemeMoreThemes1.GroundTruth,
                fallback_label: VT1.TLabel,
                fallback_years: Iterable[int]
        ) -> PnadBR.VariableThemeMoreThemes1.GroundTruth:
            def it() -> Iterator[
                    PnadBR.VariableThemeMoreThemes1.GroundTruthPair]:
                pnad = PnadBR()
                variables_it = itertools.chain(
                    *(pnad.variables_by_year[y] for y in fallback_years))
                for variable in variables_it:
                    if variable not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            variable, VT1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class VariableThemeMoreThemes(
            VT,
            task_name='pnad-br:variable-theme-more-themes',
            subtask_class=VariableThemeMoreThemes1):
        """Pnad BR: Theme test (more themes, bulk)."""

    class VariableYesNo1(
            VYN1,
            task_name='pnad-br:variable-yes-no1'):
        """Pnad BR: Yes/no test."""

        class GroundTruth(VYN1.GroundTruth):
            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> PnadBR.VariableYesNo1.GroundTruth:
                import csv
                seen = set()
                pnad = PnadBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            PnadBR.VariableYesNo1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                pnad.V(t['variable']),
                                VYN1.Label(t['label']))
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
                fallback_label: VYN1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> PnadBR.VariableYesNo1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'variable-yes-no-common-sense.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: PnadBR.VariableYesNo1.GroundTruth,
                fallback_label: VYN1.TLabel,
                fallback_years: Iterable[int]
        ) -> PnadBR.VariableYesNo1.GroundTruth:
            def it() -> Iterator[
                    PnadBR.VariableYesNo1.GroundTruthPair]:
                pnad = PnadBR()
                variables_it = itertools.chain(
                    *(pnad.variables_by_year[y] for y in fallback_years))
                for variable in variables_it:
                    if variable not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            variable, VYN1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class VariableYesNo(
            VYN,
            task_name='pnad-br:variable-yes-no',
            subtask_class=VariableYesNo1):
        """Pnad BR: Yes/no test (bulk)."""

    class VariableYesNoStrict1(
            VYNS1,
            task_name='pnad-br:variable-yes-no-strict1'):
        """Pnad BR: Strict yes/no test."""

        class GroundTruth(VYNS1.GroundTruth):
            """Pnad BR single variable yes/no strict ground-truth mapping."""

            @classmethod
            def _load_ground_truth_csv(
                    cls,
                    path: pathlib.Path
            ) -> PnadBR.VariableYesNoStrict1.GroundTruth:
                import csv
                seen = set()
                pnad = PnadBR()
                with open(path, 'r', encoding='utf-8') as fp:
                    def it() -> Iterator[
                            PnadBR.VariableYesNoStrict1.GroundTruthPair]:
                        for t in csv.DictReader(fp):
                            pair = cls._get_ground_truth_pair_class()(
                                pnad.V(t['variable']),
                                VYNS1.Label(t['label']))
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
                fallback_label: VYNS1.TLabel | None = None,
                fallback_label_years: Iterable[int] = (
                    1970, 1980, 1991, 2000, 2010, 2022)
        ) -> PnadBR.VariableYesNoStrict1.GroundTruth:
            """The "common-sense" ground-truth."""
            gt = cls.GroundTruth._load_ground_truth_csv(
                _DATA_DIR_GOLD / 'variable-yes-no-common-sense-basic.csv')
            if fallback_label is None:
                return gt
            else:
                return cls._patch_ground_truth_with_fallback_label(
                    gt, fallback_label, fallback_label_years)

        @classmethod
        def _patch_ground_truth_with_fallback_label(
                cls,
                gt: PnadBR.VariableYesNoStrict1.GroundTruth,
                fallback_label: VYNS1.TLabel,
                fallback_years: Iterable[int]
        ) -> PnadBR.VariableYesNoStrict1.GroundTruth:
            def it() -> Iterator[
                    PnadBR.VariableYesNoStrict1.GroundTruthPair]:
                pnad = PnadBR()
                variables_it = itertools.chain(
                    *(pnad.variables_by_year[y] for y in fallback_years))
                for variable in variables_it:
                    if variable not in gt:
                        yield gt._get_ground_truth_pair_class()(
                            variable, VYNS1.Label(fallback_label))
                yield from gt.pairs()
            return type(gt)(it())

    class VariableYesNoStrict(
            VYNS,
            task_name='pnad-br:variable-yes-no-strict',
            subtask_class=VariableYesNoStrict1):
        """Pnad BR: Strict yes/no test (bulk)."""
