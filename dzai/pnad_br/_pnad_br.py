# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import collections
import dataclasses
import functools
import importlib.resources
import itertools
import logging
import pathlib
import re

import pandas

from .._model import Itemization, Variable
from .._task import (
    ValuePairMatch1,
    VariablePairMatch1,
    VariableTheme1,
    VariableYesNo1,
    VariableYesNoStrict1,
)
from .._typing import (
    Any,
    Callable,
    ClassVar,
    Final,
    Iterator,
    Self,
    Set,
    TypeVar,
    cast,
)

_logger: Final[logging.Logger] = logging.getLogger(__name__)


T = TypeVar('T')

with importlib.resources.path('dzai.pnad_br', '') as dir:
    _DATA_DIR: Final[pathlib.Path] = dir / 'data'
    _DATA_DIR_GOLD: Final[pathlib.Path] = _DATA_DIR / 'gold'


@dataclasses.dataclass
class PNAD_BR:                  # noqa: N801
    """The PNAD BR dataset."""

    #: Singleton instance.
    _instance: ClassVar[PNAD_BR | None] = None

    #: Flag that indicates whether singleton instance was initialized.
    _instance_init_called: ClassVar[bool] = False

    def __new__(cls, *args: Any, **kwargs: Any) -> Self:
        if cls._instance is None:
            cls._instance = super().__new__(cls)
        assert cls._instance is not None
        return cast(Self, cls._instance)

    #: All variables.
    variables: Set[Variable] =\
        dataclasses.field(default_factory=lambda: cast(Set[Variable], set()))

    #: Variables by label.
    variables_by_label: dict[str, Variable] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[str, Variable], {}))

    #: Variables by year.
    variables_by_year: dict[int, Set[Variable]] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[int, Set[Variable]], {}))

    #: All values.
    values: Set[Variable.Value] =\
        dataclasses.field(
            default_factory=lambda: cast(Set[Variable.Value], set()))

    #: Values by label.
    values_by_label: dict[str, Variable.Value] =\
        dataclasses.field(
            default_factory=lambda: cast(dict[str, Variable.Value], {}))

    #: Values by year.
    values_by_year: dict[int, Set[Variable.Value]] =\
        dataclasses.field(
            default_factory=lambda: cast(
                dict[int, Set[Variable.Value]], {}))

    _re_split_label: ClassVar[re.Pattern[str]] = re.compile(r'^(\d+)\.(.*)')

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
                self.variables.add(obj)
                self.variables_by_label[obj.label] = obj
                num_vs += 1
                for value in obj.values:
                    self.values.add(value)
                    self.values_by_label[
                        f'{obj.label}({value.label})'] = value
                    num_ws += 1
            else:
                _logger.warning(
                    'unexpected itemization type: %s', type(obj))
                continue
            m = self._re_split_label.match(obj.label)
            if m is None:
                _logger.warning('cannot determine year of %s', obj)
                continue
            year = int(m.group(1))
            obj.metadata['year'] = int(year)
            if isinstance(obj, Variable):             # pyright: ignore
                self.variables_by_year[year].add(obj)  # type: ignore
                for value in obj.values:
                    self.values_by_year[year].add(value)  # type: ignore
            else:
                raise TypeError('should not get here')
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
        """PNAD BR summary dataframes."""
        def it() -> Iterator[dict[str, int | float]]:
            for year in self.variables_by_year:
                vs = self.variables_by_year[year]
                num_vs = len(vs)
                num_ws = sum(len(v.items) for v in vs)
                yield {
                    'year': year,
                    'variables': num_vs,
                    'values': num_ws,
                    'values/variable': (num_ws / num_vs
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

    def V(self, label: str) -> Variable:  # noqa: N802
        """The variable with the given label."""
        return self.variables_by_label[label]

    def Vs(self, *labels: str) -> Iterator[Variable]:  # noqa: N802
        """The variables with the given labels."""
        return map(self.V, labels)

    def W(self, label: str) -> Variable.Value:  # noqa: N802
        """The value with the given label."""
        return self.values_by_label[label]

    def Ws(self, *labels: str) -> Iterator[Variable.Value]:  # noqa: N802
        """The values with the given labels."""
        return map(self.W, labels)

    @functools.cached_property
    def V1976(self) -> Set[Variable]:  # noqa: N802
        """The 1976 variables."""
        return set(self.variables_by_year[1976])

    @functools.cached_property
    def V1977(self) -> Set[Variable]:  # noqa: N802
        """The 1977 variables."""
        return set(self.variables_by_year[1977])

    @functools.cached_property
    def V1978(self) -> Set[Variable]:  # noqa: N802
        """The 1978 variables."""
        return set(self.variables_by_year[1978])

    @functools.cached_property
    def V1979(self) -> Set[Variable]:  # noqa: N802
        """The 1979 variables."""
        return set(self.variables_by_year[1979])

    @functools.cached_property
    def V1981(self) -> Set[Variable]:  # noqa: N802
        """The 1981 variables."""
        return set(self.variables_by_year[1981])

    class VariablePairMatch1GroundTruth(
            VariablePairMatch1.GroundTruth,
            register=[{
                'task': VariablePairMatch1,
                'name': 'pnad-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-variable-pair-match1.csv'}]):

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            def it() -> Iterator[tuple[Variable, Variable]]:
                pnad = PNAD_BR()
                for a, b in itertools.combinations([
                    pnad.variables_by_year[y]
                        for y in pnad.variables_by_year], 2):
                    yield from itertools.product(a, b)
            return type(ground_truth)(
                (t, fallback_label) for t in it()).extend(
                    ground_truth.pairs())

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> VariablePairMatch1.TGroundTruthPair[  # pyright: ignore
                tuple[Variable, Variable]]:
            pnad = PNAD_BR()
            return (pnad.V(row[0]), pnad.V(row[1])), row[2]

    class ValuePairMatch1GroundTruth(
            ValuePairMatch1.GroundTruth,
            register=[{
                'task': ValuePairMatch1,
                'name': 'pnad-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-value-pair-match1.csv'}]):

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            def it() -> Iterator[tuple[Variable.Value, Variable.Value]]:
                pnad = PNAD_BR()
                for a, b in itertools.combinations([
                    pnad.values_by_year[y]
                        for y in pnad.values_by_year], 2):
                    yield from itertools.product(a, b)
            return type(ground_truth)(
                (t, fallback_label) for t in it()).extend(
                    ground_truth.pairs())

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> ValuePairMatch1.TGroundTruthPair[  # pyright: ignore
                tuple[Variable.Value, Variable.Value]]:
            pnad = PNAD_BR()
            return ((pnad.W(row[0]), pnad.W(row[1])),
                    ValuePairMatch1.Label(row[2]))

    class VariableTheme1GroundTruth(
            VariableTheme1.GroundTruth,
            register=[
                {'task': VariableTheme1,
                 'name': 'pnad-br:common-sense',
                 'path': _DATA_DIR_GOLD
                 / 'common-sense-variable-theme1.csv'}]):

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> VariableTheme1.TGroundTruthPair[Variable]:  # pyright: ignore
            return PNAD_BR().V(row[0]), row[1]

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            return type(ground_truth)(
                (t, fallback_label) for t in PNAD_BR().variables).extend(
                    ground_truth.pairs())

    class VariableYesNo1GroundTruth(
            VariableYesNo1.GroundTruth,
            register=[{
                'task': VariableYesNo1,
                'name': 'pnad-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-variable-yes-no1.csv'}]):

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> VariableYesNo1.TGroundTruthPair[Variable]:  # pyright: ignore
            return PNAD_BR().V(row[0]), row[1]

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            return type(ground_truth)(
                (t, fallback_label) for t in PNAD_BR().variables).extend(
                    ground_truth.pairs())

    class VariableYesNoStrict1GroundTruth(
            VariableYesNo1GroundTruth,
            register=[{
                'task': VariableYesNoStrict1,
                'name': 'pnad-br:common-sense',
                'path': _DATA_DIR_GOLD
                / 'common-sense-variable-yes-no1-strict.csv'}]):

        @classmethod
        def _of_csv_file_convert(
                cls,
                row: tuple[Any, ...]
        ) -> VariableYesNoStrict1.TGroundTruthPair[Variable]:  # pyright: ignore
            return PNAD_BR().V(row[0]), row[1]

        @classmethod
        def _of_csv_file_patch_fallback_label(  # pyright: ignore
                cls,
                ground_truth: Self,
                fallback_label: str
        ) -> Self:
            return type(ground_truth)(
                (t, fallback_label) for t in PNAD_BR().variables).extend(
                    ground_truth.pairs())
