# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import abc
import dataclasses
import pathlib

import mistune as mt

from ..typing import Any, TypeAlias

Markdown: TypeAlias = str | list[dict[str, Any]]

@dataclasses.dataclass
class Object:
    """Base class for model objects."""

    _mk_empty_dict = lambda: dataclasses.field(default_factory=dict)
    _mk_empty_list = lambda: dataclasses.field(default_factory=list)

    @classmethod
    def _load_markdown(cls, text: str) -> Markdown:
        return mt.create_markdown(renderer=None)(text)

    @classmethod
    def _load_markdown_file(cls, path: pathlib.Path | str) -> Markdown:
        with open(path) as fp:
            return mt.markdown(fp.read())

    @abc.abstractclassmethod
    def of_markdown(cls, text: str) -> Self:
        raise NotImplementedError

    def of_markdown_file(cls, path: pathlib.Path | str) -> Self:
        with open(path) as fp:
            return cls.of_markdown(fp.read())
