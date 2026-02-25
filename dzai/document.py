# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

import dataclasses
import pathlib

from .typing import Any

@dataclasses.dataclass
class Document:
    """Text document."""

    #: Path to the document.
    path: pathlib.Path

    #: Document metadata.
    metadata: dict[str, Any] | None

    #: Document content.
    content: str | None

    def __init__(self, path : pathlib.Path | str) -> None:
        self.path = pathlib.Path(path)
        self.metadata = None
        self.content = None

    def parse(self) -> None:
        """Parses document."""
        import tika.parser
        res = tika.parser.from_file(str(self.path))
        self.metadata = res['metadata']
        self.content = res['content']
