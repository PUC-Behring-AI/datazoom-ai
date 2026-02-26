# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import enum
import json
import pathlib
import re

import regex

from .typing import Any, Final, Iterator, Self


@dataclasses.dataclass
class Document:
    """Text document."""

    #: Path to the document.
    path: pathlib.Path

    #: Document content.
    content: str | None

    #: Document metadata.
    metadata: dict[str, Any] | None

    #: Document language.
    language: str | None

    #: Document mime-type.
    mime_type: str | None

    @classmethod
    def _get_config_detectors(cls) -> dict[str, Any]:
        import tika.config  # type: ignore
        return json.loads(tika.config.getDetectors())

    @classmethod
    def _get_config_mime_types(cls) -> dict[str, Any]:
        import tika.config
        return json.loads(tika.config.getMimeTypes())

    @classmethod
    def _get_config_parsers(cls) -> dict[str, Any]:
        import tika.config  # type: ignore
        return json.loads(tika.config.getParsers())

    @classmethod
    def _it_config_detectors(cls) -> Iterator[str]:
        for t in Document._get_config_detectors().get('children', []):
            yield t['name']

    @classmethod
    def _it_config_mime_types(cls) -> Iterator[str]:
        for k, t in Document._get_config_mime_types().items():
            yield k
            for alias in t.get('aliases', []):
                yield alias

    @classmethod
    def _it_config_parsers(cls) -> Iterator[str]:
        for t in Document._get_config_parsers().get('children', []):
            yield t['name']

    @classmethod
    def _lang2_to_lang3(
            cls,
            language: str,
            _tr: dict[str, str] = {
                'en': 'eng',
                'pt': 'por',
            }
    ) -> str:
        return _tr.get(language, language)

    def __init__(
            self,
            path: pathlib.Path | str,
            language: str | None = None,
            mime_type: str | None = None,
    ) -> None:
        self.path = pathlib.Path(path)
        self.content = None
        self.metadata = None
        self.language = language
        self.mime_type = mime_type

    def get_language(self, default: str | None = None) -> str | None:
        return self.language or default

    def get_mime_type(self, default: str | None = None) -> str | None:
        return self.language or default

    def detect_language(self) -> Self:
        """Detects document language."""
        import tika.language  # type: ignore
        lang = tika.language.from_file(str(self.path))
        self.language = lang
        return self

    def detect_mime_type(self) -> Self:
        """Detects document mime-type."""
        import tika.detector  # type: ignore
        mime = tika.detector.from_file(str(self.path))
        self.mime_type = mime
        return self

    class ParseFlags(enum.Flag):
        CLEANUP_NEWLINES = enum.auto()
        CLEANUP_PAGE_NUMBERS = enum.auto()
        CLEANUP_WHITESPACE = enum.auto()
        DEHYPHENATE_SOFT = enum.auto()
        JOIN_PARTIAL_SENTENCES = enum.auto()

    def parse(
            self,
            language: str | None = None,
            flags: Document.ParseFlags = (
                ParseFlags.CLEANUP_NEWLINES
                | ParseFlags.CLEANUP_PAGE_NUMBERS
                | ParseFlags.CLEANUP_WHITESPACE
                | ParseFlags.DEHYPHENATE_SOFT
                | ParseFlags.JOIN_PARTIAL_SENTENCES
            ),
            headers: dict[str, str] = {
                'X-Tika-PDFOcrStrategy': 'auto',
            },
    ) -> Self:
        """Parses document."""
        import tika.parser  # type: ignore
        res = tika.parser.from_file(str(self.path), headers=headers)
        self.metadata = res['metadata']
        self.content = self._parse_post_proc(res['content'], flags)
        return self

    _re_sub_cleanup_newlines: Final[tuple[re.Pattern[str], str]] =\
        (re.compile(r'\n\n+'), '\n\n')

    _re_sub_cleanup_page_numbers: Final[tuple[re.Pattern[str], str]] =\
        (re.compile(r'\n\n+\s*\d+\s*\n\n+'), '')

    _re_sub_cleanup_whitespaces: Final[tuple[re.Pattern[str], str]] =\
        (re.compile(r'[\t ]+'), r' ')

    _regex_sub_dehyphenate_soft: Final[tuple[regex.Pattern[str], str]] =\
        (regex.compile(r'([[:alpha:]])[\t ]*­[\t ]*\n[\t ]*([[:alpha:]])'),
         r'\1\2')

    _regex_sub_join_partial_sentences: Final[tuple[
        regex.Pattern[str], str]] =\
        (regex.compile(r'([[:lower:],;])[\t ]*\n([[:lower:]])'), r'\1 \2')

    def _parse_post_proc(
            self,
            content: str,
            flags: Document.ParseFlags
    ) -> str:
        if flags & self.ParseFlags.CLEANUP_NEWLINES:
            r, s = self._re_sub_cleanup_newlines
            content = r.sub(s, content)
        if flags & self.ParseFlags.CLEANUP_PAGE_NUMBERS:
            r, s = self._re_sub_cleanup_page_numbers
            content = r.sub(s, content)
        if flags & self.ParseFlags.CLEANUP_WHITESPACE:
            r, s = self._re_sub_cleanup_whitespaces
            content = r.sub(s, content)
        if flags & self.ParseFlags.DEHYPHENATE_SOFT:
            rx, s = self._regex_sub_dehyphenate_soft
            content = rx.sub(s, content)
        if flags & self.ParseFlags.JOIN_PARTIAL_SENTENCES:
            rx, s = self._regex_sub_join_partial_sentences
            content = rx.sub(s, content)
        return content

    class TokenizeMethod(enum.Flag):
        PARAGRAPH_BLANK = enum.auto()
        PARAGRAPH_TEXT_TILING = enum.auto()
        SENTENCE = enum.auto()

    def tokenize(
            self,
            method: TokenizeMethod = TokenizeMethod.SENTENCE
    ) -> Iterator[str]:
        """Tokenize document."""
        import nltk  # type: ignore
        if method == self.TokenizeMethod.PARAGRAPH_BLANK:
            tok = nltk.tokenize.BlanklineTokenizer().tokenize
        elif method == self.TokenizeMethod.PARAGRAPH_TEXT_TILING:
            tok = nltk.tokenize.TextTilingTokenizer().tokenize
        elif method == self.TokenizeMethod.SENTENCE:
            nltk.download('punkt_tab')
            tok = nltk.tokenize.sent_tokenize
        else:
            raise RuntimeError('should not get here')
        return map(str.strip, tok(self.content))
