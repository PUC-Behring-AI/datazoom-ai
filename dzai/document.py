# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import enum
import functools
import json
import logging
import pathlib
import re

import regex

from .typing import Any, Callable, Final, Iterable, Iterator, Self

_logger: Final[logging.Logger] = logging.getLogger(__name__)


@dataclasses.dataclass
class Document:
    """Text document."""

    class Type(enum.Enum):
        """Document type."""

        QUESTIONNAIRE = enum.auto()
        MANUAL = enum.auto()
        UNKNOWN = enum.auto()

        @classmethod
        def ofName(cls, name: str) -> Document.Type:
            for value in iter(cls):
                if value.name == name:
                    return value
            raise ValueError('bad document type: ' + name)

    #: Document path.
    path: pathlib.Path

    #: Document type.
    type: Type

    #: Document year.
    year: int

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
        import tika.config  # type: ignore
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

    def __init__(
            self,
            path: pathlib.Path | str,
            type: Document.Type | None = None,
            year: int | None = None,
            language: str | None = None,
            mime_type: str | None = None
    ) -> None:
        self.path = pathlib.Path(path)
        self.type = type if type is not None else self.Type.UNKNOWN
        self.year = abs(year or 0)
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
        NONE = 0
        ALL = (
            CLEANUP_NEWLINES
            | CLEANUP_PAGE_NUMBERS
            | CLEANUP_WHITESPACE
            | DEHYPHENATE_SOFT
            | JOIN_PARTIAL_SENTENCES)
        DEFAULT = ALL

        @classmethod
        def ofName(cls, name: str) -> Document.ParseFlags:
            if name == 'NONE':
                return cls(0)
            for flag in iter(cls):
                if flag.name == name:
                    return flag
            try:
                return getattr(cls, name)
            except AttributeError:
                raise ValueError('bad parse flag: ' + name)

        @classmethod
        def ofNames(cls, names: Iterable[str]) -> Document.ParseFlags:
            return functools.reduce(
                lambda a, b: a | b, map(cls.ofName, names), cls(0))

    def parse(
            self,
            flags: ParseFlags | int | None = None,
            language: str | None = None,
            headers: dict[str, str] = {
                'X-Tika-PDFOcrStrategy': 'auto',
            },
    ) -> Self:
        """Parses document."""
        import tika.parser  # type: ignore

        _logger.info('parsing %s', self.path)
        res = tika.parser.from_file(str(self.path), headers=headers)
        self.metadata = res['metadata']  # pyright: ignore

        if flags is None:
            parse_flags = self.ParseFlags.ALL
        else:
            parse_flags = self.ParseFlags(flags)
        _logger.info('post-processing %s with %s', self.path, parse_flags)
        self.content = self._parse_post_proc(
            res['content'], parse_flags)  # pyright: ignore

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

    class TokenizeMethod(enum.Enum):
        PARAGRAPH_NLTK_BLANK_LINE = enum.auto()
        PARAGRAPH_NLTK_TEXT_TILING = enum.auto()
        PARAGRAPH_PHRASPLIT_REGEX = enum.auto()
        PARAGRAPH_PHRASPLIT_SPACY = enum.auto()
        SENTENCE_NLTK_PUNKT_TAB = enum.auto()
        SENTENCE_PHRASPLIT_REGEX = enum.auto()
        SENTENCE_PHRASPLIT_SPACY = enum.auto()

        # defaults
        PARAGRAPH_NLTK = PARAGRAPH_NLTK_BLANK_LINE
        PARAGRAPH_PHRASPLIT = PARAGRAPH_PHRASPLIT_REGEX
        SENTENCE_NTLK = SENTENCE_NLTK_PUNKT_TAB
        SENTENCE_PHRASPLIT = SENTENCE_PHRASPLIT_REGEX
        PARAGRAPH = PARAGRAPH_NLTK
        SENTENCE = SENTENCE_NTLK
        DEFAULT = SENTENCE_NTLK

        @classmethod
        def ofName(cls, name: str) -> Document.TokenizeMethod:
            for value in iter(cls):
                if value.name == name:
                    return value
            try:
                return getattr(cls, name)
            except AttributeError:
                raise ValueError('bad tokenize method: ' + name)

    @classmethod
    def _mk_tok_ntlk(
            cls,
            method: TokenizeMethod,
            language: str | None = None
    ) -> Callable[[str], Iterable[str]]:
        import nltk  # type: ignore
        if method == cls.TokenizeMethod.PARAGRAPH_NLTK_BLANK_LINE:
            return nltk.tokenize.BlanklineTokenizer().tokenize
        elif method == cls.TokenizeMethod.PARAGRAPH_NLTK_TEXT_TILING:
            nltk.download('stopwords')
            return nltk.tokenize.TextTilingTokenizer(
                stopwords=nltk.corpus.stopwords.words('portuguese')
                if language == 'pt' else None).tokenize  # pyright: ignore
        elif method == cls.TokenizeMethod.SENTENCE_NLTK_PUNKT_TAB:
            nltk.download('punkt_tab')
            return lambda text: nltk.tokenize.sent_tokenize(
                text, language=(
                    'portuguese' if language == 'pt' else 'english'))
        else:
            raise ValueError('bad tokenize method: ', method)

    @classmethod
    def _mk_tok_phrasplit(
            cls,
            method: TokenizeMethod,
            language: str | None = None
    ) -> Callable[[str], Iterable[str]]:
        import phrasplit
        language_model = (
            'pt_core_news_sm' if language == 'pt' else 'en_core_web_sm')
        if method == cls.TokenizeMethod.PARAGRAPH_PHRASPLIT_REGEX:
            return phrasplit.split_paragraphs
        elif method == cls.TokenizeMethod.PARAGRAPH_PHRASPLIT_SPACY:
            def f(text):
                it = iter(phrasplit.split_text(
                    text, mode='sentence',
                    use_spacy=True, language_model=language_model))
                buf, i = '', 0
                while True:
                    seg = next(it, None)
                    if not seg:
                        if buf:
                            yield buf
                        break
                    if seg.paragraph == i:
                        buf += '\n' + seg.text
                    else:
                        if buf:
                            yield buf
                        buf, i = '', seg.paragraph
            return f
        elif method == cls.TokenizeMethod.SENTENCE_PHRASPLIT_REGEX:
            return lambda text: phrasplit.split_sentences(
                text, use_spacy=False)
        elif method == cls.TokenizeMethod.SENTENCE_PHRASPLIT_SPACY:
            return lambda text: phrasplit.split_sentences(
                text, use_spacy=True, language_model=language_model)
        else:
            raise ValueError('bad tokenize method: ', method)

    @classmethod
    def _mk_tok(
            cls,
            method: TokenizeMethod,
            language: str | None = None
    ) -> Callable[[str], Iterable[str]]:
        if 'NLTK' in method.name:
            return cls._mk_tok_ntlk(method, language)
        else:
            return cls._mk_tok_phrasplit(method, language)

    def tokenize(
            self,
            method: TokenizeMethod | int | None = None,
            language: str | None = None
    ) -> Iterator[str]:
        """Tokenize document."""
        if not self.content:
            return iter([])
        if method is None:
            method = self.TokenizeMethod.DEFAULT
        else:
            method = self.TokenizeMethod(method)
        _logger.info('tokenizing %s using %s', self.path, method)
        tok = self._mk_tok(method, language or self.language)
        return map(str.strip, tok(self.content))
