# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import dataclasses
import enum
import json
import pathlib
import re

import regex

from .typing import (
    Any,
    Callable,
    Final,
    Iterable,
    Iterator,
    Literal,
    Self,
    TypeAlias,
)

TTokenizeMethod: TypeAlias = Literal[
    'default',
    'paragraph',
    'paragraph-nltk-blank-line',
    'paragraph-nltk-text-tiling',
    'paragraph-phrasplit-regex',
    'paragraph-phrasplit-spacy',
    'sentence',
    'sentence-nltk-punkt-tab',
    'sentence-phrasplit-regex',
    'sentence-phrasplit-spacy',
]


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
            flags: Document.ParseFlags | int = (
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
        self.metadata = res['metadata']  # pyright: ignore
        self.content =\
            self._parse_post_proc(
                res['content'], Document.ParseFlags(flags))  # pyright: ignore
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

    @classmethod
    def _mk_tokenizer(
            cls,
            method: TTokenizeMethod | None,
            language: str | None = None
    ) -> Callable[[str], Iterable[str]]:
        if method is None or method == 'default':
            method = 'paragraph'
        assert method is not None
        if method == 'paragraph':
            method = 'paragraph-nltk-blank-line'
        elif method == 'sentence':
            method = 'sentence-nltk-punkt-tab'
        if '-nltk-' in method:
            import nltk  # type: ignore
            if method == 'paragraph-nltk-blank-line':
                return nltk.tokenize.BlanklineTokenizer().tokenize
            elif method == 'paragraph-nltk-text-tiling':
                return nltk.tokenize.TextTilingTokenizer(
                    stopwords=nltk.corpus.stopwords.words('portuguese')
                    if language == 'pt' else None).tokenize  # pyright: ignore
            elif method == 'sentence-nltk-punkt-tab':
                nltk.download('punkt_tab')
                return lambda text: nltk.tokenize.sent_tokenize(
                    text, language=(
                        'portuguese' if language == 'pt' else 'english'))
        if '-phrasplit-' in method:
            import phrasplit
            language_model = (
                'pt_core_news_sm' if language == 'pt' else 'en_core_web_sm')
            if method == 'paragraph-phrasplit-regex':
                return phrasplit.split_paragraphs
            if method == 'paragraph-phrasplit-spacy':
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
            elif method == 'sentence-phrasplit-regex':
                return lambda text: phrasplit.split_sentences(
                    text, use_spacy=False)
            elif method == 'sentence-phrasplit-spacy':
                return lambda text: phrasplit.split_sentences(
                    text, use_spacy=True, language_model=language_model)
        raise ValueError('bad tokenize method: ' + method)

    def tokenize(
            self,
            method: TTokenizeMethod | None = None,
            language: str | None = None
    ) -> Iterator[str]:
        """Tokenize document."""
        if not self.content:
            return iter([])
        tok = self._mk_tokenizer(method, language or self.language)
        return map(str.strip, tok(self.content))
