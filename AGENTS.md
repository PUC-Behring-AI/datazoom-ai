# AGENTS.md - Datazoom AI (dzai)

This file provides essential information for agentic coding agents working in this repository.

## Project Overview

**Package Name:** dzai (Datazoom AI)  
**Python Version:** 3.9+  
**License:** Apache-2.0  
**Maintainer:** PUC-Rio/PUC-Behring Institute for AI

## Build, Test, and Lint Commands

### Installation

```bash
# Install package in editable mode
make install

# Install development dependencies (includes all lint/test tools)
make install-dev
```

### Running Tests

```bash
# Run all tests with coverage
make check-pytest

# Run all checks (lint + tests)
make check

# Run fast checks (skip slow tests)
make checkfast

# Run a single test file
python -m pytest tests/test_file.py -v

# Run a single test function
python -m pytest tests/test_file.py::test_function_name -v

# Run tests with specific markers
python -m pytest -m "not slow" -v
```

### Linting and Type Checking

```bash
# Run all checks (flake8, isort, mypy, pyright, pytest)
make check

# Individual lint checks
make check-flake8    # Code style checks
make check-isort     # Import ordering
make check-mypy      # Static type checking (mypy)
make check-pyright   # Static type checking (pyright)
make check-syntax    # Python syntax validation

# Check copyright headers
make check-copyright

# Auto-fix import ordering
python -m isort dzai/ tests/

# Auto-upgrade Python syntax to 3.9+
make pyupgrade
```

### Coverage Reports

```bash
# Run tests with coverage (generates htmlcov/)
python -m pytest --cov=dzai --cov-report=html

# Open coverage report
open htmlcov/index.html
```

### Other Commands

```bash
# Clean generated files
make clean

# Generate all configuration files
make gen-all

# Build documentation (if mkdocs configured)
make docs

# Run tox for multi-version testing
make tox
```

## Code Style Guidelines

### Mandatory Header

Every Python file MUST start with:

```python
# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations
```

**Note:** Copyright headers are enforced via `make check-copyright`.

### Imports

**Order (enforced by isort):**
1. Future imports (MUST be first: `from __future__ import annotations`)
2. Standard library
3. Third-party packages
4. Local imports

**Configuration (`.isort.cfg`):**
```ini
[settings]
add_imports = from __future__ import annotations
include_trailing_comma = True
multi_line_output = 3
order_by_type = False
```

**Example:**
```python
from __future__ import annotations

import pathlib
import re
from collections.abc import Iterator

import regex
from typing_extensions import Self

from .typing import TypeAlias
```

### Type Hints

**MANDATORY on ALL function signatures.**

**Import types from `dzai.typing`:**
```python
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
```

**Use modern Python 3.9+ syntax:**
```python
# Good
def process(items: list[str]) -> dict[str, Any]:
    ...

# Bad (don't use typing module for built-ins)
def process(items: List[str]) -> Dict[str, Any]:
    ...
```

**Use `Self` for return type of class methods:**
```python
def parse(self) -> Self:
    ...
    return self
```

**Use `Final` for constants:**
```python
_pattern: Final[re.Pattern[str]] = re.compile(r'\d+')
```

**Use `TypeAlias` for type aliases:**
```python
TTokenizeMethod: TypeAlias = Literal['default', 'sentence', 'paragraph']
```

### Naming Conventions

- **Classes:** `PascalCase` (e.g., `Document`, `ParseFlags`)
- **Functions/Methods:** `snake_case` (e.g., `detect_language`, `parse`)
- **Constants:** `UPPER_SNAKE_CASE` (e.g., `MAX_RETRIES`)
- **Private methods:** Prefix with `_` (e.g., `_parse_post_proc`)
- **Class attributes:** Use `#:` docstring prefix for documentation
- **Type aliases:** Prefix with `T` (e.g., `TTokenizeMethod`)

### Dataclasses

**Prefer `@dataclasses.dataclass` for data structures:**
```python
import dataclasses

@dataclasses.dataclass
class Document:
    """Text document."""
    
    #: Path to the document.
    path: pathlib.Path
    
    #: Document content.
    content: str | None
    
    #: Document metadata.
    metadata: dict[str, Any] | None
```

### Docstrings

**Use Google-style docstrings (PEP 257):**

```python
def tokenize(
        self,
        method: TTokenizeMethod = 'default',
        language: str | None = None,
) -> Iterator[str]:
    """Tokenizes document content.
    
    Parameters:
        method: Tokenization method to use.
        language: Document language code (e.g., 'en', 'por').
    
    Returns:
        Iterator over tokens.
    
    Raises:
        ValueError: If the document has no content.
    """
    ...
```

**Section formatting (ENFORCED by `make check-syntax`):**
- Parameters section: Each parameter MUST end with a period
- Returns section: MUST end with a period
- Proper indentation (3 spaces after section header)

### Enums

**Use `enum.Flag` for combinable flags:**
```python
class ParseFlags(enum.Flag):
    CLEANUP_NEWLINES = enum.auto()
    CLEANUP_WHITESPACE = enum.auto()
```

### Error Handling

**Use explicit error messages:**
```python
# Good
if not self.content:
    raise ValueError(f'Document {self.path} has no content')

# Bad
if not self.content:
    raise ValueError('No content')
```

**Import optional dependencies with clear error messages:**
```python
try:
    import click
except ImportError as err:
    raise ImportError(
        f'{__name__} requires click https://pypi.org/project/click/'
    ) from err
```

### Lazy Imports

**Use lazy imports for optional/heavy dependencies:**
```python
def parse(self) -> Self:
    """Parses document."""
    import tika.parser  # type: ignore
    res = tika.parser.from_file(str(self.path))
    ...
```

### Regular Expressions

**Use `regex` module for advanced patterns:**
```python
import regex

_pattern: Final[regex.Pattern[str]] = regex.compile(r'[[:alpha:]]+')
```

**Compile patterns as class attributes with `Final`:**
```python
_regex_sub_dehyphenate: Final[tuple[regex.Pattern[str], str]] = (
    regex.compile(r'([[:alpha:]])­\n([[:alpha:]])'),
    r'\1\2'
)
```

### Type Ignore Comments

**Use sparingly and only when necessary:**
```python
import tika.parser  # type: ignore
```

**Use `# pyright: ignore` for pyright-specific issues:**
```python
self.metadata = res['metadata']  # pyright: ignore
```

## Testing Guidelines

### Test File Organization

- Test files go in `tests/` directory
- Name files as `test_*.py` or `*_test.py`
- Test class names start with `Test`

### Test Structure

```python
from __future__ import annotations

import pathlib

from dzai import Document


class TestDocument:
    """Test Document class."""
    
    def test_parse_basic(self, tmp_path: pathlib.Path) -> None:
        """Test basic document parsing."""
        # Create test file
        test_file = tmp_path / "test.txt"
        test_file.write_text("Hello world")
        
        # Test
        doc = Document(test_file)
        doc.parse()
        
        assert doc.content is not None
```

### Pytest Configuration

**Current settings (`pytest.ini`):**
```ini
[pytest]
addopts = -ra --mypy --cov=dzai --cov-report=html
asyncio_default_fixture_loop_scope = class
testpaths = tests
```

**Note:** Tests are run with mypy plugin enabled (`--mypy` flag)

## Code Quality Standards

### God Classes

**AVOID god classes over 300 lines.** Split into multiple modules.

### DRY Principle

**No code duplication.** Extract common logic into reusable functions.

### Magic Values

**NO magic values.** All constants must be:
- Defined at module level with `UPPER_SNAKE_CASE` naming
- Marked with `Final` type hint
- Documented with inline comments

```python
# Good
_MAX_RETRIES: Final[int] = 3  # Maximum retry attempts for API calls

# Bad
for i in range(3):  # Magic number!
    ...
```

## Pre-commit Checks

**Before committing, run:**
```bash
make check
```

This ensures:
- Copyright headers are present and correct
- Code passes flake8 linting
- Imports are properly ordered (isort)
- Type checking passes (mypy + pyright)
- All tests pass
- Code syntax is valid

## Project-Specific Notes

### Package Structure

```
dzai/
├── __init__.py          # Public API exports
├── __version__.py       # Version information
├── cli.py              # CLI interface (optional dependency)
├── document.py         # Core document processing
├── typing.py           # Type aliases and imports
└── py.typed            # PEP 561 marker file
```

### CLI Development

CLI commands use `click` library. Mark as optional dependency:
```python
try:
    import click
except ImportError as err:
    raise ImportError(
        f'{__name__} requires click https://pypi.org/project/click/'
    ) from err
```

### External Dependencies

- **tika:** Apache Tika wrapper for document parsing
- **regex:** Advanced regex patterns
- **nltk:** Natural language processing
- **phrasplit:** Phrase/sentence splitting
- **click:** CLI framework (optional)

## Troubleshooting

### Import Errors

If you see import errors, ensure you've installed dev dependencies:
```bash
make install-dev
```

### Type Checking Errors

Run both mypy and pyright:
```bash
make check-mypy
make check-pyright
```

### Copyright Errors

Ensure all new files have the proper header. The year should match the file's creation/modification year.

### Isort Errors

Auto-fix with:
```bash
python -m isort dzai/ tests/
```
