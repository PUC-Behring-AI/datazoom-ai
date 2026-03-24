# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

from __future__ import annotations

import json
import pathlib

try:
    import click
except ImportError as err:
    raise ImportError(
        f"{__name__} requires click https://pypi.org/project/click/"
    ) from err

from . import __description__, __version__
from .document import Document, TTokenizeMethod
from .providers._base import Provider
from .tasks._loaders import load_examples, load_pair
from .tasks.harmonization import _RELATION_SYMBOLS, HarmonizationTask

# ---------------------------------------------------------------------------
# Provider registry
#
# Maps CLI provider names to factory callables.  Add a new entry here when a
# new Provider implementation is added to dzai.providers.  The factory
# receives the --model and --host values so each provider can cherry-pick
# what it needs.
# ---------------------------------------------------------------------------


def _make_lmstudio_provider(model: str, host: str | None) -> Provider:
    """Instantiates an LMStudioProvider with the given model and optional host.

    Parameters:
        model: Model identifier as shown in LM Studio.
        host: LM Studio server URL (without /v1), or None to use the default
            ``http://localhost:1234``.

    Returns:
        Configured :class:`~dzai.providers.LMStudioProvider`.
    """
    from .providers._openai_compatible import LMStudioProvider

    return LMStudioProvider(model=model, host=host or "http://localhost:1234")


def _make_openai_compatible_provider(model: str, host: str | None) -> Provider:
    """Instantiates an OpenAICompatibleProvider with the given model and base URL.

    Parameters:
        model: Model identifier recognised by the server.
        host: Full base URL including ``/v1`` (e.g.
            ``http://localhost:11434/v1`` for Ollama), or None to fall back to
            ``http://localhost:1234/v1``.

    Returns:
        Configured :class:`~dzai.providers.OpenAICompatibleProvider`.
    """
    from .providers._openai_compatible import OpenAICompatibleProvider

    base_url = host if host else "http://localhost:1234/v1"
    return OpenAICompatibleProvider(model=model, base_url=base_url)


#: Registry of supported provider names to their factory functions.
#: Each factory accepts (model: str, host: str | None) -> Provider.
_PROVIDER_REGISTRY: dict[str, object] = {
    "lmstudio": _make_lmstudio_provider,
    "openai-compatible": _make_openai_compatible_provider,
}

#: Default provider used when --provider is not specified.
_DEFAULT_PROVIDER: str = "lmstudio"


def _build_provider(name: str, model: str, host: str | None) -> Provider:
    """Looks up and instantiates a provider by name.

    Parameters:
        name: Provider identifier (e.g., 'ollama').
        model: Model name forwarded to the provider factory.
        host: Host URL forwarded to the provider factory (may be None).

    Returns:
        Configured :class:`~dzai.providers.Provider` instance.

    Raises:
        click.ClickException: If ``name`` is not in :data:`_PROVIDER_REGISTRY`.
    """
    factory = _PROVIDER_REGISTRY.get(name)
    if factory is None:
        known = ", ".join(sorted(_PROVIDER_REGISTRY))
        raise click.ClickException(
            f"Provider '{name}' is not implemented. "
            f"Supported providers: {known}."
        )
    # mypy: factory is guaranteed Callable by registry construction
    return factory(model, host)  # type: ignore[operator]


@click.group(help=__description__ + ".")
@click.version_option(version=__version__)
def cli() -> None:
    pass


@cli.command(help="Show configuration.")
@click.argument(
    "target",
    type=click.Choice(["detectors", "mime-types", "parsers"]),
    required=True,
)
def info(target: str) -> None:
    if target == "detectors":
        for detector in sorted(Document._it_config_detectors()):
            print(detector)
    elif target == "mime-types":
        for mime_type in sorted(Document._it_config_mime_types()):
            print(mime_type)
    elif target == "parsers":
        for parser in sorted(Document._it_config_parsers()):
            print(parser)
    else:
        raise RuntimeError("should not get here")


@cli.command(help="Detect document language.")
@click.argument("file", type=pathlib.Path, required=True, envvar="FILE")
def detect_language(file: pathlib.Path) -> None:
    print(Document(file).detect_language().language)


@cli.command(help="Detect document mime-type.")
@click.argument("file", type=pathlib.Path, required=True, envvar="FILE")
def detect_mime_type(file: pathlib.Path) -> None:
    print(Document(file).detect_mime_type().mime_type)


# class ParamType(click.ParamType):

#     _instance: ClassVar[Self | None] = None

#     @classmethod
#     def get_instance(cls) -> Self:
#         if cls._instance is None:
#             cls._instance = cls()
#         return cls._instance


@cli.command(help="Parse document.")
@click.argument("file", type=pathlib.Path, required=True, envvar="FILE")
@click.option(
    "--language",
    type=str,
    default="en",
    required=False,
    envvar="LANGUAGE",
    help="Language.",
)
def parse(file: pathlib.Path, language: str) -> None:
    print(Document(file, language=language).parse().content)


@cli.command(help="Tokenize document.")
@click.argument("file", type=pathlib.Path, required=True, envvar="FILE")
@click.option(
    "--language",
    type=str,
    default="en",
    required=False,
    envvar="LANGUAGE",
    help="Language.",
)
@click.option(
    "--method",
    type=click.Choice(
        [
            "default",
            "paragraph",
            "paragraph-nltk-blank-line",
            "paragraph-nltk-text-tiling",
            "paragraph-phrasplit-regex",
            "paragraph-phrasplit-spacy",
            "sentence",
            "sentence-nltk-punkt-tab",
            "sentence-phrasplit-regex",
            "sentence-phrasplit-spacy",
        ]
    ),
    default="default",
    envvar="TOKENIZE_METHOD",
    help="Tokenize method.",
)
def tokenize(
    file: pathlib.Path,
    language: str,
    method: TTokenizeMethod,
) -> None:
    doc = Document(file, language=language)
    for i, tok in enumerate(doc.parse().tokenize(method), 1):
        print("========== #", i, " ==========", sep="")
        print()
        print(tok)
        print()


@cli.command(help="Harmonize two question-answer pairs via LLM.")
@click.argument(
    "examples",
    type=click.Path(  # type: ignore[type-var]
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        path_type=pathlib.Path,
    ),
)
@click.argument(
    "question1",
    type=click.Path(  # type: ignore[type-var]
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        path_type=pathlib.Path,
    ),
)
@click.argument(
    "question2",
    type=click.Path(  # type: ignore[type-var]
        exists=True,
        file_okay=True,
        dir_okay=False,
        readable=True,
        resolve_path=True,
        path_type=pathlib.Path,
    ),
)
@click.option(
    "--provider",
    type=str,
    default=_DEFAULT_PROVIDER,
    show_default=True,
    envvar="DZAI_PROVIDER",
    help=(
        f"LLM provider to use. "
        f"Supported: {', '.join(sorted(_PROVIDER_REGISTRY))}."
    ),
)
@click.option(
    "--model",
    type=str,
    required=True,
    envvar="DZAI_MODEL",
    help=(
        "Model name passed to the provider (e.g. 'deepseek-r1:14b'). "
        "Can also be set via the DZAI_MODEL environment variable."
    ),
)
@click.option(
    "--host",
    type=str,
    default=None,
    envvar="DZAI_HOST",
    help=(
        "Provider host URL. For lmstudio: http://localhost:1234 (default). "
        "For openai-compatible: full base_url including /v1 "
        "(e.g., http://localhost:11434/v1 for Ollama)."
    ),
)
@click.option(
    "--temperature",
    type=float,
    default=0.0,
    show_default=True,
    envvar="DZAI_TEMPERATURE",
    help="Sampling temperature (0.0 = deterministic).",
)
@click.option(
    "--max-retries",
    type=int,
    default=1,
    show_default=True,
    envvar="DZAI_MAX_RETRIES",
    help=(
        "Maximum correction retries when the LLM response cannot be "
        "parsed. Set to 0 to disable retries."
    ),
)
@click.option(
    "--format",
    "-f",
    "output_format",
    type=click.Choice(["plain", "json"]),
    default="plain",
    show_default=True,
    help=("Output format: plain (human-readable) or json (machine-readable)."),
)
def harmonization(
    examples: pathlib.Path,
    question1: pathlib.Path,
    question2: pathlib.Path,
    provider: str,
    model: str,
    host: str | None,
    temperature: float,
    max_retries: int,
    output_format: str,
) -> None:
    """Harmonize two question-answer pairs.

    EXAMPLES is a JSON file containing a list of labeled few-shot examples.
    QUESTION1 and QUESTION2 are JSON files each containing one question-answer
    pair to be compared.  All files are parsed as JSON regardless of extension.

    \b
    Example:
        dzai harmonization examples.json question1.json question2.json \\
            --model deepseek-r1:14b
        dzai harmonization examples.json q1.json q2.json --provider ollama \\
            --model deepseek-r1:14b --format json
    """
    # --- load inputs --------------------------------------------------------
    try:
        few_shot = load_examples(examples)
    except (FileNotFoundError, PermissionError, ValueError) as err:
        raise click.ClickException(
            f"Failed to load examples file: {err}"
        ) from err

    if not few_shot:
        click.echo(
            "Warning: examples file is empty — running in zero-shot mode. "
            "Classification accuracy may be reduced.",
            err=True,
        )

    try:
        pair1 = load_pair(question1)
    except (FileNotFoundError, PermissionError, ValueError) as err:
        raise click.ClickException(
            f"Failed to load question1 file: {err}"
        ) from err

    try:
        pair2 = load_pair(question2)
    except (FileNotFoundError, PermissionError, ValueError) as err:
        raise click.ClickException(
            f"Failed to load question2 file: {err}"
        ) from err

    # --- build provider -----------------------------------------------------
    llm_provider = _build_provider(provider, model, host)

    # --- run task -----------------------------------------------------------
    task = HarmonizationTask(
        provider=llm_provider,
        temperature=temperature,
        max_retries=max_retries,
    )
    try:
        result = task.harmonize(pair1=pair1, pair2=pair2, examples=few_shot)
    except ValueError as err:
        raise click.ClickException(
            f"Failed to parse LLM response: {err}"
        ) from err
    except Exception as err:
        raise click.ClickException(f"Harmonization failed: {err}") from err

    # --- format output ------------------------------------------------------
    rel_symbol = _RELATION_SYMBOLS[result.relation]

    if output_format == "json":
        output = {
            "relation": result.relation.value,
            "symbol": rel_symbol,
            "r1": pair1.answer,
            "r2": pair2.answer,
            "raw": result.raw_response,
        }
        click.echo(json.dumps(output, ensure_ascii=False, indent=2))
    else:
        click.echo(f'"{pair1.answer}" {rel_symbol} "{pair2.answer}"')


if __name__ == "__main__":
    cli()
