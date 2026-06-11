# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""Evaluation routes and data-loading logic."""

from __future__ import annotations

import json
import pathlib
import re

import flask

from ..task import (
    AnswerPairMatch,
    QuestionPairMatch,
    QuestionTheme,
    QuestionYesNo,
    QuestionYesNoStrict,
)
from ..typing import Any

#: Eval type specs — no directory, just identity and results class.
_EVAL_SPECS: list[dict[str, Any]] = [
    {'id': 'question-pair-match',
     'name': 'Question Pair Match',
     'results_class': QuestionPairMatch.Results},
    {'id': 'question-yes-no',
     'name': 'Question Yes/No',
     'results_class': QuestionYesNo.Results},
    {'id': 'question-yes-no-strict',
     'name': 'Question Yes/No Strict (basic)',
     'results_class': QuestionYesNoStrict.Results},
    {'id': 'question-theme',
     'name': 'Question Theme',
     'results_class': QuestionTheme.Results},
    {'id': 'question-theme-more-themes',
     'name': 'Question Theme (More Themes)',
     'results_class': QuestionTheme.Results},
    {'id': 'answer-pair-match',
     'name': 'Answer Pair Match',
     'results_class': AnswerPairMatch.Results},
]

#: Fast lookup by id.
_SPEC_BY_ID: dict[str, Any] = {s['id']: s for s in _EVAL_SPECS}

#: In-memory configuration — reset on server restart.
_state: dict[str, Any] = {
    'evals_dir': None,   # pathlib.Path | None
    'mappings': {},      # spec_id → runs_dir_name (str)
}

_FILENAME_RE = re.compile(
    r'^(?P<provider>.+?)-(?P<model>.*?)-(?P<lang>pt|en)-(?P<ex>ex|noex)$')


def _list_runs_dirs(evals_dir: pathlib.Path) -> list[str]:
    """Return sorted list of *.runs subdirectory names inside *evals_dir*."""
    if not evals_dir.exists():
        return []
    return sorted(
        p.name for p in evals_dir.iterdir()
        if p.is_dir() and p.name.endswith('.runs')
    )


def _load_eval_dir(
        results_class: Any,
        runs_dir: pathlib.Path,
) -> list[dict[str, Any]]:
    """Load all JSON results from a .runs directory and return metric rows."""
    entries = []
    for json_path in sorted(runs_dir.glob('*.json')):
        m = _FILENAME_RE.match(json_path.stem)
        if m is None:
            continue
        try:
            res = results_class.of_json(
                json_path.read_text(encoding='utf-8'))
        except Exception:
            continue
        if not res.output or not res.has_ground_truth:
            continue
        n_labels = len(res.labels)
        average = 'binary' if n_labels == 2 else 'weighted'
        try:
            entries.append({
                'provider': m.group('provider'),
                'model': m.group('model'),
                'language': m.group('lang'),
                'examples': m.group('ex') == 'ex',
                'count': len(res.output),
                'success_count': sum(
                    1 for t in res.output if t.output is not None),
                'error_count': sum(
                    1 for t in res.output if t.error is not None),
                'accuracy': round(res.accuracy_score(), 4),
                'precision': round(
                    res.precision_score(average=average), 4),
                'recall': round(
                    res.recall_score(average=average), 4),
                'f1': round(res.f1_score(average=average), 4),
            })
        except Exception:
            continue
    entries.sort(key=lambda x: x['f1'], reverse=True)
    return entries


def _build_chart_data(
        entries: list[dict[str, Any]],
) -> tuple[list[str], list[dict[str, Any]]]:
    """Build Chart.js labels and datasets from metric entries."""
    chart_labels = [
        f"{e['model']} ({e['language']}"
        + (', +ex' if e['examples'] else '') + ')'
        for e in entries
    ]
    metrics = ['f1', 'accuracy', 'precision', 'recall']
    colors = ['#2563eb', '#059669', '#d97706', '#7c3aed']
    datasets = [
        {
            'label': metric.upper(),
            'data': [e[metric] for e in entries],
            'backgroundColor': color,
        }
        for metric, color in zip(metrics, colors)
    ]
    return chart_labels, datasets


def build_evals_data() -> list[dict[str, Any]]:
    """Build the full eval data structure for the template.

    Returns one entry per spec regardless of mapping status.
    Unmapped specs have empty entries/chart data and ``mapped=False``.
    """
    evals_dir = _state['evals_dir']
    sections = []
    for spec in _EVAL_SPECS:
        runs_dir_name = _state['mappings'].get(spec['id'])
        entries: list[dict[str, Any]] = []
        chart_labels: list[str] = []
        datasets: list[dict[str, Any]] = []

        if evals_dir and runs_dir_name:
            runs_dir = evals_dir / runs_dir_name
            if runs_dir.exists():
                entries = _load_eval_dir(spec['results_class'], runs_dir)
                if entries:
                    chart_labels, datasets = _build_chart_data(entries)

        sections.append({
            'id': spec['id'],
            'name': spec['name'],
            'mapped': runs_dir_name is not None,
            'run_dir': runs_dir_name or '',
            'entries': entries,
            'chart_labels': chart_labels,
            'datasets': datasets,
        })
    return sections


def register_routes(app: flask.Flask) -> None:
    """Register evaluation routes on *app*."""
    @app.route('/evals')
    def evals() -> str:
        sections = build_evals_data()
        evals_dir = _state['evals_dir']
        return flask.render_template(
            'evals.html',
            sections=sections,
            sections_json=json.dumps(sections),
            evals_dir=str(evals_dir) if evals_dir else '',
            runs_dirs=_list_runs_dirs(evals_dir) if evals_dir else [],
        )

    @app.route('/evals/configure', methods=['POST'])
    def evals_configure() -> flask.Response:
        """Set the root evals directory and reset all mappings."""
        data = flask.request.get_json(force=True) or {}
        dir_str = (data.get('dir') or '').strip()
        if not dir_str:
            return flask.jsonify({'error': 'Caminho não informado'}), 400
        path = pathlib.Path(dir_str)
        if not path.exists() or not path.is_dir():
            return flask.jsonify({'error': 'Pasta não encontrada'}), 400
        _state['evals_dir'] = path
        _state['mappings'] = {}
        return flask.jsonify({'ok': True})

    @app.route('/evals/map', methods=['POST'])
    def evals_map() -> flask.Response:
        """Associate an eval spec with a .runs directory."""
        data = flask.request.get_json(force=True) or {}
        spec_id = data.get('spec_id', '')
        runs_dir_name = data.get('runs_dir', '')

        if spec_id not in _SPEC_BY_ID:
            return flask.jsonify({'error': f'Unknown spec: {spec_id}'}), 400

        evals_dir = _state['evals_dir']
        if not evals_dir:
            return flask.jsonify({'error': 'Pasta base não configurada'}), 400

        runs_path = evals_dir / runs_dir_name
        if not runs_path.exists():
            return flask.jsonify({'error': 'Pasta não encontrada'}), 404

        _state['mappings'][spec_id] = runs_dir_name
        return flask.jsonify({'ok': True})

    @app.route('/evals/confusion-matrix')
    def evals_confusion_matrix() -> flask.Response:
        """Return confusion matrix data for a single eval run as JSON."""
        run_dir_name = flask.request.args.get('dir', '')
        run_file = flask.request.args.get('file', '')

        # Resolve results class from current mappings.
        spec_id = next(
            (sid for sid, dname in _state['mappings'].items()
             if dname == run_dir_name),
            None,
        )
        if spec_id is None:
            return flask.jsonify(
                {'error': f'Unknown run dir: {run_dir_name}'}), 400

        evals_dir = _state['evals_dir']
        if not evals_dir:
            return flask.jsonify({'error': 'Pasta base não configurada'}), 400

        json_path = evals_dir / run_dir_name / (run_file + '.json')
        if not json_path.exists():
            return flask.jsonify({'error': 'File not found'}), 404

        results_class = _SPEC_BY_ID[spec_id]['results_class']
        try:
            res = results_class.of_json(
                json_path.read_text(encoding='utf-8'))
        except Exception as exc:
            return flask.jsonify({'error': str(exc)}), 500

        if not res.output or not res.has_ground_truth:
            return flask.jsonify(
                {'error': 'No ground-truth data available'}), 400

        labels = list(res.labels)
        matrix = res.confusion_matrix().tolist()
        return flask.jsonify({'labels': labels, 'matrix': matrix})
