# Copyright (C) 2026 PUC-Rio/PUC-Behring Institute for AI
# SPDX-License-Identifier: Apache-2.0

"""In-package prompt templates for dzai tasks.

This package contains JSON prompt templates distributed with the library.
Templates are loaded at runtime via :mod:`importlib.resources`, which works
correctly across all installation methods (editable installs, wheels, zipapps).

SRP Compliance:
    This package is a pure data layer — no logic lives here.
    All rendering logic is in the task modules that consume these templates.
"""

from __future__ import annotations
