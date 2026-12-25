"""Canonical APGI SSOT v1.2 equations. See :mod:`apgi_framework.ssot.core`."""

from . import core
from .core import CORE_DEFAULTS, M0, OP_V12, SSOT_VERSION, core_state, core_step, run_core

__all__ = [
    "CORE_DEFAULTS",
    "M0",
    "OP_V12",
    "SSOT_VERSION",
    "core",
    "core_state",
    "core_step",
    "run_core",
]
