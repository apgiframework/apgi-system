"""Alias of :mod:`apgi_framework.utils.circuit_breaker`, which the wheel ships."""

import sys

from apgi_framework.utils import circuit_breaker as _circuit_breaker

# The same module object, so there is one registry whichever name is imported.
sys.modules[__name__] = _circuit_breaker
