"""Alias of :mod:`apgi_framework.utils.dependency_checker`, which the wheel ships."""

import runpy
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

if __name__ == "__main__":
    runpy.run_module("apgi_framework.utils.dependency_checker", run_name="__main__")
else:
    from apgi_framework.utils import dependency_checker as _dependency_checker

    sys.modules[__name__] = _dependency_checker
