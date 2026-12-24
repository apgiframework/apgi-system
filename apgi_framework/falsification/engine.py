"""Dispatcher that runs a named falsification test."""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, Optional


class FalsificationEngine:
    """Run a registered falsification test and keep its result.

    Only ``primary_test`` is registered. Its trials come from the neural signature
    simulators, so a result here checks the pipeline and says nothing about the theory.
    """

    def __init__(self) -> None:
        self.test_results: Dict[str, Any] = {}

    def run_falsification_test(self, test_name: str, parameters: Dict[str, Any]) -> Dict[str, Any]:
        """Run ``test_name``; ``parameters["n_trials"]`` sets the number of trials."""
        if test_name != "primary_test":
            raise ValueError(f"unknown falsification test: {test_name!r}")
        from .primary_falsification import PrimaryFalsificationTest

        outcome = PrimaryFalsificationTest().run_falsification_test(
            n_trials=int(parameters.get("n_trials", 100))
        )
        result_id = f"test_{uuid.uuid4().hex[:12]}"
        result = {
            "result_id": result_id,
            "test_name": test_name,
            "source": "simulated trials; not empirical data",
            "framework_falsified": bool(outcome.is_falsified),
            "confidence_level": float(outcome.confidence_level),
            "p_value": float(outcome.p_value),
            "effect_size": float(outcome.effect_size),
            "results": dict(vars(outcome)),
            "parameters": parameters,
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.test_results[result_id] = result
        return result

    def get_result(self, result_id: str) -> Optional[Dict[str, Any]]:
        """Get test result by ID."""
        return self.test_results.get(result_id)
