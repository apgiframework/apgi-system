"""Surprise dynamics of the APGI v1.2 core under synthetic input."""

from dataclasses import dataclass
from typing import Any, Dict, Optional

import numpy as np

from apgi_framework.ssot.experiments import simulate_session


@dataclass
class SurpriseDynamicsResult:
    """Result of surprise dynamics analysis."""

    mean_surprise: float
    surprise_variance: float
    ignition_fraction: float
    ignition_events: np.ndarray
    total_surprise: np.ndarray
    dynamic_threshold: np.ndarray


class SurpriseDynamicsAnalyzer:
    """Summarize the accumulated signal, the threshold and the ignition events."""

    def analyze_surprise_dynamics(
        self, data: Optional[Dict[str, Any]] = None, duration_s: float = 30.0, seed: int = 0
    ) -> SurpriseDynamicsResult:
        """Analyze a session.

        Args:
            data: Mapping with ``signal``, ``threshold`` and ``ignition`` traces of equal
                length. Without it, a seeded synthetic session is simulated.
            duration_s: Length of the simulated session.
            seed: Seed of the simulated session.
        """
        session = data or simulate_session(duration_s=duration_s, seed=seed)
        signal, threshold, ignition = (
            np.asarray(session[key], dtype=float) for key in ("signal", "threshold", "ignition")
        )
        if not signal.size or not signal.shape == threshold.shape == ignition.shape:
            raise ValueError("signal, threshold and ignition must be non-empty and equally long")
        return SurpriseDynamicsResult(
            mean_surprise=float(signal.mean()),
            surprise_variance=float(signal.var()),
            ignition_fraction=float(ignition.mean()),
            ignition_events=ignition.astype(bool),
            total_surprise=signal,
            dynamic_threshold=threshold,
        )


def main() -> None:
    """Plot one synthetic session."""
    import matplotlib.pyplot as plt

    result = SurpriseDynamicsAnalyzer().analyze_surprise_dynamics()
    events = np.flatnonzero(result.ignition_events)
    plt.figure(figsize=(10, 6))
    plt.plot(result.total_surprise, label="S (accumulated signal)")
    plt.plot(result.dynamic_threshold, label="θ (threshold)")
    plt.scatter(events, result.total_surprise[events], color="red", label="Ignition")
    plt.xlabel("Step")
    plt.title("APGI v1.2 core, synthetic input")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    main()
