"""Threshold-crossing analysis. Re-exports the SomaticAgent of the engines package."""

import numpy as np

from ...engines.models_engine import SomaticAgent

__all__ = ["PhaseTransitionAnalyzer", "SomaticAgent"]


class PhaseTransitionAnalyzer:
    """Analyzes phase transitions in APGI consciousness experiments.

    Provides methods for detecting phase transitions and analyzing
    transition dynamics between conscious and unconscious states.
    """

    def __init__(self, data: np.ndarray):
        """Initialize PhaseTransitionAnalyzer.

        Args:
            data: Neural or behavioral data to analyze
        """
        self.data = data

    def detect_transitions(self, threshold: float = 0.5) -> np.ndarray:
        """Detect phase transitions based on energy threshold.

        Args:
            threshold: Energy threshold for transition detection

        Returns:
            Boolean array, true where the signal crosses the threshold in either direction
        """
        above = np.asarray(self.data, dtype=float) > threshold
        crossings = np.zeros(above.shape, dtype=bool)
        crossings[1:] = above[1:] != above[:-1]
        return crossings

    def analyze_transition_dynamics(self, threshold: float = 0.5) -> dict:
        """Transitions per sample, and the mean number of samples between transitions.

        Returns:
            Dictionary with transition statistics; the interval is None below two transitions
        """
        crossings = self.detect_transitions(threshold)
        indices = np.flatnonzero(crossings)
        return {
            "n_transitions": int(indices.size),
            "transition_frequency": float(crossings.mean()) if crossings.size else 0.0,
            "mean_interval_samples": (float(np.diff(indices).mean()) if indices.size > 1 else None),
        }
