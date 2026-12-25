"""Entropy production and thermodynamic tracking."""

from typing import Any, Dict

from ..ssot import core as ssot


class EntropyTracker:
    """Counts model events and reports the Landauer bound that goes with them.

    Two quantities are kept apart:

    - ``entropy_proxy``: an arbitrary-unit activity index, one unit per spike and
      ``ignition_units`` per ignition. It is not a thermodynamic entropy.
    - ``landauer_bound_joules``: ``bits_erased * k_B * T * ln 2`` at 310 K (SSOT v1.2). It
      counts one erased bit per spike, an assumption of this model, and is a lower bound
      on dissipation rather than an estimate of the energy used.

    Configuration (``thermodynamic`` section):

    - ``landauer_constant``: joules per bit; default ``k_B * 310 K * ln 2``.
    - ``ignition_units``: proxy units added per ignition; default 10.

    Examples
    --------
    >>> tracker = EntropyTracker({})
    >>> result = tracker.update(num_spikes=50, ignition=True)
    >>> print(f"{result['entropy_proxy']:.0f} {result['landauer_bound_joules']:.2e}")
    60 1.48e-19
    """

    def __init__(self, config: Dict[str, Any]):
        self.config = config.get("thermodynamic", {})
        self.landauer_constant = float(self.config.get("landauer_constant", ssot.landauer()))
        self.ignition_units = float(self.config.get("ignition_units", 10.0))

        self.entropy_proxy = 0.0
        self.bits_erased = 0.0

    def update(
        self, num_spikes: int = 0, ignition: bool = False, dt: float = 1.0
    ) -> Dict[str, Any]:
        """Add one timestep of activity and return the running statistics.

        ``dt`` is accepted for interface compatibility and is not used.
        """
        self.bits_erased += num_spikes
        self.entropy_proxy += num_spikes + (self.ignition_units if ignition else 0.0)
        return self.get_statistics()

    def get_statistics(self) -> Dict[str, Any]:
        """Return the activity proxy, the bit count and the Landauer bound in joules."""
        return {
            "entropy_proxy": float(self.entropy_proxy),
            "bits_erased": float(self.bits_erased),
            "landauer_bound_joules": float(self.bits_erased * self.landauer_constant),
        }

    def reset(self) -> None:
        self.entropy_proxy = 0.0
        self.bits_erased = 0.0
