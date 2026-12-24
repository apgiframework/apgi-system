"""Ignition propensity as a function of signal, threshold and steepness."""

from typing import Union

import numpy as np

from apgi_framework.ssot import core


def ignition_probability(
    S_t: Union[float, np.ndarray], theta_t: float, alpha: float
) -> Union[float, np.ndarray]:
    """Ignition propensity B_t = sigmoid(alpha * (S_t - theta_t)), EQ-IGN-2."""
    result: Union[float, np.ndarray] = core.ignition_prob(alpha, S_t, theta_t)
    return result


def main() -> None:
    """Plot the effect of the threshold and of the steepness over their v1.2 ranges."""
    import matplotlib.pyplot as plt

    signal = np.linspace(-1.0, 2.0, 300)
    _, (left, right) = plt.subplots(1, 2, figsize=(11, 4))
    for theta in (0.25, 0.35, 0.62, 0.85):
        left.plot(signal, ignition_probability(signal, theta, 5.0), label=f"θ = {theta}")
    for alpha in (2.0, 5.0, 7.5):
        right.plot(signal, ignition_probability(signal, 0.35, alpha), label=f"γ_sig = {alpha}")
    for ax in (left, right):
        ax.set_xlabel("S")
        ax.set_ylabel("Ignition propensity")
        ax.legend()
    plt.show()


if __name__ == "__main__":
    main()
