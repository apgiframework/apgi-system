# APGI v1.2 Equation Reference

The minimal single-scale core of APGI v1.2 as this repository implements it. The authority is the
APGI Single Source of Truth (SSOT) v1.2
([10.5281/zenodo.25024109](https://doi.org/10.5281/zenodo.25024109)). Every equation below has one
implementation, in `apgi_framework/ssot/core.py`, and the engines call it. Time is in seconds. S and θ
share one arbitrary unit (AU).

## Signal

| ID | Equation |
| --- | --- |
| EQ-STD-1 | z = (ε − μ_ref) / (σ_ref + ε_stab). The reference statistics exclude the current ε |
| EQ-PREC-2 | Π = clip(1 / (Σ + ε_stab), 0.1, 10) |
| EQ-PREC-SM-1 | Πⁱ_eff = clip(g_NE · Πⁱ · exp(β_SM · M̂), 0.1, 10), M̂ ∈ [−2, 2] |
| EQ-DRIVE-1 | S_inst = Πᵉ_rel(\|zᵉ\| − m₀) + Πⁱ_rel(\|zⁱ_eff\| − m₀), m₀ = √(2/π) |
| EQ-LEAK-1 | S ← (1 − λ_S)S + λ_S · S_inst, λ_S = 1 − exp(−dt/τ_S) |

The drive is centered and signed. Without a stimulus its mean is 0, and S can be negative. It is never
rectified.

## Ignition

| ID | Equation |
| --- | --- |
| EQ-IGN-1 | Hard-threshold limit: ignition when S > θ_eff (strict) |
| EQ-IGN-2 | B_t = σ(γ_sig(S − θ_eff)) |
| EQ-HAZARD-1 | P(ignition within dt) = 1 − exp(−r_max · B_t · dt) |
| EQ-RESET-1 | On an ignition, once: S ← ρ_retain · S |
| EQ-REF-1 | r ← r · exp(−dt/τ_ref) + δ_ref · B |

B_t is a propensity. Drawing an ignition with probability B_t in every step would make the result depend
on the step size, so the code draws from EQ-HAZARD-1.

## Threshold

| ID | Equation |
| --- | --- |
| EQ-COST-1 | C = c₁S + c₂B(t−1) |
| EQ-VAL-1 | V = v₁\|zᵉ\| + v₂\|zⁱ_eff\| |
| EQ-ALLO-1 | θ ← max(0, θ₀ + (θ + η_θ(C − V) + δ_reset · B − θ₀)exp(−dt/τ_θ)) |
| EQ-THEFF-1 | θ_eff = θ(1 + γ_NE · g_NE) × (cross-level gate) + r + β_5HT − u_urg |

θ_eff is a read-out and is never written back to θ. θ has a floor of 0 and no ceiling. The band
[0.25, 0.85] applies to the setpoint θ₀; θ is not clipped to it. \|γ_NE\| · g_NE ≤ 0.5, and γ_NE has no
default sign.

## Defaults and operating point

| Quantity | Default | Range |
| --- | --- | --- |
| dt | 0.01 s | dt ≤ min(τ)/10 |
| τ_S | 0.3 s | 0.2–0.5 s |
| θ₀ | 0.35 AU | 0.25–0.85 AU |
| τ_θ | 20 s | 10–30 s |
| γ_sig | 5 /AU | 2–7.5 /AU |
| ρ_retain | 0.3 | 0.1–0.5 |
| β_SM | declared per run | 0.1–1.2 (waking 0.3–0.8) |
| r_max | 1 /s | fitted |

Runs reported as model predictions use the declared design operating point OP-V12: γ_sig = 7.5,
θ₀ = 0.62 and r_max = 10 /s. These are design values, not estimates from data.

## Energy bridge

κ is in ATP/bit and has no calibrated value. `None` means uncalibrated, and functions that need κ require
it from the caller. κ never sets the steepness of ignition. See
[the metabolic layer](../VIRTUAL-METABOLIC-LAYER.md).

## Example

```python
from apgi_framework.ssot import core

theta = 0.62
B = core.ignition_prob(7.5, S=0.62, theta=theta)     # 0.5 at S = theta
p = core.hazard_prob(r_max=10.0, propensity=B, dt=0.01)
```
