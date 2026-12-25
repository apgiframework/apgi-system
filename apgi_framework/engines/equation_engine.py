"""Trial-level APGI equations (SSOT v1.2 EQ-DRIVE-1 and EQ-IGN-1).

- Drive: S_inst = Pi_e/Pibar_e (|z_e| - m0) + g Pi_i/Pibar_i (|z_i| - m0), m0 = sqrt(2/pi)
- Propensity: B = sigma(gamma_sig (S - theta))

The drive is signed. Its stimulus-free mean is zero, so S and theta share a scale whose
origin is "no surprise beyond baseline noise". The propensity is not a per-step firing
probability; :meth:`APGIEquation.calculate_hazard_probability` converts it for a duration.
The full state-space pipeline is in :mod:`apgi_framework.ssot.core`.
"""

import logging
from typing import TYPE_CHECKING, Any, Dict, Optional, Union

import numpy as np

from apgi_framework.config.constants import ModelConstants
from apgi_framework.exceptions import MathematicalError
from apgi_framework.ssot import core as ssot

if TYPE_CHECKING:
    from .precision_engine import PrecisionCalculator
    from .prediction_error_engine import PredictionErrorProcessor
    from .somatic_marker_engine import ContextType, SomaticMarkerEngine
    from .threshold_engine import ThresholdManager
else:
    from .precision_engine import PrecisionCalculator
    from .prediction_error_engine import PredictionErrorProcessor
    from .somatic_marker_engine import SomaticMarkerEngine
    from .threshold_engine import ThresholdManager

#: gamma_sig (SSOT v1.2 section 19).
DEFAULT_STEEPNESS: float = ssot.CORE_DEFAULTS["gamma_sig"]


class APGIEquation:
    """Core implementation of the APGI ignition threshold equation.

    This class provides methods for calculating precision-weighted drive
    and the ignition propensity (APGI SSOT v1.2).
    Integrates with PrecisionCalculator, PredictionErrorProcessor,
    SomaticMarkerEngine, and ThresholdManager for complete functionality.
    """

    def __init__(
        self,
        precision_calculator: Optional["PrecisionCalculator"] = None,
        prediction_error_processor: Optional["PredictionErrorProcessor"] = None,
        somatic_marker_engine: Optional["SomaticMarkerEngine"] = None,
        threshold_manager: Optional["ThresholdManager"] = None,
        numerical_stability: bool = True,
        max_sigmoid_input: Optional[float] = None,
    ):
        """Initialize the APGI equation calculator with integrated components.

        Args:
            precision_calculator: Calculator for precision values (Πₑ, Πᵢ)
            prediction_error_processor: Processor for prediction errors (εₑ, εᵢ)
            somatic_marker_engine: Engine for somatic marker gain (M_{c,a})
            threshold_manager: Manager for dynamic threshold (θₜ)
            numerical_stability: Whether to apply numerical stability measures
            max_sigmoid_input: Maximum input value for sigmoid to prevent overflow
        """
        self.numerical_stability = numerical_stability
        self._max_sigmoid_input = (
            max_sigmoid_input
            if max_sigmoid_input is not None
            else ModelConstants.DEFAULT_MAX_SIGMOID_INPUT
        )

        # Integrated components
        self.precision_calculator = precision_calculator
        self.prediction_error_processor = prediction_error_processor
        self.somatic_marker_engine = somatic_marker_engine
        self.threshold_manager = threshold_manager

        # Initialize logger
        self.logger = logging.getLogger(__name__)

    def calculate_surprise(
        self,
        extero_error: float,
        intero_error: float,
        extero_precision: float,
        intero_precision: float,
        somatic_gain: float = 1.0,
        extero_precision_ref: float = 1.0,
        intero_precision_ref: float = 1.0,
    ) -> float:
        """Return the centered, signed drive S_inst (EQ-DRIVE-1).

        Args:
            extero_error: Standardized exteroceptive error z_e
            intero_error: Standardized interoceptive error z_i
            extero_precision: Exteroceptive precision
            intero_precision: Interoceptive precision before the somatic gain
            somatic_gain: exp(beta_SM * M_hat)
            extero_precision_ref: Reference precision Pibar_e
            intero_precision_ref: Reference precision Pibar_i

        Returns:
            Drive in AU. Negative when both errors are below the noise expectation m0.

        Raises:
            MathematicalError: If a precision, reference or gain is not positive, or if an
                input is not finite.
        """
        for name, value in (
            ("Exteroceptive precision", extero_precision),
            ("Interoceptive precision", intero_precision),
            ("Somatic marker gain", somatic_gain),
            ("Exteroceptive reference precision", extero_precision_ref),
            ("Interoceptive reference precision", intero_precision_ref),
        ):
            if value <= 0:
                raise MathematicalError(f"{name} must be positive")

        surprise = float(
            ssot.drive(
                extero_precision / extero_precision_ref,
                extero_error,
                intero_precision * somatic_gain / intero_precision_ref,
                intero_error,
            )
        )
        if not np.isfinite(surprise):
            raise MathematicalError("Surprise is not finite; check the inputs")
        return surprise

    def calculate_ignition_probability(
        self,
        surprise: Union[float, np.ndarray],
        threshold: float,
        steepness: float = DEFAULT_STEEPNESS,
    ) -> Union[float, np.ndarray]:
        """Return the propensity B = sigma(gamma_sig (S - theta)) (EQ-IGN-1).

        Args:
            surprise: Signal S, scalar or array
            threshold: Ignition threshold theta
            steepness: Sigmoid gain gamma_sig

        Raises:
            MathematicalError: If steepness is not positive.
        """
        if steepness <= 0:
            raise MathematicalError("Steepness parameter must be positive")
        if not isinstance(surprise, (float, int, np.ndarray)):
            raise TypeError(
                f"surprise must be float, int, or np.ndarray, got {type(surprise).__name__}"
            )

        sigmoid_input = steepness * (surprise - threshold)
        if self.numerical_stability:
            sigmoid_input = np.clip(
                sigmoid_input, -self._max_sigmoid_input, self._max_sigmoid_input
            )

        probability = self._logistic_sigmoid(sigmoid_input)
        return probability if isinstance(probability, np.ndarray) else float(probability)

    def calculate_hazard_probability(
        self, probability: float, duration_s: float, r_max: float = ssot.CORE_DEFAULTS["r_max"]
    ) -> float:
        """Return the chance of ignition within ``duration_s`` (EQ-HAZARD-1).

        Args:
            probability: Propensity from :meth:`calculate_ignition_probability`
            duration_s: Duration in seconds
            r_max: Maximal ignition rate, 1/s
        """
        if duration_s < 0 or r_max < 0:
            raise MathematicalError("Duration and r_max must be non-negative")
        return float(ssot.hazard_prob(r_max, probability, duration_s))

    def is_ignition_triggered(
        self,
        surprise: float,
        threshold: float,
        steepness: float = DEFAULT_STEEPNESS,
        probability_threshold: float = 0.5,
    ) -> bool:
        """Apply the deterministic rule: ignite when the propensity exceeds the criterion.

        With the default criterion of 0.5 this is S > theta. Equality does not ignite.

        Args:
            surprise: Total precision-weighted surprise
            threshold: Ignition threshold
            steepness: Sigmoid steepness parameter
            probability_threshold: Criterion the propensity must exceed (default 0.5)

        Returns:
            True if ignition is triggered, False otherwise
        """
        probability = self.calculate_ignition_probability(surprise, threshold, steepness)
        # Handle both scalar and array cases
        if isinstance(probability, np.ndarray):
            return bool(np.any(probability > probability_threshold))
        else:
            return bool(probability > probability_threshold)

    def _logistic_sigmoid(self, x: Union[float, np.ndarray]) -> Union[float, np.ndarray]:
        """Compute logistic sigmoid function with numerical stability.

        σ(x) = 1 / (1 + exp(-x))

        Args:
            x: Input value(s)

        Returns:
            Sigmoid output(s)
        """
        # Use numerically stable implementation
        # For x >= 0: σ(x) = 1 / (1 + exp(-x))
        # For x < 0: σ(x) = exp(x) / (1 + exp(x))

        if isinstance(x, np.ndarray):
            result = np.zeros_like(x)
            positive_mask = x >= 0
            negative_mask = ~positive_mask

            if np.any(positive_mask):
                result[positive_mask] = 1.0 / (1.0 + np.exp(-x[positive_mask]))
            if np.any(negative_mask):
                exp_x = np.exp(x[negative_mask])
                result[negative_mask] = exp_x / (1.0 + exp_x)

            return result
        else:
            if x >= 0:
                return float(1.0 / (1.0 + np.exp(-x)))
            else:
                exp_x = np.exp(x)
                return float(exp_x / (1.0 + exp_x))

    def calculate_full_equation(
        self,
        extero_error: float,
        intero_error: float,
        extero_precision: float,
        intero_precision: float,
        threshold: float,
        steepness: float = DEFAULT_STEEPNESS,
        somatic_gain: float = 1.0,
    ) -> tuple[float, float]:
        """Calculate both surprise and ignition probability in one call.

        Args:
            extero_error: Exteroceptive prediction error
            intero_error: Interoceptive prediction error
            extero_precision: Exteroceptive precision
            intero_precision: Interoceptive precision
            threshold: Ignition threshold
            steepness: Sigmoid steepness parameter
            somatic_gain: Somatic marker gain

        Returns:
            Tuple of (surprise, ignition_probability)
        """
        surprise = self.calculate_surprise(
            extero_error, intero_error, extero_precision, intero_precision, somatic_gain
        )

        probability = self.calculate_ignition_probability(surprise, threshold, steepness)

        # Ensure we return float types as specified in the signature
        surprise_float = (
            float(surprise) if isinstance(surprise, (float, int)) else float(np.mean(surprise))
        )
        probability_float = (
            float(probability)
            if isinstance(probability, (float, int))
            else float(np.mean(probability))
        )

        return surprise_float, probability_float

    def calculate_integrated_surprise(
        self,
        raw_extero_error: float,
        raw_intero_error: float,
        extero_variance: float,
        intero_variance: float,
        context: Optional["ContextType"] = None,
        arousal: float = 1.0,
        valence: float = 0.0,
        stakes: float = 1.0,
    ) -> float:
        """Calculate surprise using integrated components for full processing pipeline.

        Args:
            raw_extero_error: Raw exteroceptive prediction error
            raw_intero_error: Raw interoceptive prediction error
            extero_variance: Variance for exteroceptive precision calculation
            intero_variance: Variance for interoceptive precision calculation
            context: Contextual situation for somatic marker
            arousal: Arousal level for somatic marker and threshold
            valence: Emotional valence for somatic marker
            stakes: Situational stakes for somatic marker

        Returns:
            Total precision-weighted surprise

        Raises:
            MathematicalError: If required components are not available
        """
        if not all(
            [
                self.precision_calculator,
                self.prediction_error_processor,
                self.somatic_marker_engine,
            ]
        ):
            raise MathematicalError("Required components not available for integrated calculation")

        # Process prediction errors
        processed_extero_error = (
            self.prediction_error_processor.process_exteroceptive_error(  # type: ignore
                raw_extero_error
            )
        )
        processed_intero_error = (
            self.prediction_error_processor.process_interoceptive_error(  # type: ignore
                raw_intero_error
            )
        )

        # Calculate precisions
        extero_precision = self.precision_calculator.calculate_exteroceptive_precision(  # type: ignore
            extero_variance
        )
        intero_precision = self.precision_calculator.calculate_interoceptive_precision(  # type: ignore
            intero_variance, arousal=arousal
        )

        # Calculate somatic marker gain
        from .somatic_marker_engine import ContextType

        context_enum = context if context is not None else ContextType.NEUTRAL
        somatic_gain = self.somatic_marker_engine.calculate_somatic_gain(  # type: ignore
            context=context_enum, arousal=arousal, valence=valence, stakes=stakes
        )

        # Calculate final surprise
        return self.calculate_surprise(
            extero_error=float(processed_extero_error),
            intero_error=float(processed_intero_error),
            extero_precision=extero_precision,
            intero_precision=intero_precision,
            somatic_gain=somatic_gain,
        )

    def calculate_integrated_ignition_probability(
        self,
        raw_extero_error: float,
        raw_intero_error: float,
        extero_variance: float,
        intero_variance: float,
        context: Optional["ContextType"] = None,
        arousal: float = 1.0,
        valence: float = 0.0,
        stakes: float = 1.0,
        steepness: float = DEFAULT_STEEPNESS,
    ) -> tuple[float, float]:
        """Calculate both surprise and ignition probability using integrated components.

        Args:
            raw_extero_error: Raw exteroceptive prediction error
            raw_intero_error: Raw interoceptive prediction error
            extero_variance: Variance for exteroceptive precision calculation
            intero_variance: Variance for interoceptive precision calculation
            context: Contextual situation
            arousal: Arousal level
            valence: Emotional valence
            stakes: Situational stakes
            steepness: Sigmoid steepness parameter

        Returns:
            Tuple of (surprise, ignition_probability)

        Raises:
            MathematicalError: If required components are not available
        """
        if not self.threshold_manager:
            raise MathematicalError("ThresholdManager not available for integrated calculation")

        # Calculate surprise using integrated components
        surprise = self.calculate_integrated_surprise(
            raw_extero_error=raw_extero_error,
            raw_intero_error=raw_intero_error,
            extero_variance=extero_variance,
            intero_variance=intero_variance,
            context=context,
            arousal=arousal,
            valence=valence,
            stakes=stakes,
        )

        # Get current threshold from threshold manager
        from .somatic_marker_engine import ContextType

        context_enum = context if context is not None else ContextType.NEUTRAL
        current_threshold = self.threshold_manager.get_current_threshold(
            context=context_enum, arousal=arousal
        )

        # Calculate ignition probability
        probability = self.calculate_ignition_probability(
            surprise=surprise, threshold=current_threshold, steepness=steepness
        )

        # Ensure we return float types as specified in the signature
        surprise_float = (
            float(surprise) if isinstance(surprise, (float, int)) else float(np.mean(surprise))
        )
        probability_float = (
            float(probability)
            if isinstance(probability, (float, int))
            else float(np.mean(probability))
        )

        return surprise_float, probability_float

    def update_threshold_from_ignition(
        self, ignition_occurred: bool, context: Optional["ContextType"] = None
    ) -> float:
        """Update threshold based on ignition outcome using integrated ThresholdManager.

        Args:
            ignition_occurred: Whether ignition occurred in the last trial
            context: Current contextual situation

        Returns:
            Updated threshold value

        Raises:
            MathematicalError: If ThresholdManager is not available
        """
        if not self.threshold_manager:
            raise MathematicalError("ThresholdManager not available for threshold update")

        from .somatic_marker_engine import ContextType

        context_enum = context if context is not None else ContextType.NEUTRAL

        return self.threshold_manager.update_threshold(
            ignition_occurred=ignition_occurred, context=context_enum
        )

    def validate_integrated_components(self) -> Dict[str, Any]:
        """Validate that all integrated components are properly configured and compatible.

        Returns:
            Dictionary with detailed validation results for each component
        """
        validation_results: Dict[str, Any] = {
            "precision_calculator": {
                "available": self.precision_calculator is not None,
                "configured": False,
                "compatible": False,
                "errors": [],
            },
            "prediction_error_processor": {
                "available": self.prediction_error_processor is not None,
                "configured": False,
                "compatible": False,
                "errors": [],
            },
            "somatic_marker_engine": {
                "available": self.somatic_marker_engine is not None,
                "configured": False,
                "compatible": False,
                "errors": [],
            },
            "threshold_manager": {
                "available": self.threshold_manager is not None,
                "configured": False,
                "compatible": False,
                "errors": [],
            },
            "overall_valid": False,
            "warnings": [],
            "recommendations": [],
        }

        # Validate precision calculator
        if self.precision_calculator is not None:
            try:
                # Check if precision calculator has required methods
                required_methods = [
                    "calculate_exteroceptive_precision",
                    "calculate_interoceptive_precision",
                ]
                for method in required_methods:
                    if not hasattr(self.precision_calculator, method):
                        validation_results["precision_calculator"]["errors"].append(
                            f"Missing required method: {method}"
                        )
                    else:
                        validation_results["precision_calculator"]["configured"] = True

                # Test basic functionality
                test_precision = self.precision_calculator.calculate_exteroceptive_precision(1.0)
                if not isinstance(test_precision, (int, float)) or test_precision <= 0:
                    validation_results["precision_calculator"]["errors"].append(
                        "Invalid precision calculation result"
                    )
                else:
                    validation_results["precision_calculator"]["compatible"] = True

            except Exception as e:
                validation_results["precision_calculator"]["errors"].append(
                    f"Configuration test failed: {str(e)}"
                )
        else:
            validation_results["warnings"].append(
                "Precision calculator not available - using default values"
            )
            validation_results["recommendations"].append(
                "Install precision calculator for accurate precision-weighted calculations"
            )

        # Validate prediction error processor
        if self.prediction_error_processor is not None:
            try:
                required_methods = [
                    "process_exteroceptive_error",
                    "process_interoceptive_error",
                ]
                for method in required_methods:
                    if not hasattr(self.prediction_error_processor, method):
                        validation_results["prediction_error_processor"]["errors"].append(
                            f"Missing required method: {method}"
                        )
                    else:
                        validation_results["prediction_error_processor"]["configured"] = True

                # Test basic functionality
                test_error = self.prediction_error_processor.process_exteroceptive_error(1.0)
                if not isinstance(test_error, (int, float)):
                    validation_results["prediction_error_processor"]["errors"].append(
                        "Invalid error calculation result"
                    )
                else:
                    validation_results["prediction_error_processor"]["compatible"] = True

            except Exception as e:
                validation_results["prediction_error_processor"]["errors"].append(
                    f"Configuration test failed: {str(e)}"
                )
        else:
            validation_results["warnings"].append(
                "Prediction error processor not available - using default calculations"
            )

        # Validate somatic marker engine
        if self.somatic_marker_engine is not None:
            try:
                required_methods = ["calculate_somatic_gain"]
                for method in required_methods:
                    if not hasattr(self.somatic_marker_engine, method):
                        validation_results["somatic_marker_engine"]["errors"].append(
                            f"Missing required method: {method}"
                        )
                    else:
                        validation_results["somatic_marker_engine"]["configured"] = True

                # Test basic functionality
                from .somatic_marker_engine import ContextType

                test_gain = self.somatic_marker_engine.calculate_somatic_gain(
                    context=ContextType.NEUTRAL, arousal=1.0, valence=0.0, stakes=1.0
                )
                if not isinstance(test_gain, (int, float)) or test_gain < 0:
                    validation_results["somatic_marker_engine"]["errors"].append(
                        "Invalid somatic gain calculation result"
                    )
                else:
                    validation_results["somatic_marker_engine"]["compatible"] = True

            except Exception as e:
                validation_results["somatic_marker_engine"]["errors"].append(
                    f"Configuration test failed: {str(e)}"
                )
        else:
            validation_results["warnings"].append(
                "Somatic marker engine not available - using default gain values"
            )

        # Validate threshold manager
        if self.threshold_manager is not None:
            try:
                required_methods = ["get_current_threshold", "update_threshold"]
                for method in required_methods:
                    if not hasattr(self.threshold_manager, method):
                        validation_results["threshold_manager"]["errors"].append(
                            f"Missing required method: {method}"
                        )
                    else:
                        validation_results["threshold_manager"]["configured"] = True

                # Test basic functionality
                from .somatic_marker_engine import ContextType

                test_threshold = self.threshold_manager.get_current_threshold(
                    context=ContextType.NEUTRAL, arousal=1.0
                )
                if not isinstance(test_threshold, (int, float)) or test_threshold < 0:
                    validation_results["threshold_manager"]["errors"].append(
                        "Invalid threshold value"
                    )
                else:
                    validation_results["threshold_manager"]["compatible"] = True

            except Exception as e:
                validation_results["threshold_manager"]["errors"].append(
                    f"Configuration test failed: {str(e)}"
                )
        else:
            validation_results["warnings"].append(
                "Threshold manager not available - using static threshold values"
            )
            validation_results["recommendations"].append(
                "Install threshold manager for adaptive threshold functionality"
            )

        # Check overall compatibility
        all_available = all(
            validation_results[comp]["available"]
            for comp in [
                "precision_calculator",
                "prediction_error_processor",
                "somatic_marker_engine",
                "threshold_manager",
            ]
        )

        all_compatible = all(
            validation_results[comp]["compatible"]
            for comp in [
                "precision_calculator",
                "prediction_error_processor",
                "somatic_marker_engine",
                "threshold_manager",
            ]
            if validation_results[comp]["available"]
        )

        validation_results["overall_valid"] = all_available and all_compatible

        # Add compatibility warnings
        if not all_available:
            validation_results["warnings"].append(
                "Some components are not available - functionality will be limited"
            )

        if not all_compatible:
            validation_results["warnings"].append(
                "Some components have compatibility issues - calculations may be unreliable"
            )

        return validation_results

    def get_equation_info(self) -> dict:
        """Get information about the equation implementation.

        Returns:
            Dictionary with equation details and parameters.
        """
        component_info = self.validate_integrated_components()

        return {
            "equation_name": "APGI Ignition Threshold Equation",
            "surprise_formula": "S_inst = (Πₑ/Π̄ₑ)(|zₑ| − m₀) + (exp(β_SM·M̂)Πᵢ/Π̄ᵢ)(|zᵢ| − m₀), m₀ = √(2/π)",
            "ignition_formula": "Bₜ = σ(γ_sig(Sₜ − θₜ))",
            "numerical_stability": self.numerical_stability,
            "max_sigmoid_input": self._max_sigmoid_input,
            "hazard_formula": "P(ignite in dt) = 1 − exp(−r_max·Bₜ·dt)",
            "expected_surprise_range": "signed, unbounded above (AU); zero mean without a stimulus",
            "probability_range": "0-1",
            "integrated_components": component_info,
            "available_methods": [
                "calculate_surprise",
                "calculate_ignition_probability",
                "calculate_hazard_probability",
                "calculate_integrated_surprise",
                "calculate_integrated_ignition_probability",
                "update_threshold_from_ignition",
            ],
        }
