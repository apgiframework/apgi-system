"""System Validation and Verification for APGI Framework Testing.

This module provides comprehensive system validation, end-to-end scenario testing,
and performance benchmarking to ensure the framework operates correctly and
efficiently under various conditions.
"""

import json
import logging
import math
import os
import tempfile
import time
import tracemalloc
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from enum import Enum
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple, Union

import numpy as np

from .config import ConfigManager
from .data.data_models import ExperimentalDataset, ExperimentMetadata
from .data.storage_manager import StorageManager
from .engines.somatic_marker_engine import ContextType
from .exceptions import APGIFrameworkError, MathematicalError, ValidationError
from .falsification.consciousness_assessment import (
    ConsciousnessAssessmentSimulator,
    ConsciousnessValidator,
)
from .falsification.primary_falsification import association_test
from .ignition.threshold import IgnitionThreshold
from .main_controller import MainApplicationController
from .ssot.core import CORE_DEFAULTS
from .ssot.experiments import simulate_session


class ValidationLevel(Enum):
    """Levels of validation testing."""

    BASIC = "basic"
    STANDARD = "standard"
    COMPREHENSIVE = "comprehensive"
    STRESS_TEST = "stress_test"


class ValidationCategory(Enum):
    """Categories of validation tests."""

    MATHEMATICAL_ACCURACY = "mathematical_accuracy"
    NEURAL_SIMULATION = "neural_simulation"
    FALSIFICATION_LOGIC = "falsification_logic"
    DATA_INTEGRITY = "data_integrity"
    PERFORMANCE = "performance"
    INTEGRATION = "integration"
    ERROR_HANDLING = "error_handling"


@dataclass
class ValidationTestResult:
    """Result of a single validation test."""

    test_name: str
    category: ValidationCategory
    passed: bool
    execution_time: float
    expected_result: Any = None
    actual_result: Any = None
    error_message: Optional[str] = None
    performance_metrics: Dict[str, float] = field(default_factory=dict)

    @property
    def status(self) -> str:
        """Get test status as string."""
        return "PASS" if self.passed else "FAIL"


@dataclass
class ValidationSuite:
    """Collection of validation tests for a specific category."""

    category: ValidationCategory
    tests: List[ValidationTestResult] = field(default_factory=list)

    @property
    def passed_count(self) -> int:
        """Number of passed tests."""
        return sum(1 for test in self.tests if test.passed)

    @property
    def failed_count(self) -> int:
        """Number of failed tests."""
        return sum(1 for test in self.tests if not test.passed)

    @property
    def total_count(self) -> int:
        """Total number of tests."""
        return len(self.tests)

    @property
    def success_rate(self) -> float:
        """Success rate as percentage."""
        return (self.passed_count / self.total_count * 100) if self.total_count > 0 else 0.0

    @property
    def total_execution_time(self) -> float:
        """Total execution time for all tests."""
        return sum(test.execution_time for test in self.tests)


@dataclass
class SystemValidationReport:
    """Complete system validation report."""

    validation_id: str
    start_time: datetime
    end_time: Optional[datetime] = None
    validation_level: ValidationLevel = ValidationLevel.STANDARD

    suites: Dict[ValidationCategory, ValidationSuite] = field(default_factory=dict)
    overall_passed: bool = False
    total_tests: int = 0
    passed_tests: int = 0
    failed_tests: int = 0

    performance_summary: Dict[str, float] = field(default_factory=dict)
    system_info: Dict[str, Any] = field(default_factory=dict)

    @property
    def duration(self) -> Optional[timedelta]:
        """Total validation duration."""
        if self.end_time and self.start_time:
            return self.end_time - self.start_time
        return None

    @property
    def success_rate(self) -> float:
        """Overall success rate."""
        return (self.passed_tests / self.total_tests * 100) if self.total_tests > 0 else 0.0


class SystemValidator:
    """Comprehensive system validator for the APGI Framework.

    Provides validation testing across all system components including
    mathematical accuracy, neural simulation, falsification logic,
    data integrity, performance, and integration testing.
    """

    controller: Optional[Any]
    current_report: Optional[SystemValidationReport]

    def __init__(self, config_or_controller: Union[Dict[str, Any], Any]) -> None:
        """Initialize the system validator.

        Args:
            config_or_controller: Either a configuration dictionary or a MainApplicationController instance.
        """
        # Handle both config dict and controller for backward compatibility
        if isinstance(config_or_controller, dict):
            self.controller = None
            self._init_from_config(config_or_controller)
        else:
            self.controller = config_or_controller
            self._init_from_controller()

    def _init_from_config(self, config: Dict[str, Any]) -> None:
        """Initialize from configuration dictionary."""
        self.logger = logging.getLogger(__name__)

        # Configuration validation
        if "validation_level" in config:
            level = config["validation_level"]
            if level not in ["basic", "standard", "comprehensive", "stress_test"]:
                raise APGIFrameworkError(f"Invalid validation level: {level}")
            self.validation_level = level
        else:
            self.validation_level = "standard"

        # Performance thresholds with validation
        if "performance_thresholds" in config:
            thresholds = config["performance_thresholds"]
            if not isinstance(thresholds, dict):
                raise APGIFrameworkError("Performance thresholds must be a dictionary")

            # Validate threshold values are numeric
            for key, value in thresholds.items():
                if not isinstance(value, (int, float)):
                    raise APGIFrameworkError(f"Performance threshold '{key}' must be numeric")

            self.performance_thresholds = thresholds
        else:
            self.performance_thresholds = {
                "memory_usage": 80.0,
                "cpu_usage": 90.0,
                "disk_usage": 85.0,
                "response_time": 2.0,
            }

        # Health check interval
        self.health_check_interval = config.get("health_check_interval", 60)

        # Validation state
        self.current_report: Optional[SystemValidationReport] = None

        # Test tolerance values
        self.numerical_tolerance = 1e-10
        self.statistical_tolerance = 0.05

    def _init_from_controller(self) -> None:
        """Initialize from controller (legacy compatibility)."""
        self.logger = logging.getLogger(__name__)

        # Set defaults for controller-based initialization
        self.validation_level = "standard"
        self.performance_thresholds = {
            "memory_usage": 80.0,
            "cpu_usage": 90.0,
            "disk_usage": 85.0,
            "response_time": 2.0,
        }
        self.health_check_interval = 60

        # Validation state
        self.current_report: Optional[SystemValidationReport] = None

        # Test tolerance values
        self.numerical_tolerance = 1e-10
        self.statistical_tolerance = 0.05

        # Performance benchmarks
        self.performance_benchmarks = {
            "equation_calculation_time": 0.001,  # seconds
            "signature_generation_time": 0.01,  # seconds
            "test_execution_time": 1.0,  # seconds
            "memory_usage_mb": 100.0,  # MB
        }

    def _ensure_controller(self) -> Any:
        """Ensure controller is available, raising error if not."""
        if self.controller is None:
            raise RuntimeError(
                "Controller not initialized. Validator requires a controller instance."
            )
        return self.controller

    def run_validation(
        self, level: ValidationLevel = ValidationLevel.STANDARD
    ) -> SystemValidationReport:
        """Run comprehensive system validation.

        Args:
            level: Level of validation to perform.

        Returns:
            Complete validation report.
        """
        validation_id = f"validation_{datetime.now().strftime('%Y%m%d_%H%M%S')}"
        self.logger.info(f"Starting system validation: {validation_id} (level: {level.value})")

        # Initialize validation report
        self.current_report = SystemValidationReport(
            validation_id=validation_id,
            start_time=datetime.now(),
            validation_level=level,
        )

        try:
            # Collect system information
            self._collect_system_info()

            # Run validation suites based on level
            if level in [
                ValidationLevel.BASIC,
                ValidationLevel.STANDARD,
                ValidationLevel.COMPREHENSIVE,
            ]:
                self._run_mathematical_validation()
                self._run_neural_simulation_validation()
                self._run_falsification_logic_validation()
                self._run_data_integrity_validation()

            if level in [ValidationLevel.STANDARD, ValidationLevel.COMPREHENSIVE]:
                self._run_integration_validation()
                self._run_error_handling_validation()

            if level in [ValidationLevel.COMPREHENSIVE, ValidationLevel.STRESS_TEST]:
                self._run_performance_validation()

            if level == ValidationLevel.STRESS_TEST:
                self._run_stress_tests()

            # Calculate overall results
            self._calculate_overall_results()

            self.current_report.end_time = datetime.now()

            self.logger.info(
                f"Validation {validation_id} completed: {self.current_report.success_rate:.1f}% success rate"
            )

        except Exception as e:
            self.logger.error(f"Validation {validation_id} failed: {e}")
            if self.current_report:
                self.current_report.end_time = datetime.now()
            raise ValidationError(f"System validation failed: {e}")

        if self.current_report is None:
            raise ValidationError("Validation report was not initialized")
        return self.current_report

    def _collect_system_info(self) -> None:
        """Collect system information for the report."""
        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        controller = self._ensure_controller()
        self.current_report.system_info = {
            "controller_initialized": getattr(controller, "_initialized", False),
            "mathematical_engine_available": getattr(controller, "_mathematical_engine", None)
            is not None,
            "neural_simulators_available": getattr(controller, "_neural_simulators", None)
            is not None,
            "falsification_tests_available": getattr(controller, "_falsification_tests", None)
            is not None,
            "data_manager_available": getattr(controller, "_data_manager", None) is not None,
            "config_loaded": getattr(controller, "config_manager", None) is not None,
        }

    def _run_mathematical_validation(self) -> None:
        """Run mathematical accuracy validation tests."""
        self.logger.debug("Running mathematical validation tests")

        suite = ValidationSuite(ValidationCategory.MATHEMATICAL_ACCURACY)

        # Test APGI equation calculation
        suite.tests.append(self._test_apgi_equation_accuracy())
        suite.tests.append(self._test_precision_calculations())
        suite.tests.append(self._test_prediction_error_processing())
        suite.tests.append(self._test_somatic_marker_calculations())
        suite.tests.append(self._test_threshold_management())
        suite.tests.append(self._test_sigmoid_function())
        suite.tests.append(self._test_numerical_stability())

        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        self.current_report.suites[ValidationCategory.MATHEMATICAL_ACCURACY] = suite

    def _run_neural_simulation_validation(self) -> None:
        """Run neural simulation validation tests."""
        self.logger.debug("Running neural simulation validation tests")

        suite = ValidationSuite(ValidationCategory.NEURAL_SIMULATION)

        # Test neural signature simulators
        suite.tests.append(self._test_p3b_simulation())
        suite.tests.append(self._test_gamma_simulation())
        suite.tests.append(self._test_bold_simulation())
        suite.tests.append(self._test_pci_calculation())
        suite.tests.append(self._test_signature_validation())
        suite.tests.append(self._test_signature_thresholds())

        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        self.current_report.suites[ValidationCategory.NEURAL_SIMULATION] = suite

    def _run_falsification_logic_validation(self) -> None:
        """Run falsification logic validation tests."""
        self.logger.debug("Running falsification logic validation tests")

        suite = ValidationSuite(ValidationCategory.FALSIFICATION_LOGIC)

        # Test falsification test logic
        suite.tests.append(self._test_primary_falsification_logic())
        suite.tests.append(self._test_consciousness_assessment())
        suite.tests.append(self._test_threshold_insensitivity_logic())
        suite.tests.append(self._test_soma_bias_logic())
        suite.tests.append(self._test_result_interpretation())

        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        self.current_report.suites[ValidationCategory.FALSIFICATION_LOGIC] = suite

    def _run_data_integrity_validation(self) -> None:
        """Run data integrity validation tests."""
        self.logger.debug("Running data integrity validation tests")

        suite = ValidationSuite(ValidationCategory.DATA_INTEGRITY)

        # Test data management
        suite.tests.append(self._test_data_storage())
        suite.tests.append(self._test_data_validation())
        suite.tests.append(self._test_configuration_management())

        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        self.current_report.suites[ValidationCategory.DATA_INTEGRITY] = suite

    def _run_integration_validation(self) -> None:
        """Run integration validation tests."""
        self.logger.debug("Running integration validation tests")

        suite = ValidationSuite(ValidationCategory.INTEGRATION)

        # Test component integration
        suite.tests.append(self._test_end_to_end_workflow())
        suite.tests.append(self._test_component_communication())
        suite.tests.append(self._test_configuration_propagation())

        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        self.current_report.suites[ValidationCategory.INTEGRATION] = suite

    def _run_error_handling_validation(self) -> None:
        """Run error handling validation tests."""
        self.logger.debug("Running error handling validation tests")

        suite = ValidationSuite(ValidationCategory.ERROR_HANDLING)

        # Test error handling
        suite.tests.append(self._test_invalid_parameter_handling())
        suite.tests.append(self._test_mathematical_error_handling())
        suite.tests.append(self._test_simulation_error_handling())
        suite.tests.append(self._test_graceful_degradation())

        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        self.current_report.suites[ValidationCategory.ERROR_HANDLING] = suite

    def _run_performance_validation(self) -> None:
        """Run performance validation tests."""
        self.logger.debug("Running performance validation tests")

        suite = ValidationSuite(ValidationCategory.PERFORMANCE)

        # Test performance
        suite.tests.append(self._test_equation_performance())
        suite.tests.append(self._test_simulation_performance())
        suite.tests.append(self._test_memory_usage())
        suite.tests.append(self._test_concurrent_execution())

        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        self.current_report.suites[ValidationCategory.PERFORMANCE] = suite

    def _run_stress_tests(self) -> None:
        """Run stress tests for system limits."""
        self.logger.debug("Running stress tests")

        # Add stress test results to performance suite
        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        suite = self.current_report.suites.setdefault(
            ValidationCategory.PERFORMANCE, ValidationSuite(ValidationCategory.PERFORMANCE)
        )
        suite.tests.append(self._test_large_dataset_handling())
        suite.tests.append(self._test_extended_execution())
        suite.tests.append(self._test_resource_limits())

    def _run_check(
        self, name: str, category: ValidationCategory, check: Callable[[], Tuple[bool, Any]]
    ) -> ValidationTestResult:
        """Run ``check``, which returns (passed, observed value), and time it."""
        start_time = time.time()
        try:
            passed, actual = check()
        except Exception as e:
            return ValidationTestResult(
                test_name=name,
                category=category,
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e) or type(e).__name__,
            )
        return ValidationTestResult(
            test_name=name,
            category=category,
            passed=bool(passed),
            execution_time=time.time() - start_time,
            actual_result=actual,
        )

    def _engine(self, name: str) -> Any:
        return self._ensure_controller().get_mathematical_engine()[name]

    def _falsification_test(self, name: str) -> Any:
        return self._ensure_controller().get_falsification_tests()[name]

    def _combined_signature(self, conscious: bool) -> Any:
        sims = self._ensure_controller().get_neural_simulators()
        kind = "generate_conscious_signature" if conscious else "generate_unconscious_signature"
        parts = [getattr(sims[n], kind)() for n in ("p3b", "gamma", "bold", "pci")]
        return sims["validator"].combine_signatures(*parts)

    def _separates_conscious(self, name: str) -> Tuple[bool, Any]:
        """Whether the validator's threshold separates the simulator's two signature types."""
        sims = self._ensure_controller().get_neural_simulators()
        validate = getattr(sims["validator"], f"validate_{name}_signature")
        above = validate(sims[name].generate_conscious_signature())[1]["conscious_threshold"]
        below = validate(sims[name].generate_unconscious_signature())[1]["conscious_threshold"]
        return above and not below, {"conscious": above, "unconscious": below}

    @staticmethod
    def _complete_result(result: Dict[str, Any]) -> bool:
        return result["status"] == "completed" and "simulated" in result["data_source"]

    @staticmethod
    def _raises(call: Callable[[], Any]) -> Tuple[bool, Any]:
        try:
            value = call()
        except (ValueError, MathematicalError) as e:
            return True, str(e)
        return False, value

    @staticmethod
    def _sample_dataset(size: int = 100) -> ExperimentalDataset:
        return ExperimentalDataset(
            metadata=ExperimentMetadata(
                experiment_name="self-check", researcher="self-check", n_participants=1, n_trials=1
            ),
            data={"values": np.arange(size, dtype=float)},
        )

    # Individual test methods

    def _test_apgi_equation_accuracy(self) -> ValidationTestResult:
        """Test APGI equation calculation accuracy."""

        def check() -> Tuple[bool, Any]:
            surprise = self._engine("equation").calculate_surprise(
                extero_error=1.0,
                intero_error=0.8,
                extero_precision=2.0,
                intero_precision=1.8,
                somatic_gain=1.0,
            )
            # Centered drive: 2.0 * (1 - m0) + 1.8 * (0.8 - m0), with m0 = sqrt(2 / pi)
            m0 = math.sqrt(2.0 / math.pi)
            expected = 2.0 * (1.0 - m0) + 1.8 * (0.8 - m0)
            return abs(surprise - expected) < self.numerical_tolerance, {
                "expected": expected,
                "actual": surprise,
            }

        return self._run_check(
            "apgi_equation_accuracy", ValidationCategory.MATHEMATICAL_ACCURACY, check
        )

    def _test_precision_calculations(self) -> ValidationTestResult:
        """Test precision calculation accuracy."""

        def check() -> Tuple[bool, Any]:
            calc = self._engine("precision_calculator")
            extero = calc.calculate_exteroceptive_precision(variance=0.5)
            intero = calc.calculate_interoceptive_precision(variance=0.5)
            noisier = calc.calculate_exteroceptive_precision(variance=1.0)
            return extero > noisier > 0 and intero > 0, {"extero": extero, "intero": intero}

        return self._run_check(
            "precision_calculations", ValidationCategory.MATHEMATICAL_ACCURACY, check
        )

    def _test_prediction_error_processing(self) -> ValidationTestResult:
        """Test prediction error processing."""

        def check() -> Tuple[bool, Any]:
            processor = self._engine("prediction_error_processor")
            z = processor.process_exteroceptive_error(3.0, reference_mean=1.0, reference_std=2.0)
            return abs(z - 1.0) < self.numerical_tolerance, z

        return self._run_check(
            "prediction_error_processing", ValidationCategory.MATHEMATICAL_ACCURACY, check
        )

    def _test_somatic_marker_calculations(self) -> ValidationTestResult:
        """Test somatic marker calculations."""

        def check() -> Tuple[bool, Any]:
            gain = self._engine("somatic_marker_engine").calculate_somatic_gain(
                context=ContextType.HIGH_STAKES, arousal=0.8, valence=0.6, stakes=0.8
            )
            return 0 < gain < 5.0, gain

        return self._run_check(
            "somatic_marker_calculations", ValidationCategory.MATHEMATICAL_ACCURACY, check
        )

    def _test_threshold_management(self) -> ValidationTestResult:
        """Test threshold management."""

        def check() -> Tuple[bool, Any]:
            manager = self._engine("threshold_manager")
            configured = self._ensure_controller().config_manager.get_apgi_parameters().threshold
            current = manager.get_current_threshold()
            return current >= 0 and abs(manager.baseline_threshold - configured) < 1e-9, {
                "configured": configured,
                "current": current,
            }

        return self._run_check(
            "threshold_management", ValidationCategory.MATHEMATICAL_ACCURACY, check
        )

    def _test_sigmoid_function(self) -> ValidationTestResult:
        """Test sigmoid function implementation."""
        start_time = time.time()

        try:
            controller = self._ensure_controller()
            equation = controller.get_mathematical_engine()["equation"]

            # Test sigmoid at key points
            prob_zero = equation.calculate_ignition_probability(0, 0, 1)  # Should be 0.5
            prob_large_pos = equation.calculate_ignition_probability(10, 0, 1)  # Should be ~1
            prob_large_neg = equation.calculate_ignition_probability(-10, 0, 1)  # Should be ~0

            # Validate sigmoid behavior
            sigmoid_correct = (
                abs(prob_zero - 0.5) < 0.01 and prob_large_pos > 0.99 and prob_large_neg < 0.01
            )

            passed = sigmoid_correct

            return ValidationTestResult(
                test_name="sigmoid_function",
                category=ValidationCategory.MATHEMATICAL_ACCURACY,
                passed=passed,
                execution_time=time.time() - start_time,
                actual_result={
                    "zero": prob_zero,
                    "pos": prob_large_pos,
                    "neg": prob_large_neg,
                },
            )

        except Exception as e:
            return ValidationTestResult(
                test_name="sigmoid_function",
                category=ValidationCategory.MATHEMATICAL_ACCURACY,
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e),
            )

    def _test_numerical_stability(self) -> ValidationTestResult:
        """Test numerical stability with extreme values."""
        start_time = time.time()

        try:
            controller = self._ensure_controller()
            equation = controller.get_mathematical_engine()["equation"]

            # Test with extreme values
            extreme_tests = [
                (1e10, 1e10, 1e-10, 1e-10, 1e10),  # Very large values
                (1e-10, 1e-10, 1e10, 1e10, 1e-10),  # Very small values
                (0, 0, 1, 1, 1),  # Zero values
            ]

            all_stable = True
            for (
                extero_error,
                intero_error,
                extero_prec,
                intero_prec,
                gain,
            ) in extreme_tests:
                try:
                    surprise = equation.calculate_surprise(
                        extero_error, intero_error, extero_prec, intero_prec, gain
                    )
                    prob = equation.calculate_ignition_probability(surprise, 0.35, 5.0)

                    # Check for NaN or infinite values
                    if np.isnan(surprise) or np.isinf(surprise) or np.isnan(prob) or np.isinf(prob):
                        all_stable = False
                        break

                except Exception:
                    all_stable = False
                    break

            return ValidationTestResult(
                test_name="numerical_stability",
                category=ValidationCategory.MATHEMATICAL_ACCURACY,
                passed=all_stable,
                execution_time=time.time() - start_time,
            )

        except Exception as e:
            return ValidationTestResult(
                test_name="numerical_stability",
                category=ValidationCategory.MATHEMATICAL_ACCURACY,
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e),
            )

    def _test_p3b_simulation(self) -> ValidationTestResult:
        """Test P3b ERP simulation."""

        def check() -> Tuple[bool, Any]:
            return self._separates_conscious("p3b")

        return self._run_check("p3b_simulation", ValidationCategory.NEURAL_SIMULATION, check)

    def _test_gamma_simulation(self) -> ValidationTestResult:
        """Test gamma-band synchrony simulation."""

        def check() -> Tuple[bool, Any]:
            return self._separates_conscious("gamma")

        return self._run_check("gamma_simulation", ValidationCategory.NEURAL_SIMULATION, check)

    def _test_bold_simulation(self) -> ValidationTestResult:
        """Test BOLD activation simulation."""

        def check() -> Tuple[bool, Any]:
            return self._separates_conscious("bold")

        return self._run_check("bold_simulation", ValidationCategory.NEURAL_SIMULATION, check)

    def _test_pci_calculation(self) -> ValidationTestResult:
        """Test PCI calculation."""

        def check() -> Tuple[bool, Any]:
            return self._separates_conscious("pci")

        return self._run_check("pci_calculation", ValidationCategory.NEURAL_SIMULATION, check)

    def _test_signature_validation(self) -> ValidationTestResult:
        """Test signature validation logic."""

        def check() -> Tuple[bool, Any]:
            sims = self._ensure_controller().get_neural_simulators()
            names = ("p3b", "gamma", "bold", "pci")
            valid = {
                n: sims[n].validate_signature(sims[n].generate_conscious_signature()) for n in names
            }
            return all(valid.values()), valid

        return self._run_check("signature_validation", ValidationCategory.NEURAL_SIMULATION, check)

    def _test_signature_thresholds(self) -> ValidationTestResult:
        """Test signature threshold detection."""

        def check() -> Tuple[bool, Any]:
            conscious = self._combined_signature(conscious=True)
            unconscious = self._combined_signature(conscious=False)
            p_high, p_low = conscious.ignition_probability, unconscious.ignition_probability
            return p_high > p_low, {"conscious": p_high, "unconscious": p_low}

        return self._run_check("signature_thresholds", ValidationCategory.NEURAL_SIMULATION, check)

    # Falsification logic tests

    def _test_primary_falsification_logic(self) -> ValidationTestResult:
        """Test primary falsification test logic."""

        def check() -> Tuple[bool, Any]:
            p_dependent, phi_dependent = association_test(90, 10, 10, 90)
            p_independent, phi_independent = association_test(50, 50, 50, 50)
            passed = (
                p_dependent < 0.05
                and abs(phi_dependent - 0.8) < 1e-9
                and p_independent > 0.05
                and abs(phi_independent) < 1e-9
            )
            return passed, {"phi_dependent": phi_dependent, "phi_independent": phi_independent}

        return self._run_check(
            "Primary Falsification Logic", ValidationCategory.FALSIFICATION_LOGIC, check
        )

    def _test_consciousness_assessment(self) -> ValidationTestResult:
        """Test consciousness assessment logic."""

        def check() -> Tuple[bool, Any]:
            simulator = ConsciousnessAssessmentSimulator()
            assessments = [simulator.simulate_assessment(present) for present in (True, False)]
            return all(ConsciousnessValidator().validate_assessment(a) for a in assessments), None

        return self._run_check(
            "consciousness_assessment", ValidationCategory.FALSIFICATION_LOGIC, check
        )

    def _test_threshold_insensitivity_logic(self) -> ValidationTestResult:
        """Test threshold insensitivity logic."""

        def check() -> Tuple[bool, Any]:
            result = self._falsification_test("threshold_insensitivity").run_test(n_trials=20)
            return self._complete_result(result), result["framework_falsified"]

        return self._run_check(
            "Threshold Insensitivity Logic", ValidationCategory.FALSIFICATION_LOGIC, check
        )

    def _test_soma_bias_logic(self) -> ValidationTestResult:
        """Test soma-bias logic."""

        def check() -> Tuple[bool, Any]:
            result = self._falsification_test("soma_bias").run_test(n_trials=20)
            return self._complete_result(result), result["framework_falsified"]

        return self._run_check("Soma-Bias Logic", ValidationCategory.FALSIFICATION_LOGIC, check)

    def _test_result_interpretation(self) -> ValidationTestResult:
        """Test result interpretation logic."""

        def check() -> Tuple[bool, Any]:
            # A null result may not be reported as support for the framework.
            text = self._falsification_test("soma_bias")._interpret_bias(0.0, 1.0, 1.0)
            return "indeterminate" in text, text

        return self._run_check(
            "Result Interpretation", ValidationCategory.FALSIFICATION_LOGIC, check
        )

    # Data integrity tests

    def _test_data_storage(self) -> ValidationTestResult:
        """Test data storage functionality."""

        def check() -> Tuple[bool, Any]:
            dataset = self._sample_dataset()
            with tempfile.TemporaryDirectory() as folder:
                storage = StorageManager(storage_path=folder, auto_backup=False)
                key = storage.store_dataset(dataset, validate=False)
                loaded = storage.load_dataset(key)
            same = np.array_equal(loaded.data["values"], dataset.data["values"])
            return same and loaded.metadata.n_trials == dataset.metadata.n_trials, key

        return self._run_check("Data Storage", ValidationCategory.DATA_INTEGRITY, check)

    def _test_data_validation(self) -> ValidationTestResult:
        """Test data validation functionality."""

        def check() -> Tuple[bool, Any]:
            validator = self._ensure_controller().get_data_manager()["validator"]
            good = validator.validate_metadata(self._sample_dataset().metadata)
            bad_dataset = self._sample_dataset()
            bad_dataset.metadata.n_participants = 0
            bad = validator.validate_metadata(bad_dataset.metadata)
            return good["is_valid"] is True and bad["is_valid"] is False, bad["errors"]

        return self._run_check("Data Validation", ValidationCategory.DATA_INTEGRITY, check)

    def _test_configuration_management(self) -> ValidationTestResult:
        """Test configuration management."""
        start_time = time.time()
        try:
            controller = self._ensure_controller()
            config_manager = controller.config_manager
            apgi_params = config_manager.get_apgi_parameters()
            exp_config = config_manager.get_experimental_config()

            params_valid = apgi_params is not None and hasattr(apgi_params, "threshold")
            config_valid = exp_config is not None and hasattr(exp_config, "n_trials")
            passed = params_valid and config_valid

            return ValidationTestResult(
                test_name="Configuration Management",
                category=ValidationCategory.DATA_INTEGRITY,
                passed=passed,
                execution_time=time.time() - start_time,
            )
        except Exception as e:
            return ValidationTestResult(
                test_name="Configuration Management",
                category=ValidationCategory.DATA_INTEGRITY,
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e),
            )

    # Integration tests

    def _test_end_to_end_workflow(self) -> ValidationTestResult:
        """Test end-to-end workflow execution."""

        def check() -> Tuple[bool, Any]:
            session = simulate_session(CORE_DEFAULTS, duration_s=2.0, seed=0)
            finite = all(np.all(np.isfinite(v)) for v in session.values() if np.ndim(v) == 1)
            return finite, None

        return self._run_check("End-to-End Workflow", ValidationCategory.INTEGRATION, check)

    def _test_component_communication(self) -> ValidationTestResult:
        """Test communication between components."""

        def check() -> Tuple[bool, Any]:
            processor = self._engine("prediction_error_processor")
            z_e = processor.process_exteroceptive_error(1.5, reference_mean=0.0, reference_std=1.0)
            z_i = processor.process_interoceptive_error(1.2, reference_mean=0.0, reference_std=1.0)
            calc = self._engine("precision_calculator")
            surprise = self._engine("equation").calculate_surprise(
                z_e,
                z_i,
                calc.calculate_exteroceptive_precision(1.0),
                calc.calculate_interoceptive_precision(1.0),
                1.0,
            )
            probability = self._engine("equation").calculate_ignition_probability(
                surprise, self._engine("threshold_manager").get_current_threshold(), 5.0
            )
            return 0.5 < probability < 1.0, probability

        return self._run_check("Component Communication", ValidationCategory.INTEGRATION, check)

    def _test_configuration_propagation(self) -> ValidationTestResult:
        """Test configuration propagation across components."""

        def check() -> Tuple[bool, Any]:
            manager = ConfigManager()
            manager.update_apgi_parameters(threshold=0.5)
            controller = MainApplicationController()
            controller.config_manager = manager
            controller.initialize_system()
            seen = controller.get_mathematical_engine()["threshold_manager"].baseline_threshold
            return abs(seen - 0.5) < 1e-9, seen

        return self._run_check("Configuration Propagation", ValidationCategory.INTEGRATION, check)

    # Error handling tests

    def _test_invalid_parameter_handling(self) -> ValidationTestResult:
        """Test handling of invalid parameters."""
        start_time = time.time()
        try:
            controller = self._ensure_controller()
            equation = controller.get_mathematical_engine()["equation"]
            error_caught = False
            try:
                equation.calculate_surprise(-1, 0, -1, 1, 1)  # Negative precision
            except (ValueError, MathematicalError):
                error_caught = True

            passed = error_caught
            return ValidationTestResult(
                test_name="Invalid Parameter Handling",
                category=ValidationCategory.ERROR_HANDLING,
                passed=passed,
                execution_time=time.time() - start_time,
            )
        except Exception as e:
            return ValidationTestResult(
                test_name="Invalid Parameter Handling",
                category=ValidationCategory.ERROR_HANDLING,
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e),
            )

    def _test_mathematical_error_handling(self) -> ValidationTestResult:
        """Test mathematical error handling."""

        def check() -> Tuple[bool, Any]:
            return self._raises(
                lambda: self._engine("equation").calculate_surprise(float("nan"), 0, 1, 1, 1)
            )

        return self._run_check(
            "Mathematical Error Handling", ValidationCategory.ERROR_HANDLING, check
        )

    def _test_simulation_error_handling(self) -> ValidationTestResult:
        """Test simulation error handling."""

        def check() -> Tuple[bool, Any]:
            return self._raises(lambda: simulate_session(CORE_DEFAULTS, duration_s=-1.0, seed=0))

        return self._run_check(
            "Simulation Error Handling", ValidationCategory.ERROR_HANDLING, check
        )

    def _test_graceful_degradation(self) -> ValidationTestResult:
        """Test graceful degradation under error conditions."""

        def check() -> Tuple[bool, Any]:
            # Undefined statistics must surface as NaN, not as a plausible number.
            p_value, phi = association_test(10, 0, 0, 0)
            return math.isnan(p_value) and math.isnan(phi), None

        return self._run_check("Graceful Degradation", ValidationCategory.ERROR_HANDLING, check)

    # Performance tests

    def _test_equation_performance(self) -> ValidationTestResult:
        """Test equation calculation performance."""
        start_time = time.time()
        try:
            controller = self._ensure_controller()
            equation = controller.get_mathematical_engine()["equation"]

            # Benchmark equation calculation
            n_iterations = 1000
            calc_start = time.time()

            for _ in range(n_iterations):
                equation.calculate_surprise(1.0, 0.8, 2.0, 1.5, 1.2)

            calc_time = (time.time() - calc_start) / n_iterations

            # Check against benchmark
            passed = calc_time < self.performance_benchmarks["equation_calculation_time"]

            return ValidationTestResult(
                test_name="Equation Performance",
                category=ValidationCategory.PERFORMANCE,
                passed=passed,
                execution_time=time.time() - start_time,
                performance_metrics={"avg_calculation_time": calc_time},
                actual_result=calc_time,
            )
        except Exception as e:
            return ValidationTestResult(
                test_name="Equation Performance",
                category=ValidationCategory.PERFORMANCE,
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e),
            )

    def _test_simulation_performance(self) -> ValidationTestResult:
        """Test neural simulation performance."""
        start_time = time.time()
        try:
            controller = self._ensure_controller()
            simulators = controller.get_neural_simulators()
            p3b_sim = simulators["p3b"]

            # Benchmark signature generation
            n_iterations = 100
            sim_start = time.time()

            for _ in range(n_iterations):
                p3b_sim.generate_conscious_signature()

            sim_time = (time.time() - sim_start) / n_iterations

            # Check against benchmark
            passed = sim_time < self.performance_benchmarks["signature_generation_time"]

            return ValidationTestResult(
                test_name="Simulation Performance",
                category=ValidationCategory.PERFORMANCE,
                passed=passed,
                execution_time=time.time() - start_time,
                performance_metrics={"avg_simulation_time": sim_time},
                actual_result=sim_time,
            )
        except Exception as e:
            return ValidationTestResult(
                test_name="Simulation Performance",
                category=ValidationCategory.PERFORMANCE,
                passed=False,
                execution_time=time.time() - start_time,
                error_message=str(e),
            )

    def _test_memory_usage(self) -> ValidationTestResult:
        """Test memory usage."""

        def check() -> Tuple[bool, Any]:
            tracemalloc.start()
            try:
                simulate_session(CORE_DEFAULTS, duration_s=5.0, seed=0)
                peak_mb = tracemalloc.get_traced_memory()[1] / 1e6
            finally:
                tracemalloc.stop()
            return peak_mb < self.performance_benchmarks["memory_usage_mb"], peak_mb

        return self._run_check("Memory Usage", ValidationCategory.PERFORMANCE, check)

    def _test_concurrent_execution(self) -> ValidationTestResult:
        """Test concurrent execution capabilities."""

        def check() -> Tuple[bool, Any]:
            def run(seed: int) -> Any:
                return simulate_session(CORE_DEFAULTS, duration_s=1.0, seed=seed)["signal"]

            serial = [run(seed) for seed in range(4)]
            with ThreadPoolExecutor(max_workers=4) as pool:
                threaded = list(pool.map(run, range(4)))
            return all(np.array_equal(a, b) for a, b in zip(serial, threaded)), None

        return self._run_check("Concurrent Execution", ValidationCategory.PERFORMANCE, check)

    def _test_large_dataset_handling(self) -> ValidationTestResult:
        """Test handling of large datasets."""

        def check() -> Tuple[bool, Any]:
            dataset = self._sample_dataset(size=1_000_000)
            with tempfile.TemporaryDirectory() as folder:
                storage = StorageManager(storage_path=folder, auto_backup=False)
                loaded = storage.load_dataset(storage.store_dataset(dataset, validate=False))
            return np.array_equal(loaded.data["values"], dataset.data["values"]), None

        return self._run_check("Large Dataset Handling", ValidationCategory.PERFORMANCE, check)

    def _test_extended_execution(self) -> ValidationTestResult:
        """Test extended execution scenarios."""

        def check() -> Tuple[bool, Any]:
            session = simulate_session(CORE_DEFAULTS, duration_s=120.0, seed=0)
            return bool(np.all(np.isfinite(session["signal"]))), None

        return self._run_check("Extended Execution", ValidationCategory.PERFORMANCE, check)

    def _test_resource_limits(self) -> ValidationTestResult:
        """Test system behavior at resource limits."""

        def check() -> Tuple[bool, Any]:
            gate = IgnitionThreshold({})
            bounded = (
                gate.signal_history.maxlen is not None and gate.recent_ignitions.maxlen is not None
            )
            return bounded, gate.signal_history.maxlen

        return self._run_check("Resource Limits", ValidationCategory.PERFORMANCE, check)

    def _calculate_overall_results(self) -> None:
        """Calculate overall validation results."""
        if self.current_report is None:
            raise RuntimeError("Current report is not initialized")
        total_tests = 0
        passed_tests = 0

        for suite in self.current_report.suites.values():
            total_tests += suite.total_count
            passed_tests += suite.passed_count

        self.current_report.total_tests = total_tests
        self.current_report.passed_tests = passed_tests
        self.current_report.failed_tests = total_tests - passed_tests
        self.current_report.overall_passed = passed_tests == total_tests

        # Calculate performance summary
        self.current_report.performance_summary = {
            "total_execution_time": sum(
                suite.total_execution_time for suite in self.current_report.suites.values()
            ),
            "average_test_time": (
                sum(suite.total_execution_time for suite in self.current_report.suites.values())
                / total_tests
                if total_tests > 0
                else 0
            ),
        }

    def save_validation_report(self, file_path: str) -> None:
        """Save validation report to file."""
        if not self.current_report:
            raise ValidationError("No validation report available to save")

        # Convert report to dictionary for JSON serialization
        report_data = {
            "validation_id": self.current_report.validation_id,
            "start_time": self.current_report.start_time.isoformat(),
            "end_time": (
                self.current_report.end_time.isoformat() if self.current_report.end_time else None
            ),
            "duration": (
                str(self.current_report.duration) if self.current_report.duration else None
            ),
            "validation_level": self.current_report.validation_level.value,
            "overall_passed": self.current_report.overall_passed,
            "total_tests": self.current_report.total_tests,
            "passed_tests": self.current_report.passed_tests,
            "failed_tests": self.current_report.failed_tests,
            "success_rate": self.current_report.success_rate,
            "performance_summary": self.current_report.performance_summary,
            "system_info": self.current_report.system_info,
            "suites": {
                category.value: {
                    "total_count": suite.total_count,
                    "passed_count": suite.passed_count,
                    "failed_count": suite.failed_count,
                    "success_rate": suite.success_rate,
                    "total_execution_time": suite.total_execution_time,
                    "tests": [
                        {
                            "test_name": test.test_name,
                            "passed": test.passed,
                            "execution_time": test.execution_time,
                            "expected_result": test.expected_result,
                            "actual_result": test.actual_result,
                            "error_message": test.error_message,
                            "performance_metrics": test.performance_metrics,
                        }
                        for test in suite.tests
                    ],
                }
                for category, suite in self.current_report.suites.items()
            },
        }

        # Create directory if needed
        Path(file_path).parent.mkdir(parents=True, exist_ok=True)

        # Save report
        with open(file_path, "w") as f:
            json.dump(report_data, f, indent=2, default=str)

        self.logger.info(f"Validation report saved to {file_path}")

    # Methods expected by the comprehensive test suite

    def validate_system_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate system configuration."""
        if not config:
            raise APGIFrameworkError("Configuration cannot be empty")

        errors = []

        # Validate data_directory
        if "data_directory" in config:
            data_dir = config["data_directory"]
            if not data_dir or not isinstance(data_dir, str):
                errors.append("data_directory must be a non-empty string")

        # Validate log_level
        if "log_level" in config:
            log_level = config["log_level"]
            valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]
            if log_level not in valid_levels:
                errors.append(f"log_level must be one of {valid_levels}")

        # Validate max_memory_usage
        if "max_memory_usage" in config:
            max_memory = config["max_memory_usage"]
            if not isinstance(max_memory, (int, float)) or max_memory <= 0:
                errors.append("max_memory_usage must be a positive number")

        return {"valid": len(errors) == 0, "errors": errors}

    def validate_component_config(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Validate component configuration."""
        errors = []

        # Validate name
        if "name" not in config or not config["name"]:
            errors.append("Component must have a valid name")

        # Validate version
        if "version" not in config or not config["version"]:
            errors.append("Component must have a valid version")

        # Validate dependencies
        if "dependencies" in config:
            deps = config["dependencies"]
            if not isinstance(deps, list):
                errors.append("Dependencies must be a list")

        return {
            "valid": len(errors) == 0,
            "errors": errors,
            "component_name": config.get("name", "unknown"),
        }

    def validate_component_dependencies(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Validate component dependencies."""
        errors: List[str] = []
        warnings: List[str] = []

        for name, config in components.items():
            deps = config.get("dependencies", [])
            for dep in deps:
                if dep not in components:
                    errors.append(f"Component '{name}' depends on missing component '{dep}'")

        return {"valid": len(errors) == 0, "errors": errors, "warnings": warnings}

    def check_system_health(self) -> Dict[str, Any]:
        """Check overall system health."""
        try:
            import psutil

            # Get system metrics
            cpu_usage = psutil.cpu_percent(interval=1)
            memory = psutil.virtual_memory()
            disk = psutil.disk_usage("/")

            health_status = {
                "overall_health": "healthy",
                "cpu_usage": cpu_usage,
                "memory_usage": memory.percent,
                "disk_usage": (disk.used / disk.total) * 100,
                "timestamp": time.time(),
            }

            # Determine overall health
            if (
                cpu_usage > self.performance_thresholds.get("cpu_usage", 90)
                or memory.percent > self.performance_thresholds.get("memory_usage", 80)
                or health_status["disk_usage"] > self.performance_thresholds.get("disk_usage", 85)
            ):
                health_status["overall_health"] = "degraded"

            return health_status

        except ImportError:
            # Fallback if psutil not available
            return {
                "overall_health": "unknown",
                "cpu_usage": 0.0,
                "memory_usage": 0.0,
                "disk_usage": 0.0,
                "timestamp": time.time(),
            }

    def check_component_health(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Check health of individual components."""
        health_status = {}
        healthy_count = 0

        for name, component in components.items():
            try:
                if hasattr(component, "is_healthy") and callable(component.is_healthy):
                    is_healthy = component.is_healthy()
                    health_status[name] = is_healthy
                    if is_healthy:
                        healthy_count += 1
                else:
                    health_status[name] = None
            except Exception:
                health_status[name] = False

        total_components = len([c for c in health_status.values() if c is not None])
        health_status["overall_components_health"] = (
            healthy_count / total_components if total_components > 0 else 0.0
        )

        return health_status

    def check_performance_metrics(self, performance_data: Dict[str, Any]) -> Dict[str, Any]:
        """Check performance metrics against thresholds."""
        warnings = []
        status = "optimal"

        # Check response time
        response_time = performance_data.get("response_time", 0)
        response_threshold = self.performance_thresholds.get("response_time", 2.0)

        if response_time > response_threshold:
            warnings.append(
                f"Response time {response_time}s exceeds threshold {response_threshold}s"
            )
            status = "degraded"

        return {
            "status": status,
            "warnings": warnings,
            "response_time_status": (
                "optimal" if response_time <= response_threshold else "degraded"
            ),
        }

    def check_resource_availability(self, resources: List[str]) -> Dict[str, Any]:
        """Check availability of required resources."""
        availability = {}

        for resource_path in resources:
            try:
                exists = os.path.exists(resource_path)
                accessible = exists and os.access(resource_path, os.R_OK)
                availability[resource_path] = {
                    "exists": exists,
                    "accessible": accessible,
                }
            except Exception:
                availability[resource_path] = {"exists": False, "accessible": False}

        return availability

    def check_version_compatibility(
        self, system_requirements: Dict[str, Any], component_versions: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Check version compatibility."""
        import sys

        compatibility: Dict[str, Any] = {
            "python_compatible": True,
            "platform_compatible": True,
            "overall_compatible": True,
            "issues": [],
        }

        # Check Python version
        if "min_python_version" in system_requirements:
            min_version = system_requirements["min_python_version"]
            current_version = (
                f"{sys.version_info.major}.{sys.version_info.minor}.{sys.version_info.micro}"
            )
            if tuple(map(int, current_version.split("."))) < tuple(
                map(int, min_version.split("."))
            ):
                compatibility["python_compatible"] = False
                compatibility["issues"].append(
                    f"Python {current_version} < minimum required {min_version}"
                )

        return compatibility

    def check_component_version_conflicts(self, components: Dict[str, Any]) -> Dict[str, Any]:
        """Check for component version conflicts."""
        conflicts: Dict[str, List[Any]] = {"version_conflicts": [], "api_conflicts": []}

        # Group by version to detect conflicts
        version_groups: Dict[str, List[Dict[str, Any]]] = {}
        for name, config in components.items():
            version = config.get("version", "unknown")
            api_version = config.get("api_version", "unknown")

            if version not in version_groups:
                version_groups[version] = []
            version_groups[version].append({"name": name, "api_version": api_version})

        # Check for conflicts
        for version, comps in version_groups.items():
            if len(comps) > 1:
                api_versions = set(c["api_version"] for c in comps)
                if len(api_versions) > 1:
                    conflicts["api_conflicts"].append(
                        {
                            "version": version,
                            "components": comps,
                            "issue": "api_version_mismatch",
                        }
                    )

        return conflicts

    def check_api_compatibility(self, api_specs: Dict[str, Any]) -> Dict[str, Any]:
        """Check API compatibility between components."""
        compatible_methods: List[str] = []
        incompatible_methods: List[str] = []

        # Find common methods across all APIs
        if api_specs:
            all_methods = set()
            method_counts: Dict[str, int] = {}

            for name, spec in api_specs.items():
                methods = set(spec.get("methods", []))
                all_methods.update(methods)
                for method in methods:
                    method_counts[method] = method_counts.get(method, 0) + 1

            # Methods available in all APIs
            total_apis = len(api_specs)
            compatible_methods = [
                method for method, count in method_counts.items() if count == total_apis
            ]
            incompatible_methods = list(all_methods - set(compatible_methods))

        return {
            "compatible_methods": compatible_methods,
            "incompatible_methods": incompatible_methods,
            "total_compatible": len(compatible_methods),
        }

    def validate_dependency_resolution_order(
        self, dependency_graph: Dict[str, Any]
    ) -> Dict[str, Any]:
        """Validate dependency resolution order."""
        try:
            # Simple topological sort to check for circular dependencies
            visited = set()
            temp_visited = set()
            order = []

            def visit(node: str) -> None:
                if node in temp_visited:
                    raise ValueError(f"Circular dependency detected involving {node}")
                if node in visited:
                    return

                temp_visited.add(node)
                for dep in dependency_graph.get(node, []):
                    visit(dep)
                temp_visited.remove(node)
                visited.add(node)
                order.append(node)

            for node in dependency_graph:
                if node not in visited:
                    visit(node)

            return {"valid": True, "order": order, "circular_dependencies": []}

        except ValueError as e:
            return {"valid": False, "order": [], "circular_dependencies": [str(e)]}

    def _report_validation_error(self, component: str, error_type: str, message: str) -> None:
        """Report validation error (internal method)."""
        self.logger.error(f"Validation error in {component}: {error_type} - {message}")

    def handle_system_degradation(self, scenarios: List[Dict[str, Any]]) -> Dict[str, Any]:
        """Handle system degradation scenarios."""
        degradation_status: Dict[str, Any] = {
            "active_degradations": [],
            "critical_issues": 0,
            "warning_issues": 0,
        }

        for scenario in scenarios:
            severity = scenario.get("severity", "warning")
            if severity == "critical":
                degradation_status["critical_issues"] += 1
            else:
                degradation_status["warning_issues"] += 1
            degradation_status["active_degradations"].append(scenario)

        return degradation_status

    def activate_fallback_system(
        self,
        primary_systems: List[Dict[str, Any]],
        fallback_systems: List[Dict[str, Any]],
    ) -> Dict[str, Any]:
        """Activate fallback systems when primary fail."""
        for primary in primary_systems:
            if not primary.get("available", True):
                # Find corresponding fallback
                for fallback in fallback_systems:
                    if fallback["name"] == primary["name"]:
                        self.logger.info(f"Activated fallback system: {fallback['name']}")
                        return {"active_system": fallback["name"], "status": "active"}

        return {"active_system": None, "status": "no_fallback_needed"}

    def recover_from_partial_failure(
        self, failed_components: List[str], working_components: List[str]
    ) -> Dict[str, Any]:
        """Recover from partial system failures."""
        recovery_result = {
            "recovery_strategy": "disable_failed",
            "disabled_components": failed_components,
            "active_components": working_components,
            "system_functional": len(working_components) > 0,
        }

        return recovery_result

    def handle_timeout(self, operation: Callable[[], Any], timeout_seconds: int) -> Dict[str, Any]:
        """Handle operation timeout.

        Uses ``SIGALRM`` where it exists (POSIX, main thread). Elsewhere (Windows, or a worker
        thread) the operation runs in a daemon thread and is abandoned after the timeout; Python
        cannot interrupt a running thread, so it may keep running in the background.
        """
        import signal
        import sys
        import threading

        if sys.platform != "win32" and threading.current_thread() is threading.main_thread():

            def timeout_handler(signum: int, frame: Any) -> None:
                raise TimeoutError(f"Operation timed out after {timeout_seconds} seconds")

            signal.signal(signal.SIGALRM, timeout_handler)
            signal.alarm(timeout_seconds)
            try:
                result = operation()
                signal.alarm(0)  # Cancel timeout
                return {"success": True, "result": result, "timed_out": False}
            except TimeoutError:
                return {"success": False, "result": None, "timed_out": True}
            finally:
                signal.alarm(0)  # Ensure timeout is cancelled

        outcome: Dict[str, Any] = {}

        def runner() -> None:
            try:
                outcome["result"] = operation()
            except BaseException as exc:  # reported below, never lost
                outcome["error"] = exc

        worker = threading.Thread(target=runner, name="apgi-timeout-op", daemon=True)
        worker.start()
        worker.join(timeout_seconds)
        if worker.is_alive():
            return {"success": False, "result": None, "timed_out": True}
        if "error" in outcome:
            if isinstance(outcome["error"], TimeoutError):
                return {"success": False, "result": None, "timed_out": True}
            raise outcome["error"]
        return {"success": True, "result": outcome["result"], "timed_out": False}


# Convenience functions


def run_quick_validation(
    controller: MainApplicationController,
) -> SystemValidationReport:
    """Run a quick validation of the system."""
    validator = SystemValidator(controller)
    return validator.run_validation(ValidationLevel.BASIC)


def run_comprehensive_validation(
    controller: MainApplicationController,
) -> SystemValidationReport:
    """Run comprehensive validation of the system."""
    validator = SystemValidator(controller)
    return validator.run_validation(ValidationLevel.COMPREHENSIVE)
