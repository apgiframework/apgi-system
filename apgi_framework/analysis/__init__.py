"""Analysis components for the APGI Framework.

This module contains statistical analysis tools, validation frameworks,
and reporting capabilities for comprehensive APGI falsification testing.
"""

import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats as scipy_stats

from .analysis_engine import AnalysisEngine
from .analysis_engine import AnalysisResult as EngineAnalysisResult
from .bayesian_models import (
    HierarchicalBayesianModel,
    IgnitionProbabilityCalculator,
    ParameterDistribution,
    ParameterEstimates,
    StanModelCompiler,
    SurpriseAccumulator,
)
from .effect_size_calculator import (
    BootstrapResult,
    ConfidenceIntervalMethod,
    EffectSizeCalculator,
    EffectSizeResult,
    EffectSizeType,
    get_effect_size_guidelines,
)
from .parameter_estimation import (
    ConvergenceDiagnostics,
    ConvergenceDiagnosticsCalculator,
    FitResults,
    IndividualParameterEstimator,
    JointParameterFitter,
    ParameterExtractor,
)
from .parameter_recovery import (
    GroundTruthParameters,
    ParameterRecoveryValidator,
    RecoveryAnalyzer,
    RecoveryMetrics,
    RecoveryResults,
    SyntheticDataGenerator,
    ValidationReportGenerator,
)
from .predictive_validity import (
    BodyVigilanceScaleAnalyzer,
    ComparativeValidityResult,
    ContinuousPerformanceTask,
    EmotionalInterferenceTask,
    PredictivePowerComparator,
    PredictiveValidityFramework,
    TaskPerformance,
    ValidityResult,
)
from .replication_tracker import (
    ExperimentResult,
    PowerAnalysisMethod,
    PowerAnalysisResult,
    PowerAnalyzer,
    ReplicationStatus,
    ReplicationSummary,
    ReplicationTracker,
)
from .sample_size_validator import (
    PowerReport,
    SampleSizeRequirement,
    SampleSizeValidator,
    TestRequirement,
    ValidationResult,
    ValidationStatus,
)
from .statistical_report_generator import (
    FalsificationAssessment,
    FalsificationConclusion,
    PublicationReport,
    ReportFormat,
    StatisticalReportGenerator,
    StatisticalSummary,
)
from .statistical_tester import (
    ClusterCorrectionResult,
    CorrectionMethod,
    StatisticalResult,
    StatisticalTester,
    TestType,
)
from .system_analyzer import AnalysisResults, SystemAnalyzer, analyze_simulation_run


class StatisticalAnalyzer:
    """Two-group comparison for the workflow layer."""

    def __init__(self) -> None:
        self.analysis_results: Dict[str, Any] = {}

    def analyze_results(self, data: Any) -> Dict[str, Any]:
        """Welch t-test and Cohen's d between ``data["group1"]`` and ``data["group2"]``.

        Raises ``ValueError`` when the two samples are missing or too small, so that no
        statistic is ever reported without data behind it.
        """
        groups = (
            [data.get(name) for name in ("group1", "group2")]
            if isinstance(data, dict)
            else [None, None]
        )
        if any(group is None or len(group) < 2 for group in groups):
            raise ValueError(
                "statistical analysis needs 'group1' and 'group2', each with at least two "
                "observations"
            )
        first, second = (np.asarray(group, dtype=float) for group in groups)
        test = scipy_stats.ttest_ind(first, second, equal_var=False)
        interval = test.confidence_interval(0.95)
        pooled = np.sqrt(
            ((first.size - 1) * first.var(ddof=1) + (second.size - 1) * second.var(ddof=1))
            / (first.size + second.size - 2)
        )
        analysis_id = f"analysis_{uuid.uuid4().hex[:12]}"
        result = {
            "analysis_id": analysis_id,
            "test": "Welch t-test",
            "statistic": float(test.statistic),
            "p_value": float(test.pvalue),
            "confidence_interval": [float(interval.low), float(interval.high)],
            "cohens_d": float((first.mean() - second.mean()) / pooled) if pooled > 0 else None,
            "n": [int(first.size), int(second.size)],
            "timestamp": datetime.now(timezone.utc).isoformat(),
        }
        self.analysis_results[analysis_id] = result
        return result

    def get_analysis(self, analysis_id: str) -> Optional[Dict[str, Any]]:
        """Get analysis result by ID."""
        return self.analysis_results.get(analysis_id)


class ProgressiveAnalyzer:
    """Ordered list of analysis steps and their completion state."""

    def __init__(self) -> None:
        self.analysis_steps: List[Dict[str, Any]] = []
        self.current_step = 0

    def add_analysis_step(self, step_data: Any) -> Dict[str, Any]:
        """Add an analysis step."""
        step_id = f"step_{len(self.analysis_steps)}"
        step = {
            "step_id": step_id,
            "step_data": step_data,
            "completed": False,
            "timestamp": "2024-01-01T00:00:00Z",
        }
        self.analysis_steps.append(step)
        return step

    def complete_step(self, step_id: str) -> None:
        """Mark an analysis step as completed."""
        for step in self.analysis_steps:
            if step["step_id"] == step_id:
                step["completed"] = True
                break

    def get_progress(self) -> Dict[str, Any]:
        """Get analysis progress."""
        completed = sum(1 for step in self.analysis_steps if step["completed"])
        return {
            "total_steps": len(self.analysis_steps),
            "completed_steps": completed,
            "progress_percentage": (
                (completed / len(self.analysis_steps) * 100) if self.analysis_steps else 0
            ),
        }


class ReplicationChecker:
    """Compare an original effect with its replication."""

    def check_replication(self, original_result: Any, replication_result: Any) -> Dict[str, Any]:
        """Same sign, and the replication interval excludes zero.

        Each argument needs ``effect_size``; the replication also needs a two-element
        ``confidence_interval``.
        """
        try:
            original = float(original_result["effect_size"])
            replication = float(replication_result["effect_size"])
            low, high = (float(x) for x in replication_result["confidence_interval"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(
                "replication needs numeric effect sizes and the replication's interval"
            ) from exc
        return {
            "replication_successful": original * replication > 0 and not low <= 0.0 <= high,
            "effect_size_ratio": replication / original if original else None,
            "original_result": original_result,
            "replication_result": replication_result,
        }


class CrossModalAnalyzer:
    """Correlation between two simultaneously sampled modalities."""

    def analyze_cross_modal(self, modality1_data: Any, modality2_data: Any) -> Dict[str, Any]:
        """Pearson correlation of two equally long one-dimensional signals."""
        first = np.asarray(modality1_data, dtype=float)
        second = np.asarray(modality2_data, dtype=float)
        if first.ndim != 1 or first.shape != second.shape or first.size < 3:
            raise ValueError("cross-modal analysis needs two equally long 1-D signals (n >= 3)")
        result = scipy_stats.pearsonr(first, second)
        return {
            "correlation": float(result.statistic),
            "p_value": float(result.pvalue),
            "n": int(first.size),
        }


__all__ = [
    # Statistical Testing
    "StatisticalTester",
    "StatisticalResult",
    "TestType",
    "CorrectionMethod",
    "ClusterCorrectionResult",
    # Effect Size Calculation
    "EffectSizeCalculator",
    "EffectSizeResult",
    "BootstrapResult",
    "EffectSizeType",
    "ConfidenceIntervalMethod",
    "get_effect_size_guidelines",
    # Replication and Power Analysis
    "ReplicationTracker",
    "PowerAnalyzer",
    "ExperimentResult",
    "ReplicationSummary",
    "PowerAnalysisResult",
    "ReplicationStatus",
    "PowerAnalysisMethod",
    # Sample Size Validation
    "SampleSizeValidator",
    "ValidationResult",
    "PowerReport",
    "ValidationStatus",
    "TestRequirement",
    "SampleSizeRequirement",
    # Report Generation
    "StatisticalReportGenerator",
    "StatisticalSummary",
    "PublicationReport",
    "FalsificationAssessment",
    "FalsificationConclusion",
    "ReportFormat",
    # Bayesian Modeling
    "HierarchicalBayesianModel",
    "SurpriseAccumulator",
    "IgnitionProbabilityCalculator",
    "StanModelCompiler",
    "ParameterDistribution",
    "ParameterEstimates",
    # Parameter Estimation Pipeline
    "JointParameterFitter",
    "ParameterExtractor",
    "ConvergenceDiagnosticsCalculator",
    "IndividualParameterEstimator",
    "ConvergenceDiagnostics",
    "FitResults",
    # Parameter Recovery Validation
    "SyntheticDataGenerator",
    "ParameterRecoveryValidator",
    "RecoveryAnalyzer",
    "ValidationReportGenerator",
    "GroundTruthParameters",
    "RecoveryMetrics",
    "RecoveryResults",
    # Predictive Validity Testing
    "EmotionalInterferenceTask",
    "ContinuousPerformanceTask",
    "BodyVigilanceScaleAnalyzer",
    "PredictivePowerComparator",
    "PredictiveValidityFramework",
    "TaskPerformance",
    "ValidityResult",
    "ComparativeValidityResult",
    # Analysis Engine
    "AnalysisEngine",
    # System Analysis
    "SystemAnalyzer",
    "analyze_simulation_run",
    "AnalysisResults",
    # Workflow helpers
    "StatisticalAnalyzer",
    "ProgressiveAnalyzer",
    "ReplicationChecker",
    "CrossModalAnalyzer",
]
