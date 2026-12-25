"""Clinical assessment and classification tools for APGI Framework.

This module provides tools for:
- Disorder classification (GAD, panic disorder, social anxiety)
- Treatment response prediction
- Clinical parameter extraction
- Longitudinal tracking
"""

from typing import Any, Dict, List, Optional

import numpy as np
from scipy import stats

from .disorder_classification import (
    ClassificationResult,
    DisorderClassification,
    DisorderType,
    NeuralSignatureProfile,
)
from .parameter_extraction import (
    AssessmentBattery,
    ClinicalParameterExtractor,
    ClinicalParameters,
    ReliabilityMetrics,
)
from .treatment_prediction import (
    BaselineParameters,
    TreatmentPrediction,
    TreatmentPredictor,
    TreatmentType,
)


# Mock classes for testing
class PatientDataManager:
    """Mock patient data manager for testing purposes."""

    def __init__(self) -> None:
        self.patients: Dict[str, Any] = {}

    def add_patient(self, patient_id: str, patient_data: Dict[str, Any]) -> None:
        """Add a patient record."""
        self.patients[patient_id] = patient_data

    def get_patient(self, patient_id: str) -> Optional[Dict[str, Any]]:
        """Get patient data by ID."""
        return self.patients.get(patient_id)

    def update_patient(self, patient_id: str, updates: Dict[str, Any]) -> None:
        """Update patient data."""
        if patient_id in self.patients:
            self.patients[patient_id].update(updates)

    def list_patients(self) -> List[str]:
        """List all patient IDs."""
        return list(self.patients.keys())


class InterventionTracker:
    """Mock intervention tracker for testing purposes."""

    def __init__(self) -> None:
        self.interventions: Dict[str, Dict[str, Any]] = {}
        self.patient_interventions: Dict[str, List[str]] = {}

    def add_intervention(self, intervention_data: Dict[str, Any]) -> Dict[str, Any]:
        intervention_id = f"intervention_{hash(str(intervention_data)) % 10000:04d}"
        intervention = {
            "intervention_id": intervention_id,
            "data": intervention_data,
            "start_date": "2024-01-01",
            "status": "active",
        }
        self.interventions[intervention_id] = intervention

        # Link to patient if patient_id is provided
        patient_id = intervention_data.get("patient_id")
        if patient_id:
            if patient_id not in self.patient_interventions:
                self.patient_interventions[patient_id] = []
            self.patient_interventions[patient_id].append(intervention_id)

        return intervention

    def get_patient_interventions(self, patient_id: str) -> List[Dict[str, Any]]:
        """Get all interventions for a patient."""
        intervention_ids = self.patient_interventions.get(patient_id, [])
        return [self.interventions[iid] for iid in intervention_ids if iid in self.interventions]


class OutcomeAnalyzer:
    """Pre/post comparison of measured outcome scores.

    One pair of scores gives a change score only. An effect size and a p-value need the
    paired scores of several people (``baseline_scores`` and ``post_treatment_scores``).
    """

    def __init__(self) -> None:
        self.outcomes: Dict[str, Dict[str, Any]] = {}

    def analyze_outcomes(self, outcome_data: Dict[str, Any]) -> Dict[str, Any]:
        """Change score, plus paired statistics when at least three pairs are supplied."""
        before = np.atleast_1d(
            np.asarray(
                outcome_data.get("baseline_scores", outcome_data.get("baseline_score")), float
            )
        )
        after = np.atleast_1d(
            np.asarray(
                outcome_data.get("post_treatment_scores", outcome_data.get("post_treatment_score")),
                float,
            )
        )
        if before.shape != after.shape or not (
            np.isfinite(before).all() and np.isfinite(after).all()
        ):
            raise ValueError("Measured baseline and post-treatment scores are both required")

        change = after - before
        effect_size: Optional[float] = None
        p_value: Optional[float] = None
        if change.size >= 3 and change.std(ddof=1) > 0:
            effect_size = float(change.mean() / change.std(ddof=1))
            p_value = float(stats.ttest_rel(after, before).pvalue)

        analysis_id = f"analysis_{len(self.outcomes):04d}"
        result = {
            "analysis_id": analysis_id,
            "n": int(change.size),
            "improvement_score": float(change.mean()),
            "baseline_score": float(before.mean()),
            "post_treatment_score": float(after.mean()),
            "effect_size_dz": effect_size,
            "p_value": p_value,
        }
        self.outcomes[analysis_id] = result
        return result

    def track_progress(self, intervention_data: Dict[str, Any]) -> Dict[str, float]:
        """Track intervention progress."""
        sessions_completed = intervention_data.get("sessions_completed", 0)
        total_sessions = intervention_data.get("total_sessions", 36)
        adherence_rate = sessions_completed / total_sessions if total_sessions > 0 else 0

        return {
            "sessions_completed": sessions_completed,
            "total_sessions": total_sessions,
            "adherence_rate": round(adherence_rate, 2),
            "progress_percentage": round(adherence_rate * 100, 1),
        }


__all__ = [
    "DisorderClassification",
    "DisorderType",
    "ClassificationResult",
    "NeuralSignatureProfile",
    "TreatmentPredictor",
    "TreatmentType",
    "TreatmentPrediction",
    "BaselineParameters",
    "ClinicalParameterExtractor",
    "ClinicalParameters",
    "AssessmentBattery",
    "ReliabilityMetrics",
    "PatientDataManager",
    "InterventionTracker",
    "OutcomeAnalyzer",
]
