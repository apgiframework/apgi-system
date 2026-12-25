#!/usr/bin/env python3
"""
Data Validation Utilities for APGI Framework
============================================

Comprehensive data validation and quality assessment tools
for multimodal physiological data.
"""

import json
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional, Union

import numpy as np
import pandas as pd

try:
    import h5py

    HDF5_AVAILABLE = True
except ImportError:
    HDF5_AVAILABLE = False


@dataclass
class ValidationConfig:
    """Configuration for data validation thresholds."""

    # Missing data thresholds
    missing_data_threshold: float = 10.0  # percentage

    # Outlier thresholds
    outlier_threshold: float = 5.0  # percentage
    outlier_zscore_threshold: float = 1.5
    quartile_q1: float = 0.25  # First quartile for IQR
    quartile_q3: float = 0.75  # Third quartile for IQR
    extreme_value_percentage_threshold: float = 0.01  # 1% threshold for extreme values

    # Signal quality thresholds
    signal_quality_threshold: float = 70.0  # percentage
    extreme_value_zscore: float = 5.0
    repeated_values_threshold: float = 0.1  # percentage of unique values
    jump_detection_threshold: float = 0.001  # percentage of jumps
    jump_std_multiplier: float = 5.0

    # Temporal consistency thresholds
    temporal_irregular_threshold: float = 5.0  # percentage
    temporal_quality_threshold: float = 80.0

    # Data range thresholds
    eeg_min_range: float = -500.0  # microvolts
    eeg_max_range: float = 500.0
    pupil_min_range: float = 1.0  # mm
    pupil_max_range: float = 10.0
    eda_min_range: float = 0.0  # microsiemens
    eda_max_range: float = 10.0
    hr_min_range: float = 30.0  # BPM
    hr_max_range: float = 200.0

    # Overall quality thresholds
    overall_poor_threshold: float = 70.0
    overall_acceptable_threshold: float = 85.0

    # Default filter parameters
    default_low_freq: float = 0.5  # Hz
    default_high_freq: float = 40.0  # Hz
    default_cutoff_freq: float = 40.0  # Hz
    default_sampling_rate: float = 1000.0  # Hz


class DataValidator:
    """Comprehensive data validation for APGI framework."""

    def __init__(self, strict_mode: bool = False, config: Optional[ValidationConfig] = None):
        self.strict_mode = strict_mode
        self.config = config or ValidationConfig()
        self.validation_results: Dict[str, Any] = {}

    def validate_file_format(self, file_path: Union[str, Path]) -> Dict:
        """Validate file format and structure."""
        file_path = Path(file_path)
        results: Dict[str, Any] = {
            "file_valid": False,
            "format_valid": False,
            "errors": [],
            "warnings": [],
        }

        if not file_path.exists():
            results["errors"].append(f"File does not exist: {file_path}")
            return results

        try:
            if file_path.suffix.lower() == ".csv":
                df = pd.read_csv(file_path)
                results["is_readable"] = True
                results["format_valid"] = self._validate_csv_structure(df, results)
            elif file_path.suffix.lower() == ".json":
                with open(file_path, "r") as f:
                    data = json.load(f)
                results["is_readable"] = True
                results["format_valid"] = self._validate_json_structure(data, results)
            elif file_path.suffix.lower() == ".h5" or file_path.suffix.lower() == ".hdf5":
                if not HDF5_AVAILABLE:
                    results["errors"].append("HDF5 support not available - install h5py")
                    return results
                df = self._read_hdf5_file(file_path)
                results["is_readable"] = True
                results["format_valid"] = self._validate_hdf5_structure(df, results)
            else:
                results["errors"].append(f"Unsupported file format: {file_path.suffix}")
        except (
            FileNotFoundError,
            PermissionError,
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            json.JSONDecodeError,
            UnicodeDecodeError,
        ) as e:
            results["errors"].append(f"Error reading file: {type(e).__name__}: {e}")

        return results

    def validate_dataset_structure(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Validate the structure of a dataset."""
        result: Dict[str, Any] = {"valid": True, "errors": [], "warnings": []}

        required_columns = ["timestamp", "eeg_fz", "pupil_diameter", "eda"]
        missing_columns = [col for col in required_columns if col not in df.columns]

        if missing_columns:
            result["valid"] = False
            result["errors"].append(f"Missing required columns: {missing_columns}")

        return result

    def validate_structure(self, data: Any, schema: Dict[str, Any]) -> bool:
        """Validate data structure against a JSON schema."""
        try:
            # Simple schema validation implementation
            if not isinstance(data, dict):
                return False

            # Check required properties
            required = schema.get("required", [])
            for prop in required:
                if prop not in data:
                    return False

            # Check property types
            properties = schema.get("properties", {})
            for prop, prop_schema in properties.items():
                if prop in data:
                    expected_type = prop_schema.get("type")
                    if expected_type:
                        if expected_type == "string" and not isinstance(data[prop], str):
                            return False
                        elif expected_type == "number" and not isinstance(data[prop], (int, float)):
                            return False
                        elif expected_type == "boolean" and not isinstance(data[prop], bool):
                            return False
                        elif expected_type == "array" and not isinstance(data[prop], list):
                            return False
                        elif expected_type == "object" and not isinstance(data[prop], dict):
                            return False

            return True
        except Exception:
            return False

    def _validate_csv_structure(self, df: pd.DataFrame, results: Dict[str, Any]) -> bool:
        """Validate CSV DataFrame structure."""
        required_columns = ["timestamp", "eeg_fz", "pupil_diameter", "eda"]

        # Check required columns
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            results["errors"].append(f"Missing required columns: {missing_columns}")
            return False

        # Check data types
        for col in required_columns:
            if col == "timestamp":
                if not pd.api.types.is_datetime64_any_dtype(df[col]):
                    try:
                        pd.to_datetime(df[col])
                    except (ValueError, TypeError):
                        results["errors"].append(f"Column {col} cannot be converted to datetime")
                        return False
            else:
                if not pd.api.types.is_numeric_dtype(df[col]):
                    try:
                        pd.to_numeric(df[col], errors="coerce")
                    except (ValueError, TypeError):
                        results["errors"].append(f"Column {col} cannot be converted to numeric")
                        return False

        # Check for missing values
        missing_counts = df[required_columns].isnull().sum()
        if missing_counts.any():
            results["warnings"].append(
                f"Missing values found: {missing_counts[missing_counts > 0].to_dict()}"
            )

        # Check data ranges using configurable thresholds
        self._validate_data_ranges(df, results)

        return len(results["errors"]) == 0

    def _validate_json_structure(self, data: Dict, results: Dict[str, Any]) -> bool:
        """Validate JSON data structure."""
        is_valid = True

        if not isinstance(data, dict):
            results["errors"].append("JSON root must be an object")  # type: ignore[unreachable]
            return False

        # Check for required sections
        if is_valid and "metadata" not in data:
            results["errors"].append("Missing 'metadata' section")
            is_valid = False

        if is_valid and "data" not in data:
            results["errors"].append("Missing 'data' section")
            return False

        # Validate metadata
        metadata = data["metadata"]
        required_metadata = ["subject_id", "session_id", "sampling_rate", "duration"]
        for field in required_metadata:
            if field not in metadata:
                results["errors"].append(f"Missing metadata field: {field}")

        # Validate data records
        data_records = data["data"]
        if not isinstance(data_records, list):
            results["errors"].append("'data' section must be a list")
            return False

        if len(data_records) == 0:
            results["errors"].append("'data' section is empty")
            return False

        # Check first record structure
        first_record = data_records[0]
        required_fields = ["timestamp", "eeg_fz", "pupil_diameter", "eda"]
        for field in required_fields:
            if field not in first_record:
                results["errors"].append(f"Missing data field: {field}")

        return len(results["errors"]) == 0

    def _validate_data_ranges(self, df: pd.DataFrame, results: Dict[str, Any]) -> None:
        """Validate physiological data ranges."""
        # EEG ranges (microvolts)
        eeg_cols = [col for col in df.columns if col.startswith("eeg")]
        for col in eeg_cols:
            if col in df.columns:
                eeg_data = df[col].dropna()
                if len(eeg_data) > 0:
                    eeg_min, eeg_max = eeg_data.min(), eeg_data.max()
                    if eeg_min < self.config.eeg_min_range or eeg_max > self.config.eeg_max_range:
                        results["warnings"].append(
                            f"{col}: Unusual EEG range ({eeg_min:.2f} to {eeg_max:.2f} μV)"
                        )

        # Pupil diameter (mm)
        if "pupil_diameter" in df.columns:
            pupil_data = df["pupil_diameter"].dropna()
            if len(pupil_data) > 0:
                pupil_min, pupil_max = pupil_data.min(), pupil_data.max()
                if (
                    pupil_min < self.config.pupil_min_range
                    or pupil_max > self.config.pupil_max_range
                ):
                    results["warnings"].append(
                        f"Pupil diameter: Unusual range ({pupil_min:.2f} to {pupil_max:.2f} mm)"
                    )

        # EDA (microsiemens)
        if "eda" in df.columns:
            eda_data = df["eda"].dropna()
            if len(eda_data) > 0:
                eda_min, eda_max = eda_data.min(), eda_data.max()
                if eda_min < self.config.eda_min_range or eda_max > self.config.eda_max_range:
                    results["warnings"].append(
                        f"EDA: Unusual range ({eda_min:.3f} to {eda_max:.3f} μS)"
                    )

        # Heart rate (BPM)
        if "heart_rate" in df.columns:
            hr_data = df["heart_rate"].dropna()
            if len(hr_data) > 0:
                hr_min, hr_max = hr_data.min(), hr_data.max()
                if hr_min < self.config.hr_min_range or hr_max > self.config.hr_max_range:
                    results["warnings"].append(
                        f"Heart rate: Unusual range ({hr_min:.1f} to {hr_max:.1f} BPM)"
                    )

    def validate_data_quality(self, df: pd.DataFrame) -> Dict:
        """Assess data quality metrics."""
        quality_metrics: Dict[str, Any] = {
            "total_samples": len(df),
            "missing_data": {},
            "outliers": {},
            "signal_quality": {},
            "temporal_consistency": {},
            "overall_score": 0.0,
        }

        # Missing data analysis
        for col in df.columns:
            if df[col].dtype in ["float64", "int64"]:
                missing_count = df[col].isnull().sum()
                missing_percent = (missing_count / len(df)) * 100 if len(df) > 0 else 0.0
                quality_metrics["missing_data"][col] = {
                    "count": int(missing_count),
                    "percentage": float(missing_percent),
                }

        # Outlier detection using configurable threshold
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col in df.columns:
                data = df[col].dropna()
                if len(data) > 0:
                    Q1 = data.quantile(self.config.quartile_q1)
                    Q3 = data.quantile(self.config.quartile_q3)
                    IQR = Q3 - Q1
                    lower_bound = Q1 - self.config.outlier_zscore_threshold * IQR
                    upper_bound = Q3 + self.config.outlier_zscore_threshold * IQR

                    outliers = data[(data < lower_bound) | (data > upper_bound)]
                    quality_metrics["outliers"][col] = {
                        "count": len(outliers),
                        "percentage": (len(outliers) / len(data)) * 100,
                    }

        # Signal quality metrics
        if "eeg_fz" in df.columns:
            quality_metrics["signal_quality"]["eeg_fz"] = self._assess_signal_quality(df["eeg_fz"])

        if "pupil_diameter" in df.columns:
            quality_metrics["signal_quality"]["pupil_diameter"] = self._assess_signal_quality(
                df["pupil_diameter"]
            )

        if "eda" in df.columns:
            quality_metrics["signal_quality"]["eda"] = self._assess_signal_quality(df["eda"])

        # Temporal consistency
        if "timestamp" in df.columns:
            quality_metrics["temporal_consistency"] = self._assess_temporal_consistency(df)

        # Calculate overall quality score
        quality_metrics["overall_score"] = self._calculate_quality_score(quality_metrics)

        return quality_metrics

    def _assess_signal_quality(self, signal: pd.Series) -> Dict[str, Any]:
        """Assess quality of a physiological signal."""
        signal_clean = signal.dropna()
        if len(signal_clean) == 0:
            return {"score": 0.0, "issues": ["No valid data"]}

        issues = []
        score = 100.0

        # Check for flat segments using configurable threshold
        if len(signal_clean.unique()) < len(signal_clean) * self.config.repeated_values_threshold:
            issues.append("Many repeated values")
            score -= 20

        # Check for extreme values
        signal_mean = signal_clean.mean()
        signal_std = signal_clean.std()

        if signal_std == 0:
            issues.append("No signal variation")
            score -= 30
        else:
            z_scores = np.abs((signal_clean - signal_mean) / signal_std)
            extreme_count = (z_scores > self.config.extreme_value_zscore).sum()
            if extreme_count > len(signal_clean) * self.config.extreme_value_percentage_threshold:
                issues.append(f"Many extreme values ({extreme_count})")
                score -= 15

        # Check for sudden jumps using configurable thresholds
        if len(signal_clean) > 1:
            diff = np.diff(signal_clean)
            jump_threshold = signal_std * self.config.jump_std_multiplier
            jumps = np.abs(diff) > jump_threshold
            if jumps.sum() > len(diff) * self.config.jump_detection_threshold:
                issues.append("Sudden jumps detected")
                score -= 10

        return {
            "score": max(0, score),
            "issues": issues,
            "mean": float(signal_mean),
            "std": float(signal_std),
            "samples": len(signal_clean),
        }

    def _assess_temporal_consistency(self, df: pd.DataFrame) -> Dict[str, Any]:
        """Assess temporal consistency of the data."""
        if "timestamp" not in df.columns:
            return {"score": 0.0, "issues": ["No timestamp column"]}

        try:
            timestamps = pd.to_datetime(df["timestamp"])
            time_diffs = timestamps.diff().dropna()

            issues = []
            score = 100.0

            # Check for irregular sampling
            if len(time_diffs) > 0:
                expected_interval = time_diffs.mode().iloc[0]  # Most common interval
                irregular_diffs = time_diffs[time_diffs != expected_interval]

                if len(irregular_diffs) > len(time_diffs) * (
                    self.config.temporal_irregular_threshold / 100
                ):
                    issues.append(f"Irregular sampling: {len(irregular_diffs)} irregular intervals")
                    score -= 20

                # Check for gaps
                large_gaps = time_diffs[time_diffs > expected_interval * 2]
                if len(large_gaps) > 0:
                    issues.append(f"Data gaps: {len(large_gaps)} large gaps detected")
                    score -= 15

            return {
                "score": max(0, score),
                "issues": issues,
                "expected_interval": (str(expected_interval) if len(time_diffs) > 0 else "unknown"),
                "total_duration": (
                    str(timestamps.iloc[-1] - timestamps.iloc[0])
                    if len(timestamps) > 1
                    else "unknown"
                ),
            }

        except (
            pd.errors.EmptyDataError,
            pd.errors.ParserError,
            ValueError,
            TypeError,
            OverflowError,
            MemoryError,
        ) as e:
            return {
                "score": 0.0,
                "issues": [f"Error processing timestamps: {type(e).__name__}: {e}"],
            }

    def _calculate_quality_score(self, metrics: Dict) -> float:
        """Calculate overall data quality score."""
        score = 100.0

        # Penalize missing data using configurable threshold
        total_missing = sum(info["percentage"] for info in metrics["missing_data"].values())
        if total_missing > self.config.missing_data_threshold:
            score -= min(30, total_missing / 2)

        # Penalize outliers using configurable threshold
        total_outliers = sum(info["percentage"] for info in metrics["outliers"].values())
        if total_outliers > self.config.outlier_threshold:
            score -= min(20, total_outliers)

        # Penalize poor signal quality using configurable threshold
        signal_scores = [info["score"] for info in metrics["signal_quality"].values()]
        if signal_scores:
            avg_signal_score = sum(signal_scores) / len(signal_scores)
            if avg_signal_score < self.config.signal_quality_threshold:
                score -= (100 - avg_signal_score) * 0.3

        # Penalize temporal inconsistency using configurable threshold
        if "temporal_consistency" in metrics:
            temporal_score = metrics["temporal_consistency"]["score"]
            if temporal_score < self.config.temporal_quality_threshold:
                score -= (100 - temporal_score) * 0.2

        return max(0, score)

    def generate_validation_report(self, file_path: Union[str, Path]) -> Dict[str, Any]:
        """Generate comprehensive validation report."""
        file_path = Path(file_path)

        report: Dict[str, Any] = {
            "file_info": self.validate_file_format(file_path),
            "data_quality": {},
            "recommendations": [],
            "validation_timestamp": datetime.now().isoformat(),
            "validator_version": "1.0.0",
        }

        # Load data for quality assessment
        if report["file_info"]["is_readable"] and "file_info" in report:
            try:
                if file_path.suffix.lower() == ".csv":
                    df = pd.read_csv(file_path)
                elif file_path.suffix.lower() == ".json":
                    with open(file_path, "r") as f:
                        data = json.load(f)
                    df = pd.DataFrame(data["data"])

                report["data_quality"] = self.validate_data_quality(df)
                report["recommendations"] = self._generate_recommendations(report)

            except (
                FileNotFoundError,
                PermissionError,
                pd.errors.EmptyDataError,
                pd.errors.ParserError,
                json.JSONDecodeError,
                UnicodeDecodeError,
                ValueError,
                TypeError,
                MemoryError,
            ) as e:
                report["data_quality"]["error"] = f"{type(e).__name__}: {e}"

        return report

    def _generate_recommendations(self, report: Dict) -> List[str]:
        """Generate data improvement recommendations."""
        recommendations = []

        # File format recommendations
        if report["file_info"]["errors"]:
            recommendations.append("Fix file format errors before processing")

        # Missing data recommendations using configurable threshold
        missing_data = report["data_quality"].get("missing_data", {})
        for col, info in missing_data.items():
            if info["percentage"] > self.config.missing_data_threshold:
                recommendations.append(f"Consider imputation or removal of missing data in {col}")

        # Outlier recommendations using configurable threshold
        outliers = report["data_quality"].get("outliers", {})
        for col, info in outliers.items():
            if info["percentage"] > self.config.outlier_threshold:
                recommendations.append(f"Review outliers in {col} ({info['percentage']:.1f}%)")

        # Signal quality recommendations using configurable threshold
        signal_quality = report["data_quality"].get("signal_quality", {})
        for col, info in signal_quality.items():
            if info["score"] < self.config.signal_quality_threshold:
                recommendations.append(
                    f"Improve signal quality for {col}: {', '.join(info['issues'])}"
                )

        # Temporal consistency recommendations using configurable threshold
        temporal = report["data_quality"].get("temporal_consistency", {})
        if temporal.get("score", 100) < self.config.temporal_quality_threshold:
            recommendations.append(
                f"Address temporal consistency issues: {', '.join(temporal.get('issues', []))}"
            )

        # Overall quality recommendations using configurable thresholds
        overall_score = report["data_quality"].get("overall_score", 100)
        if overall_score < self.config.overall_poor_threshold:
            recommendations.append(
                "Overall data quality is poor - consider data cleaning and preprocessing"
            )
        elif overall_score < self.config.overall_acceptable_threshold:
            recommendations.append(
                "Data quality is acceptable but could be improved with preprocessing"
            )

        return recommendations

    def _read_hdf5_file(self, file_path: Path) -> pd.DataFrame:
        """Read HDF5 file and convert to DataFrame."""
        try:
            with h5py.File(file_path, "r") as f:
                # Check if data is stored as a dataset or group
                if "data" in f:
                    if isinstance(f["data"], h5py.Dataset):
                        # Direct dataset
                        data = f["data"][:]
                        if "columns" in f.attrs:
                            columns = f.attrs["columns"]
                            if isinstance(columns, (list, np.ndarray)):
                                columns = list(columns)
                        else:
                            # Generate column names
                            columns = [f"col_{i}" for i in range(data.shape[1])]
                        return pd.DataFrame(data, columns=columns)
                    else:
                        # Group structure - convert each dataset
                        data_dict = {}
                        for key in f["data"].keys():
                            if isinstance(f["data"][key], h5py.Dataset):
                                data_dict[key] = f["data"][key][:]
                        return pd.DataFrame(data_dict)
                else:
                    # Root level datasets
                    data_dict = {}
                    for key in f.keys():
                        if isinstance(f[key], h5py.Dataset):
                            data_dict[key] = f[key][:]
                    return pd.DataFrame(data_dict)
        except (OSError, ValueError, KeyError) as e:
            raise ValueError(f"Error reading HDF5 file: {e}")

    def _validate_hdf5_structure(self, df: pd.DataFrame, results: Dict[str, Any]) -> bool:
        """Validate HDF5 DataFrame structure."""
        if df.empty:
            results["errors"].append("HDF5 file contains no data")
            return False

        # Check for required columns (same as CSV validation)
        required_columns = ["timestamp", "eeg_fz", "pupil_diameter", "eda"]
        missing_columns = [col for col in required_columns if col not in df.columns]
        if missing_columns:
            results["errors"].append(f"Missing required columns: {missing_columns}")
            return False

        # Validate data types
        for col in required_columns:
            if col in df.columns:
                if col == "timestamp":
                    if not pd.api.types.is_datetime64_any_dtype(df[col]):
                        try:
                            pd.to_datetime(df[col])
                        except (ValueError, TypeError):
                            results["errors"].append(
                                f"Column {col} cannot be converted to datetime"
                            )
                            return False
                else:
                    if not pd.api.types.is_numeric_dtype(df[col]):
                        try:
                            pd.to_numeric(df[col], errors="coerce")
                        except (ValueError, TypeError):
                            results["errors"].append(f"Column {col} cannot be converted to numeric")
                            return False

        # Check for missing values
        missing_counts = df[required_columns].isnull().sum()
        if missing_counts.any():
            results["warnings"].append(
                f"Missing values found: {missing_counts[missing_counts > 0].to_dict()}"
            )

        # Check data ranges
        self._validate_data_ranges(df, results)

        return len(results["errors"]) == 0


class DataPreprocessor:
    """Data preprocessing utilities for APGI framework."""

    def __init__(self):
        self.preprocessing_steps = []
        self.config = ValidationConfig()

    def _read_hdf5_file(self, file_path: Path) -> pd.DataFrame:
        """Read HDF5 file and convert to DataFrame."""
        try:
            with h5py.File(file_path, "r") as f:
                if "data" in f:
                    # Standard format with data group
                    data_dict = {}
                    for key in f["data"].keys():
                        if isinstance(f["data"][key], h5py.Dataset):
                            data_dict[key] = f["data"][key][:]
                    return pd.DataFrame(data_dict)
                else:
                    # Root level datasets
                    data_dict = {}
                    for key in f.keys():
                        if isinstance(f[key], h5py.Dataset):
                            data_dict[key] = f[key][:]
                    return pd.DataFrame(data_dict)
        except (OSError, ValueError, KeyError) as e:
            raise ValueError(f"Error reading HDF5 file: {e}")

    def load_data(self, file_path: Union[str, Path]) -> pd.DataFrame:
        """Load data from various formats."""
        file_path = Path(file_path)

        if file_path.suffix.lower() == ".csv":
            df = pd.read_csv(file_path)
        elif file_path.suffix.lower() == ".json":
            with open(file_path, "r") as f:
                data = json.load(f)
            df = pd.DataFrame(data["data"])
        elif file_path.suffix.lower() in [".h5", ".hdf5"]:
            if not HDF5_AVAILABLE:
                raise ValueError("HDF5 support not available - install h5py")
            df = self._read_hdf5_file(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_path.suffix}")

        # Convert timestamp if present
        if "timestamp" in df.columns:
            df["timestamp"] = pd.to_datetime(df["timestamp"])

        return df

    def clean_missing_data(self, df: pd.DataFrame, strategy: str = "interpolate") -> pd.DataFrame:
        """Clean missing data using various strategies."""
        df_clean = df.copy()
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns

        if strategy == "interpolate":
            for col in numeric_cols:
                df_clean.loc[:, col] = df_clean[col].interpolate(method="linear")
        elif strategy == "forward_fill":
            df_clean[numeric_cols] = df_clean[numeric_cols].ffill()
        elif strategy == "backward_fill":
            df_clean[numeric_cols] = df_clean[numeric_cols].bfill()
        elif strategy == "mean":
            for col in numeric_cols:
                df_clean[col] = df_clean[col].fillna(df_clean[col].mean())
        elif strategy == "median":
            for col in numeric_cols:
                df_clean[col] = df_clean[col].fillna(df_clean[col].median())
        elif strategy == "drop":
            df_clean = df_clean.dropna()

        self.preprocessing_steps.append(f"Missing data cleaned using {strategy} strategy")
        return df_clean  # type: ignore[no-any-return]

    def remove_outliers(
        self, df: pd.DataFrame, method: str = "iqr", threshold: float = 1.5
    ) -> pd.DataFrame:
        """Remove outliers from numeric columns."""
        df_clean = df.copy()
        numeric_cols = df_clean.select_dtypes(include=[np.number]).columns
        outliers_removed = 0

        for col in numeric_cols:
            if method == "iqr":
                Q1 = df_clean[col].quantile(0.25)
                Q3 = df_clean[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR

                outlier_mask = (df_clean[col] < lower_bound) | (df_clean[col] > upper_bound)
                outliers_removed += outlier_mask.sum()
                df_clean = df_clean[~outlier_mask]

            elif method == "zscore":
                col_std = df_clean[col].std()
                if col_std > 0:
                    z_scores = np.abs((df_clean[col] - df_clean[col].mean()) / col_std)
                    outlier_mask = z_scores > threshold
                    outliers_removed += outlier_mask.sum()
                    df_clean = df_clean[~outlier_mask]
                else:
                    # If std is 0, all values are the same, no outliers to remove
                    pass

        self.preprocessing_steps.append(
            f"Removed {outliers_removed} outliers using {method} method"
        )
        return df_clean  # type: ignore[no-any-return]

    def filter_signals(
        self,
        df: pd.DataFrame,
        filter_type: str = "bandpass",
        columns: Optional[List[str]] = None,
        **filter_params,
    ) -> pd.DataFrame:
        """Apply signal filtering to specified columns."""
        from scipy import signal

        df_filtered = df.copy()

        if columns is None:
            columns = [
                col
                for col in df.columns
                if col.startswith("eeg") or col.startswith("pupil") or col == "eda"
            ]

        for col in columns:
            if col in df_filtered.columns:
                data = df_filtered[col].dropna()

                if filter_type == "bandpass":
                    low_freq = filter_params.get("low_freq", self.config.default_low_freq)
                    high_freq = filter_params.get("high_freq", self.config.default_high_freq)
                    fs = filter_params.get("sampling_rate", self.config.default_sampling_rate)

                    nyquist = fs / 2
                    low = low_freq / nyquist
                    high = high_freq / nyquist

                    b, a = signal.butter(4, [low, high], btype="band")
                    filtered_data = signal.filtfilt(b, a, data)

                    df_filtered.loc[data.index, col] = filtered_data

                elif filter_type == "lowpass":
                    cutoff_freq = filter_params.get("cutoff_freq", self.config.default_cutoff_freq)
                    fs = filter_params.get("sampling_rate", self.config.default_sampling_rate)

                    nyquist = fs / 2
                    cutoff = cutoff_freq / nyquist

                    b, a = signal.butter(4, cutoff, btype="low")
                    filtered_data = signal.filtfilt(b, a, data)

                    df_filtered.loc[data.index, col] = filtered_data

        self.preprocessing_steps.append(f"Applied {filter_type} filter to {columns}")
        return df_filtered  # type: ignore[no-any-return]

    def normalize_data(
        self,
        df: pd.DataFrame,
        method: str = "zscore",
        columns: Optional[List[str]] = None,
    ) -> pd.DataFrame:
        """Normalize data using various methods."""
        df_normalized = df.copy()

        if columns is None:
            columns = list(df_normalized.select_dtypes(include=[np.number]).columns)

        for col in columns or []:
            if col in df_normalized.columns:
                data = df_normalized[col]

                if method == "zscore":
                    col_std = data.std()
                    if col_std > 0:
                        df_normalized.loc[:, col] = (data - data.mean()) / col_std
                elif method == "minmax":
                    col_min = data.min()
                    col_max = data.max()
                    if col_max > col_min:
                        df_normalized[col] = (data - col_min) / (col_max - col_min)
                elif method == "robust":
                    median = data.median()
                    mad = np.median(np.abs(data - median))
                    if mad > 0:
                        df_normalized[col] = (data - median) / mad

        self.preprocessing_steps.append(f"Normalized {columns} using {method} method")
        return df_normalized  # type: ignore[no-any-return]

    def resample_data(
        self, df: pd.DataFrame, target_rate: float, time_column: str = "timestamp"
    ) -> pd.DataFrame:
        """Resample data to ``target_rate`` samples per second (Hz)."""
        if time_column not in df.columns:
            raise ValueError(f"Time column '{time_column}' not found")
        if target_rate <= 0:
            raise ValueError("target_rate must be positive")

        indexed = df.assign(**{time_column: pd.to_datetime(df[time_column])})
        bins = indexed.set_index(time_column).resample(pd.Timedelta(seconds=1 / target_rate))

        # Average the numbers; for anything else take the first in the bin, then the last seen
        df_resampled = bins.agg(
            {
                col: "mean" if pd.api.types.is_numeric_dtype(df[col]) else "first"
                for col in df.columns
                if col != time_column
            }
        )
        other = [col for col in df_resampled.columns if not pd.api.types.is_numeric_dtype(df[col])]
        df_resampled[other] = df_resampled[other].ffill()

        self.preprocessing_steps.append(f"Resampled data to {target_rate} Hz")
        return df_resampled.reset_index()  # type: ignore[no-any-return]

    def save_processed_data(
        self,
        df: pd.DataFrame,
        output_path: Union[str, Path],
        format: str = "csv",
        include_metadata: bool = True,
    ):
        """Save processed data with metadata."""
        output_path = Path(output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        if format == "csv":
            df.to_csv(output_path, index=False)
        elif format == "json":
            data_dict = {
                "data": df.to_dict("records"),
                "preprocessing_steps": self.preprocessing_steps,
                "processing_timestamp": datetime.now().isoformat(),
            }

            if include_metadata:
                data_dict["metadata"] = {
                    "shape": df.shape,
                    "columns": list(df.columns),
                    "dtypes": {col: str(dtype) for col, dtype in df.dtypes.items()},
                }

            with open(output_path, "w") as f:
                json.dump(data_dict, f, indent=2, default=str)
        else:
            raise ValueError(f"Unsupported output format: {format}")


def main():
    """Demonstrate data validation and preprocessing."""
    print("APGI Framework - Data Validation & Preprocessing")
    print("=" * 50)

    # Initialize validator
    validator = DataValidator(strict_mode=True)

    # Validate sample data files
    data_dir = Path("data")
    if data_dir.exists():
        csv_files = list(data_dir.glob("*.csv"))

        for csv_file in csv_files[:2]:  # Validate first 2 files
            print(f"Validating: {csv_file.name}")
            report = validator.generate_validation_report(csv_file)

            print(f"  File readable: {report['file_info']['is_readable']}")
            print(f"  Format valid: {report['file_info']['format_valid']}")
            overall_score = report["data_quality"].get("overall_score", "N/A")
            if isinstance(overall_score, (int, float)):
                print(f"  Overall quality: {overall_score:.1f}")
            else:
                print(f"  Overall quality: {overall_score}")

            if report["recommendations"]:
                print("  Recommendations:")
                for rec in report["recommendations"][:3]:
                    print(f"    - {rec}")

    # Demonstrate preprocessing
    print("\nDemonstrating preprocessing pipeline...")

    try:
        preprocessor = DataPreprocessor()

        # Load demo data
        demo_file = data_dir / "demo_demo.csv"
        if demo_file.exists():
            df = preprocessor.load_data(demo_file)
            print(f"  Loaded data: {df.shape}")

            # Clean missing data
            df_clean = preprocessor.clean_missing_data(df, strategy="interpolate")
            print(f"  Cleaned missing data: {df_clean.shape}")

            # Remove outliers
            df_no_outliers = preprocessor.remove_outliers(df_clean, method="iqr")
            print(f"  Removed outliers: {df_no_outliers.shape}")

            # Normalize data
            df_normalized = preprocessor.normalize_data(df_no_outliers, method="zscore")
            print(f"  Normalized data: {df_normalized.shape}")

            # Save processed data
            output_file = data_dir / "demo_demo_processed.json"
            preprocessor.save_processed_data(df_normalized, output_file, format="json")
            print(f"  Saved processed data: {output_file}")

    except (
        FileNotFoundError,
        PermissionError,
        ValueError,
        TypeError,
        pd.errors.EmptyDataError,
        pd.errors.ParserError,
        MemoryError,
    ) as e:
        print(f"  Error in preprocessing: {type(e).__name__}: {e}")

    print("\nData validation and preprocessing utilities ready!")


if __name__ == "__main__":
    main()
