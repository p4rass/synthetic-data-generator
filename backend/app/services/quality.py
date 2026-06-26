from __future__ import annotations

import numpy as np
import pandas as pd

from app.schemas import Metric
from app.services.datasets import detect_type


def quality_metrics(real: pd.DataFrame, synthetic: pd.DataFrame) -> list[Metric]:
    distribution = distribution_similarity(real, synthetic)
    correlation = correlation_similarity(real, synthetic)
    duplicates = duplicate_matches(real, synthetic)
    missing = missing_similarity(real, synthetic)
    privacy = privacy_risk(duplicates, len(synthetic))
    overall = round((distribution + correlation + missing + privacy["score"]) / 4, 1)

    return [
        Metric(label="Distribution Similarity", value=distribution, unit="%", status=status_for_score(distribution)),
        Metric(label="Correlation Similarity", value=correlation, unit="%", status=status_for_score(correlation)),
        Metric(label="Duplicate Records", value=duplicates, status="good" if duplicates == 0 else "warn"),
        Metric(label="Privacy Risk", value=privacy["label"], status=privacy["status"]),
        Metric(label="Missing Value Similarity", value=missing, unit="%", status=status_for_score(missing)),
        Metric(label="Overall Score", value=overall, unit="/100", status=status_for_score(overall)),
    ]


def distribution_similarity(real: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    scores: list[float] = []
    for column in real.columns:
        col_type = detect_type(real[column], column)
        if col_type == "numerical":
            scores.append(numeric_similarity(real[column], synthetic[column]))
        else:
            scores.append(categorical_similarity(real[column], synthetic[column]))
    return round(float(np.mean(scores) if scores else 100.0), 1)


def numeric_similarity(real: pd.Series, synthetic: pd.Series) -> float:
    real_num = pd.to_numeric(real, errors="coerce").dropna()
    synth_num = pd.to_numeric(synthetic, errors="coerce").dropna()
    if real_num.empty or synth_num.empty:
        return 100.0 if real_num.empty and synth_num.empty else 0.0

    real_range = max(float(real_num.max() - real_num.min()), 1e-9)
    mean_penalty = min(abs(float(real_num.mean() - synth_num.mean())) / real_range, 1.0)
    std_penalty = min(abs(float(real_num.std(ddof=0) - synth_num.std(ddof=0))) / real_range, 1.0)

    bins = np.histogram_bin_edges(real_num, bins=min(12, max(3, int(np.sqrt(len(real_num))))))
    real_hist, _ = np.histogram(real_num, bins=bins, density=True)
    synth_hist, _ = np.histogram(synth_num, bins=bins, density=True)
    hist_score = histogram_overlap(real_hist, synth_hist)

    return max(0.0, min(100.0, round((hist_score * 0.6 + (1 - mean_penalty) * 0.25 + (1 - std_penalty) * 0.15) * 100, 1)))


def histogram_overlap(a: np.ndarray, b: np.ndarray) -> float:
    if not np.isfinite(a).all() or not np.isfinite(b).all() or a.sum() == 0 or b.sum() == 0:
        return 0.5
    a_norm = a / a.sum()
    b_norm = b / b.sum()
    return float(np.minimum(a_norm, b_norm).sum())


def categorical_similarity(real: pd.Series, synthetic: pd.Series) -> float:
    real_dist = real.dropna().astype(str).value_counts(normalize=True)
    synth_dist = synthetic.dropna().astype(str).value_counts(normalize=True)
    if real_dist.empty or synth_dist.empty:
        return 100.0 if real_dist.empty and synth_dist.empty else 0.0
    labels = real_dist.index.union(synth_dist.index)
    overlap = sum(min(float(real_dist.get(label, 0)), float(synth_dist.get(label, 0))) for label in labels)
    return round(overlap * 100, 1)


def correlation_similarity(real: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    real_num = real.select_dtypes(include=[np.number])
    synth_num = synthetic[real_num.columns.intersection(synthetic.columns)].select_dtypes(include=[np.number])
    shared = real_num.columns.intersection(synth_num.columns)
    if len(shared) < 2:
        return 100.0

    real_corr = real_num[shared].corr().fillna(0)
    synth_corr = synth_num[shared].corr().fillna(0)
    diff = np.abs(real_corr.to_numpy() - synth_corr.to_numpy())
    upper = diff[np.triu_indices_from(diff, k=1)]
    score = (1 - min(float(np.mean(upper)) / 2, 1)) * 100
    return round(score, 1)


def duplicate_matches(real: pd.DataFrame, synthetic: pd.DataFrame) -> int:
    real_hashes = set(pd.util.hash_pandas_object(real.astype(str), index=False).tolist())
    synth_hashes = pd.util.hash_pandas_object(synthetic[real.columns].astype(str), index=False).tolist()
    return int(sum(item in real_hashes for item in synth_hashes))


def missing_similarity(real: pd.DataFrame, synthetic: pd.DataFrame) -> float:
    real_missing = real.isna().mean()
    synth_missing = synthetic[real.columns].isna().mean()
    diff = np.abs(real_missing - synth_missing).mean()
    return round(max(0, (1 - float(diff)) * 100), 1)


def privacy_risk(duplicates: int, synthetic_rows: int) -> dict[str, object]:
    rate = duplicates / max(synthetic_rows, 1)
    if rate == 0:
        return {"label": "Low", "score": 98.0, "status": "good"}
    if rate < 0.01:
        return {"label": "Moderate", "score": 78.0, "status": "warn"}
    return {"label": "High", "score": 45.0, "status": "bad"}


def status_for_score(score: float) -> str:
    if score >= 85:
        return "good"
    if score >= 65:
        return "warn"
    return "bad"

