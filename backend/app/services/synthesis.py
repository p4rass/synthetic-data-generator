from __future__ import annotations

import math
import uuid
from dataclasses import dataclass

import numpy as np
import pandas as pd

from app.services.datasets import detect_type


MODEL_LABELS = {
    "auto": "Auto",
    "ctgan": "CTGAN",
    "tvae": "TVAE",
    "gaussian_copula": "Gaussian Copula",
}


@dataclass
class SyntheticResult:
    dataframe: pd.DataFrame
    model_used: str
    sdv_used: bool


def generate_synthetic(
    df: pd.DataFrame,
    model: str,
    rows: int,
    random_seed: int | None,
    preserve_missing_values: bool,
    sensitive_columns: list[str],
) -> SyntheticResult:
    selected_model = choose_model(df, model)
    sdv_result = try_generate_with_sdv(df, selected_model, rows, random_seed)
    if sdv_result is not None:
        generated = postprocess_sensitive_columns(sdv_result, sensitive_columns)
        if preserve_missing_values:
            generated = restore_missing_patterns(df, generated, random_seed)
        return SyntheticResult(generated, MODEL_LABELS[selected_model], True)

    generated = fallback_synthesizer(df, rows, random_seed, preserve_missing_values, sensitive_columns)
    return SyntheticResult(generated, f"{MODEL_LABELS[selected_model]} fallback", False)


def choose_model(df: pd.DataFrame, requested: str) -> str:
    if requested in {"ctgan", "tvae", "gaussian_copula"}:
        return requested
    if len(df) < 5_000:
        return "gaussian_copula"
    if len(df) <= 50_000:
        return "ctgan"
    return "tvae"


def try_generate_with_sdv(
    df: pd.DataFrame,
    model: str,
    rows: int,
    random_seed: int | None,
) -> pd.DataFrame | None:
    try:
        from sdv.metadata import SingleTableMetadata
        from sdv.single_table import CTGANSynthesizer, GaussianCopulaSynthesizer, TVAESynthesizer
    except Exception:
        return None

    try:
        if random_seed is not None:
            np.random.seed(random_seed)

        metadata = SingleTableMetadata()
        metadata.detect_from_dataframe(data=df)

        synthesizers = {
            "ctgan": lambda: CTGANSynthesizer(metadata, epochs=60, verbose=False),
            "tvae": lambda: TVAESynthesizer(metadata, epochs=60),
            "gaussian_copula": lambda: GaussianCopulaSynthesizer(metadata),
        }
        synthesizer = synthesizers[model]()
        synthesizer.fit(df)
        return synthesizer.sample(num_rows=rows)
    except Exception:
        return None


def fallback_synthesizer(
    df: pd.DataFrame,
    rows: int,
    random_seed: int | None,
    preserve_missing_values: bool,
    sensitive_columns: list[str],
) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    generated = pd.DataFrame(index=range(rows))
    sensitive = {column.lower() for column in sensitive_columns}

    for column in df.columns:
        col_type = detect_type(df[column], column)
        if column.lower() in sensitive:
            generated[column] = anonymized_values(column, rows, rng)
        elif col_type == "numerical":
            generated[column] = synthesize_numeric(df[column], rows, rng)
        elif col_type == "datetime":
            generated[column] = synthesize_datetime(df[column], rows, rng)
        elif col_type == "boolean":
            generated[column] = synthesize_categorical(df[column].astype("object"), rows, rng)
        elif col_type == "identifier":
            generated[column] = [f"{column[:8].upper()}-{uuid.uuid4().hex[:10]}" for _ in range(rows)]
        else:
            generated[column] = synthesize_categorical(df[column].astype("object"), rows, rng)

    if preserve_missing_values:
        generated = restore_missing_patterns(df, generated, random_seed)
    return generated


def synthesize_numeric(series: pd.Series, rows: int, rng: np.random.Generator) -> pd.Series:
    clean = pd.to_numeric(series, errors="coerce").dropna()
    if clean.empty:
        return pd.Series([np.nan] * rows)

    mean = float(clean.mean())
    std = float(clean.std(ddof=0)) or max(abs(mean) * 0.05, 1.0)
    values = rng.normal(mean, std, rows)
    lower, upper = float(clean.min()), float(clean.max())
    values = np.clip(values, lower, upper)

    if pd.api.types.is_integer_dtype(series):
        return pd.Series(np.rint(values).astype("int64"))
    return pd.Series(np.round(values, 6))


def synthesize_datetime(series: pd.Series, rows: int, rng: np.random.Generator) -> pd.Series:
    parsed = pd.to_datetime(series, errors="coerce").dropna()
    if parsed.empty:
        return pd.Series([pd.NaT] * rows)

    start = parsed.min().value
    end = parsed.max().value
    values = rng.integers(start, max(start + 1, end), rows)
    return pd.Series(pd.to_datetime(values))


def synthesize_categorical(series: pd.Series, rows: int, rng: np.random.Generator) -> pd.Series:
    clean = series.dropna()
    if clean.empty:
        return pd.Series([None] * rows)
    counts = clean.value_counts(normalize=True)
    choices = counts.index.to_numpy(dtype=object)
    probabilities = counts.to_numpy()
    return pd.Series(rng.choice(choices, rows, p=probabilities))


def anonymized_values(column: str, rows: int, rng: np.random.Generator) -> list[str]:
    prefix = "".join(char for char in column.upper() if char.isalnum())[:6] or "PII"
    return [f"{prefix}-{rng.integers(100000, 999999)}" for _ in range(rows)]


def restore_missing_patterns(df: pd.DataFrame, generated: pd.DataFrame, random_seed: int | None) -> pd.DataFrame:
    rng = np.random.default_rng(random_seed)
    output = generated.copy()
    for column in df.columns:
        missing_rate = float(df[column].isna().mean())
        if missing_rate <= 0:
            continue
        mask = rng.random(len(output)) < missing_rate
        output.loc[mask, column] = np.nan
    return output


def postprocess_sensitive_columns(df: pd.DataFrame, sensitive_columns: list[str]) -> pd.DataFrame:
    output = df.copy()
    rng = np.random.default_rng()
    for column in sensitive_columns:
        if column in output.columns:
            output[column] = anonymized_values(column, len(output), rng)
    return output


def json_safe_records(df: pd.DataFrame, limit: int = 12) -> list[dict]:
    preview = df.head(limit).replace({np.nan: None})
    records = preview.to_dict(orient="records")
    return [{key: json_safe(value) for key, value in row.items()} for row in records]


def json_safe(value: object) -> object:
    if isinstance(value, (pd.Timestamp, np.datetime64)):
        return pd.Timestamp(value).isoformat()
    if isinstance(value, float) and (math.isnan(value) or math.isinf(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value

