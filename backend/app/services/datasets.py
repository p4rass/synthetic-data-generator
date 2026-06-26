from __future__ import annotations

import re
import uuid
from dataclasses import dataclass
from pathlib import Path

import pandas as pd

from app.schemas import ColumnProfile, DatasetSummary


DATA_DIR = Path(__file__).resolve().parents[2] / "data"
UPLOAD_DIR = DATA_DIR / "uploads"
JOB_DIR = DATA_DIR / "jobs"

for directory in (UPLOAD_DIR, JOB_DIR):
    directory.mkdir(parents=True, exist_ok=True)


PII_PATTERNS = {
    "name": re.compile(r"name|fullname|first_name|last_name", re.I),
    "email": re.compile(r"e-?mail", re.I),
    "phone": re.compile(r"phone|mobile|contact", re.I),
    "aadhaar": re.compile(r"aadhaar|aadhar|uidai", re.I),
    "pan": re.compile(r"\bpan\b|tax", re.I),
    "address": re.compile(r"address|street|city|state|pincode|zip", re.I),
}


@dataclass
class DatasetRecord:
    dataset_id: str
    filename: str
    path: Path
    dataframe: pd.DataFrame
    summary: DatasetSummary


DATASETS: dict[str, DatasetRecord] = {}


def read_table(file_path: Path) -> pd.DataFrame:
    suffix = file_path.suffix.lower()
    if suffix == ".csv":
        return pd.read_csv(file_path)
    if suffix in {".xlsx", ".xls"}:
        return pd.read_excel(file_path)
    raise ValueError("Unsupported file type. Upload a CSV or Excel file.")


def store_upload(filename: str, content: bytes) -> DatasetRecord:
    suffix = Path(filename).suffix.lower()
    if suffix not in {".csv", ".xlsx", ".xls"}:
        raise ValueError("Unsupported file type. Upload a CSV or Excel file.")

    dataset_id = uuid.uuid4().hex
    upload_path = UPLOAD_DIR / f"{dataset_id}{suffix}"
    upload_path.write_bytes(content)
    df = read_table(upload_path)

    if df.empty:
        raise ValueError("The uploaded dataset is empty.")

    df = clean_dataframe(df)
    summary = summarize_dataframe(dataset_id, filename, df)
    record = DatasetRecord(dataset_id, filename, upload_path, df, summary)
    DATASETS[dataset_id] = record
    return record


def clean_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    cleaned = df.copy()
    cleaned.columns = [str(column).strip() or f"column_{index + 1}" for index, column in enumerate(cleaned.columns)]
    return cleaned


def get_dataset(dataset_id: str) -> DatasetRecord:
    try:
        return DATASETS[dataset_id]
    except KeyError as exc:
        raise KeyError("Dataset not found. Upload the dataset again.") from exc


def summarize_dataframe(dataset_id: str, filename: str, df: pd.DataFrame) -> DatasetSummary:
    profiles = [profile_column(df[column], column) for column in df.columns]
    type_counts: dict[str, int] = {}
    for profile in profiles:
        type_counts[profile.detected_type] = type_counts.get(profile.detected_type, 0) + 1

    missing_cells = int(df.isna().sum().sum())
    total_cells = max(int(df.shape[0] * df.shape[1]), 1)
    duplicates = int(df.duplicated().sum())

    return DatasetSummary(
        dataset_id=dataset_id,
        filename=filename,
        rows=int(df.shape[0]),
        columns=int(df.shape[1]),
        duplicate_rows=duplicates,
        duplicate_pct=round(duplicates / max(len(df), 1) * 100, 2),
        missing_pct=round(missing_cells / total_cells * 100, 2),
        column_types=type_counts,
        profiles=profiles,
        preview=preview_records(df),
    )


def profile_column(series: pd.Series, name: str) -> ColumnProfile:
    detected_type = detect_type(series, name)
    missing_count = int(series.isna().sum())
    non_null = series.dropna()
    samples = [str(value) for value in non_null.head(4).tolist()]

    return ColumnProfile(
        name=name,
        detected_type=detected_type,
        missing_count=missing_count,
        missing_pct=round(missing_count / max(len(series), 1) * 100, 2),
        cardinality=int(non_null.nunique(dropna=True)),
        sample_values=samples,
        pii_hint=looks_sensitive(name),
    )


def detect_type(series: pd.Series, name: str) -> str:
    non_null = series.dropna()
    lowered_name = name.lower()

    if pd.api.types.is_bool_dtype(series):
        return "boolean"
    if pd.api.types.is_datetime64_any_dtype(series):
        return "datetime"
    if pd.api.types.is_numeric_dtype(series):
        return "identifier" if looks_identifier(series, name) else "numerical"

    if len(non_null) > 0:
        as_text = non_null.astype(str).str.strip()
        if lowered_name.endswith("_at") or "date" in lowered_name or "time" in lowered_name:
            parsed = pd.to_datetime(as_text, errors="coerce")
            if parsed.notna().mean() >= 0.75:
                return "datetime"
        if as_text.str.lower().isin({"true", "false", "yes", "no", "0", "1"}).mean() >= 0.9:
            return "boolean"
        numeric_like = pd.to_numeric(as_text, errors="coerce").notna().mean()
        if numeric_like >= 0.9:
            return "identifier" if looks_identifier(series, name) else "numerical"
        if looks_identifier(series, name):
            return "identifier"
        if looks_sensitive(name) and as_text.nunique() / max(len(as_text), 1) > 0.6:
            return "text"
        if non_null.nunique() <= max(20, len(series) * 0.05):
            return "categorical"
        if as_text.str.len().median() > 40:
            return "text"

    return "categorical"


def looks_identifier(series: pd.Series, name: str) -> bool:
    lowered = name.lower()
    if looks_sensitive(name) or "date" in lowered or "time" in lowered:
        return False
    if lowered == "id" or lowered.endswith("_id") or lowered.endswith(" id"):
        return True
    non_null = series.dropna()
    if len(non_null) < 3:
        return False
    unique_ratio = non_null.nunique() / len(non_null)
    identifier_name = any(token in lowered for token in ("id", "code", "key", "number", "no"))
    return unique_ratio > 0.98 and identifier_name and not pd.api.types.is_float_dtype(series)


def looks_sensitive(name: str) -> bool:
    return any(pattern.search(name) for pattern in PII_PATTERNS.values())


def preview_records(df: pd.DataFrame, limit: int = 8) -> list[dict]:
    records = df.head(limit).where(pd.notna(df.head(limit)), None).to_dict(orient="records")
    return [{str(key): stringify_preview_value(value) for key, value in row.items()} for row in records]


def stringify_preview_value(value: object) -> object:
    if isinstance(value, pd.Timestamp):
        return value.isoformat()
    return value
