from pydantic import BaseModel, Field


class GenerateRequest(BaseModel):
    dataset_id: str
    model: str = Field(default="gaussian_copula")
    rows: int = Field(default=1000, ge=1, le=250_000)
    random_seed: int | None = Field(default=42)
    preserve_class_balance: bool = True
    preserve_missing_values: bool = True
    sensitive_columns: list[str] = Field(default_factory=list)


class ColumnProfile(BaseModel):
    name: str
    detected_type: str
    missing_count: int
    missing_pct: float
    cardinality: int
    sample_values: list[str]
    pii_hint: bool = False


class DatasetSummary(BaseModel):
    dataset_id: str
    filename: str
    rows: int
    columns: int
    duplicate_rows: int
    duplicate_pct: float
    missing_pct: float
    column_types: dict[str, int]
    profiles: list[ColumnProfile]
    preview: list[dict]


class Metric(BaseModel):
    label: str
    value: float | int | str
    unit: str = ""
    status: str = "good"


class GenerationResponse(BaseModel):
    job_id: str
    dataset_id: str
    requested_model: str
    model_used: str
    sdv_used: bool
    rows_generated: int
    metrics: list[Metric]
    preview: list[dict]
    downloads: dict[str, str]

