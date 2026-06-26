from __future__ import annotations

import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse

from app.schemas import GenerateRequest, GenerationResponse
from app.services.datasets import JOB_DIR, get_dataset, store_upload
from app.services.quality import quality_metrics
from app.services.reports import write_csv_outputs, write_pdf_report
from app.services.synthesis import generate_synthetic, json_safe_records


app = FastAPI(title="AIKosh Phase 1 API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:5173", "http://127.0.0.1:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

JOBS: dict[str, dict[str, Path | str]] = {}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok"}


@app.post("/api/datasets")
async def upload_dataset(file: UploadFile = File(...)):
    try:
        content = await file.read()
        record = store_upload(file.filename or "dataset.csv", content)
        return record.summary
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Could not process dataset: {exc}") from exc


@app.post("/api/generate", response_model=GenerationResponse)
def generate(request: GenerateRequest) -> GenerationResponse:
    try:
        record = get_dataset(request.dataset_id)
    except KeyError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc

    result = generate_synthetic(
        df=record.dataframe,
        model=request.model,
        rows=request.rows,
        random_seed=request.random_seed,
        preserve_missing_values=request.preserve_missing_values,
        sensitive_columns=request.sensitive_columns,
    )

    metrics = quality_metrics(record.dataframe, result.dataframe)
    job_id = uuid.uuid4().hex
    job_dir = JOB_DIR / job_id
    csv_paths = write_csv_outputs(record.dataframe, result.dataframe, job_dir)
    report_path = write_pdf_report(record.dataframe, result.dataframe, metrics, result.model_used, job_dir)

    JOBS[job_id] = {
        "synthetic": csv_paths["synthetic"],
        "augmented": csv_paths["augmented"],
        "report": report_path,
        "dataset_id": request.dataset_id,
    }

    return GenerationResponse(
        job_id=job_id,
        dataset_id=request.dataset_id,
        requested_model=request.model,
        model_used=result.model_used,
        sdv_used=result.sdv_used,
        rows_generated=len(result.dataframe),
        metrics=metrics,
        preview=json_safe_records(result.dataframe),
        downloads={
            "synthetic": f"/api/jobs/{job_id}/downloads/synthetic",
            "augmented": f"/api/jobs/{job_id}/downloads/augmented",
            "report": f"/api/jobs/{job_id}/downloads/report",
        },
    )


@app.get("/api/jobs/{job_id}/downloads/{kind}")
def download(job_id: str, kind: str):
    if kind not in {"synthetic", "augmented", "report"}:
        raise HTTPException(status_code=404, detail="Unknown download type.")
    job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Job not found.")

    path = job[kind]
    if not isinstance(path, Path) or not path.exists():
        raise HTTPException(status_code=404, detail="File not found.")

    media_type = "application/pdf" if kind == "report" else "text/csv"
    filename = "validation_report.pdf" if kind == "report" else f"{kind}.csv"
    return FileResponse(path, media_type=media_type, filename=filename)

