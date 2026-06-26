# AIKosh Phase 1

AIKosh Phase 1 is a working MVP for synthetic tabular data generation.

## Features

- CSV and XLSX upload
- Dataset validation and schema detection
- Sensitive column selection
- CTGAN, TVAE, and Gaussian Copula model options through SDV when installed
- Deterministic fallback synthesizer for local development
- Synthetic and augmented CSV downloads
- Basic quality metrics
- PDF validation report

## Project Structure

```text
aikosh-phase1/
  backend/
    app/
      main.py
      schemas.py
      services/
    requirements.txt
  frontend/
    src/
    package.json
```

## Run Backend

```powershell
cd backend
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
uvicorn app.main:app --reload --port 8000
```

SDV can be slow to install and train. The app works without it by using the built-in fallback synthesizer, but install `sdv` from `requirements.txt` for CTGAN, TVAE, and Gaussian Copula.

## Run Frontend

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

