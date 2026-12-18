# NAMASTE-TO-ICD-11

SIH project for mapping **NAMASTE / NAMC** (National Ayurveda Morbidity Codes) to **WHO ICD-11 MMS** codes with HL7 FHIR dual-coding support.

## Features
- **Shared Core (`mapping_core.py`)**: Centralized WHO ICD-11 OAuth2 + MMS search, Gemini clinical definition enrichment, fuzzy scoring, multi-field search, and batch mapping.
- **Interactive Streamlit UI (`app.py`)**:
  - **Single Term Mapping**: Search across `NAMC_term`, `NAMC_CODE`, diacritics, Devanagari, and definitions; filter by `Ontology_branches` and confidence score; use pre-mapped Parquet results offline or refresh via the live WHO ICD-11 API.
  - **Clinician Review & Overrides (`review_store.py`)**: Approve candidates or enter manual ICD-11 overrides with clinical notes and export `verified_mappings.csv`.
  - **Batch CSV Mapping**: Upload a CSV of NAMC codes/terms and export mapped CSVs or a FHIR `Bundle`.
  - **Dataset Analytics**: Inspect definition coverage, pre-mapped coverage, score distributions, and ontology branch breakdowns.
- **HL7 FHIR Resources (`fhir_utils.py`)**: Generate dual-coded FHIR `Condition`, `ConceptMap`, and `Bundle` JSON resources.
- **FastAPI Service (`api.py`)**: REST endpoints (`/health`, `/terms/search`, `/map`, `/fhir/condition`, `/fhir/conceptmap`) for EHR and ABHA integration.

## Setup
1. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
2. Configure credentials by copying `.env.example` to `.env`:
   ```bash
   cp .env.example .env
   ```
   Fill in `GEMINI_API_KEY`, `ICD_CLIENT_ID`, and `ICD_CLIENT_SECRET`.

## Running
- **Offline preprocessing pipeline**:
  ```bash
  python preprocess_data.py
  ```
- **Streamlit app**:
  ```bash
  streamlit run app.py
  ```
- **FastAPI REST server**:
  ```bash
  uvicorn api:app --reload --port 8000
  ```
- **Unit tests**:
  ```bash
  pytest
  ```
