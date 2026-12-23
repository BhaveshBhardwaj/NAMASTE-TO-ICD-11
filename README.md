# NAMASTE to ICD-11

Finds ICD-11 codes for Ayurvedic diagnoses in India's NAMASTE (NAMC) terminology and produces a
dual-coded FHIR `Condition`. Built for Smart India Hackathon.

> Suggestions are ranked by text similarity, not clinical accuracy. A qualified clinician must
> confirm every mapping before it is used in a health record.

## Features

- Search about 2,900 NAMC terms by transliteration, Devanagari or code.
- Generate a short clinical definition with Gemini when a term has none.
- Rank matches from the WHO ICD-11 API (release 2025-01, MMS).
- Export a provisional FHIR R4 `Condition` holding both codes.

## Setup

```bash
pip install -r requirements.txt
cp .env.example .env      # then add your keys
streamlit run app.py
```

ICD-11 credentials are free from the [WHO ICD API](https://icd.who.int/icdapi).

## Data

| File | Contents |
| --- | --- |
| `NATIONAL AYURVEDA MORBIDITY CODES.csv` | Source terminology |
| `enriched_namc_checkpoint.csv` | AI definitions generated so far |
| `mapped_namaste_data.parquet` | Dataset used by the app |

The committed dataset is partly processed: 81 terms have a precomputed ICD-11 candidate. The app
searches live, so it works for every term. To process the rest:

```bash
python preprocess_data.py --limit 100   # try a small batch
python preprocess_data.py               # everything; safe to interrupt and resume
```

## Development

`icd_mapper.py` holds the logic, `app.py` the interface and `preprocess_data.py` the batch job.
`notebooks/` has the original experiments and is not needed to run the app.

```bash
pip install -r requirements-dev.txt
ruff check . && pytest
```

Tests use fake API responses, so they need no keys.
