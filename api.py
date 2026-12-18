"""FastAPI REST service for NAMASTE to WHO ICD-11 mapping and FHIR resource generation."""

from __future__ import annotations

import os
from functools import lru_cache
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field

from fhir_utils import build_fhir_concept_map, build_fhir_condition
from mapping_core import (
    extract_premapped_candidate,
    fetch_icd_access_token,
    filter_namaste_dataframe,
    get_env_bool,
    rank_icd_candidates,
)

load_dotenv()

PROCESSED_FILE_PATH = os.getenv("NAMASTE_PARQUET_PATH", "mapped_namaste_data.parquet")

app = FastAPI(
    title="NAMASTE to ICD-11 Terminology API",
    description="REST API for searching NAMC Ayurvedic terms, mapping to WHO ICD-11, and generating HL7 FHIR resources.",
    version="1.0.0",
)


class MapRequest(BaseModel):
    namc_term: str = Field(..., min_length=1, description="NAMC term or code to map")
    short_definition: str = Field(default="", description="Optional English clinical definition")
    long_definition: str = Field(default="", description="Optional long definition")
    use_live_api: bool = Field(default=False, description="Query live WHO ICD-11 API when true")
    top_k: int = Field(default=3, ge=1, le=10)


class FhirConditionRequest(BaseModel):
    namc_code: str = Field(..., min_length=1)
    namc_term: str = Field(..., min_length=1)
    icd11_code: str = Field(..., min_length=1)
    icd11_title: str = Field(default="")
    patient_id: str = Field(default="ABHA-12345")


class ConceptMapItem(BaseModel):
    namc_code: str
    namc_term: str
    icd11_code: str
    icd11_title: str = ""
    match_score: float = 0.0


class ConceptMapRequest(BaseModel):
    map_id: str = Field(default="namaste-to-icd11")
    items: List[ConceptMapItem] = Field(..., min_length=1)


@lru_cache(maxsize=1)
def load_reference_dataframe() -> Any:
    """Load the pre-mapped Parquet dataset if pandas and the file are available."""
    try:
        import pandas as pd
    except ImportError:
        return None
    if not os.path.exists(PROCESSED_FILE_PATH):
        return None
    return pd.read_parquet(PROCESSED_FILE_PATH)


@app.get("/health")
def health_check() -> Dict[str, Any]:
    """Service health and dataset availability check."""
    df = load_reference_dataframe()
    return {
        "status": "ok",
        "dataset_loaded": df is not None,
        "term_count": int(len(df)) if df is not None else 0,
    }


@app.get("/terms/search")
def search_terms(
    q: str = Query(default="", description="Search query across NAMC term, code, Devanagari, or definition"),
    ontology_branch: str = Query(default="All"),
    min_score: float = Query(default=0.0, ge=0.0, le=100.0),
    limit: int = Query(default=20, ge=1, le=100),
) -> Dict[str, Any]:
    """Search the NAMASTE dataset."""
    df = load_reference_dataframe()
    if df is None:
        raise HTTPException(
            status_code=503,
            detail=f"Dataset '{PROCESSED_FILE_PATH}' is not loaded.",
        )

    filtered = filter_namaste_dataframe(
        df, query=q, ontology_branch=ontology_branch, min_score=min_score
    )
    records = filtered.head(limit).fillna("").to_dict(orient="records")
    return {"count": int(len(filtered)), "results": records}


@app.post("/map")
def map_term(payload: MapRequest) -> Dict[str, Any]:
    """Map a NAMASTE term to ICD-11 candidates using pre-computed data or live WHO API."""
    df = load_reference_dataframe()
    matched_row: Optional[Dict[str, Any]] = None
    if df is not None and not df.empty:
        for col in ("NAMC_CODE", "NAMC_term"):
            if col in df.columns:
                hits = df[
                    df[col].fillna("").astype(str).str.strip().str.lower()
                    == payload.namc_term.strip().lower()
                ]
                if not hits.empty:
                    matched_row = hits.iloc[0].fillna("").to_dict()
                    break

    candidates: List[Dict[str, Any]] = []
    if payload.use_live_api:
        try:
            token = fetch_icd_access_token(verify_ssl=get_env_bool("ICD_SSL_VERIFY", True))
            candidates = rank_icd_candidates(
                namc_term=matched_row.get("NAMC_term", payload.namc_term) if matched_row else payload.namc_term,
                short_def=payload.short_definition or (matched_row.get("Short_definition", "") if matched_row else ""),
                long_def=payload.long_definition or (matched_row.get("Long_definition", "") if matched_row else ""),
                token=token,
                top_k=payload.top_k,
                verify_ssl=get_env_bool("ICD_SSL_VERIFY", True),
            )
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"WHO ICD-11 API error: {exc}") from exc
    elif matched_row is not None:
        premapped = extract_premapped_candidate(matched_row)
        if premapped:
            candidates = [premapped]

    return {
        "query": payload.namc_term,
        "matched_term": matched_row,
        "candidates": candidates,
    }


@app.post("/fhir/condition")
def create_fhir_condition(payload: FhirConditionRequest) -> Dict[str, Any]:
    """Generate a dual-coded HL7 FHIR Condition resource."""
    return build_fhir_condition(
        term_data={"NAMC_CODE": payload.namc_code, "NAMC_term": payload.namc_term},
        candidate={"theCode": payload.icd11_code, "title": payload.icd11_title},
        patient_id=payload.patient_id,
    )


@app.post("/fhir/conceptmap")
def create_fhir_concept_map(payload: ConceptMapRequest) -> Dict[str, Any]:
    """Generate an HL7 FHIR ConceptMap resource."""
    mappings = [
        {
            "term_data": {"NAMC_CODE": item.namc_code, "NAMC_term": item.namc_term},
            "candidate": {
                "theCode": item.icd11_code,
                "title": item.icd11_title,
                "match_score": item.match_score,
            },
        }
        for item in payload.items
    ]
    return build_fhir_concept_map(mappings, map_id=payload.map_id)
