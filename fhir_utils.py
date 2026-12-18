"""HL7 FHIR R4/R5 resource builders for NAMASTE to ICD-11 dual coding."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from typing import Any, Dict, List

from mapping_core import ICD11_MMS_CS_URL, NAMASTE_CS_URL

try:
    from fhir.resources.coding import Coding
    from fhir.resources.condition import Condition
except ImportError:  # pragma: no cover - fallback when fhir.resources is unavailable
    Coding = None
    Condition = None


def resolve_namaste_code(term_data: Dict[str, Any]) -> str:
    """Return the canonical NAMC code, falling back to NAMC_ID or NAMC_term."""
    for key in ("NAMC_CODE", "NAMC_ID", "NAMC_term"):
        val = str(term_data.get(key, "") or "").strip()
        if val:
            return val
    return "UNKNOWN"


def build_fhir_condition(
    term_data: Dict[str, Any],
    candidate: Dict[str, Any],
    patient_id: str = "ABHA-12345",
) -> Dict[str, Any]:
    """Build a dual-coded FHIR Condition resource linking NAMASTE and ICD-11."""
    namaste_code = resolve_namaste_code(term_data)
    namaste_display = str(term_data.get("NAMC_term", namaste_code))
    icd_code = str(candidate.get("theCode", "N/A") or "N/A")
    icd_title = str(candidate.get("title", "") or "")
    clean_patient = (patient_id or "ABHA-12345").strip()
    if not clean_patient.startswith("Patient/"):
        clean_patient = f"Patient/{clean_patient}"

    if Condition is not None and Coding is not None:
        condition = Condition.construct(
            clinicalStatus={
                "coding": [
                    {
                        "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                        "code": "active",
                    }
                ]
            },
            subject={"reference": clean_patient},
            code={
                "text": namaste_display,
                "coding": [
                    Coding(
                        system=NAMASTE_CS_URL,
                        code=namaste_code,
                        display=namaste_display,
                    ).dict(),
                    Coding(
                        system=ICD11_MMS_CS_URL,
                        code=icd_code,
                        display=icd_title,
                    ).dict(),
                ],
            },
        )
        return json.loads(condition.json())

    return {
        "resourceType": "Condition",
        "clinicalStatus": {
            "coding": [
                {
                    "system": "http://terminology.hl7.org/CodeSystem/condition-clinical",
                    "code": "active",
                }
            ]
        },
        "subject": {"reference": clean_patient},
        "code": {
            "text": namaste_display,
            "coding": [
                {
                    "system": NAMASTE_CS_URL,
                    "code": namaste_code,
                    "display": namaste_display,
                },
                {
                    "system": ICD11_MMS_CS_URL,
                    "code": icd_code,
                    "display": icd_title,
                },
            ],
        },
    }


def build_fhir_concept_map(
    mappings: List[Dict[str, Any]],
    map_id: str = "namaste-to-icd11",
) -> Dict[str, Any]:
    """Build a FHIR ConceptMap resource from a list of {term_data, candidate} items."""
    elements = []
    for item in mappings:
        term_data = item["term_data"]
        cand = item["candidate"]
        score = float(cand.get("match_score", 0) or 0)
        equivalence = "equivalent" if score >= 80 else "relatedto"
        elements.append(
            {
                "code": resolve_namaste_code(term_data),
                "display": str(term_data.get("NAMC_term", "")),
                "target": [
                    {
                        "code": str(cand.get("theCode", "N/A") or "N/A"),
                        "display": str(cand.get("title", "") or ""),
                        "equivalence": equivalence,
                        "comment": f"Fuzzy match score: {score}%",
                    }
                ],
            }
        )

    return {
        "resourceType": "ConceptMap",
        "id": map_id,
        "url": f"http://health.gov.in/fhir/ConceptMap/{map_id}",
        "version": "1.0.0",
        "name": "NAMASTEToICD11ConceptMap",
        "title": "NAMASTE (NAMC) to WHO ICD-11 MMS ConceptMap",
        "status": "draft",
        "date": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sourceUri": NAMASTE_CS_URL,
        "targetUri": ICD11_MMS_CS_URL,
        "group": [
            {
                "source": NAMASTE_CS_URL,
                "target": ICD11_MMS_CS_URL,
                "element": elements,
            }
        ],
    }


def build_fhir_bundle(
    conditions: List[Dict[str, Any]],
    bundle_type: str = "collection",
) -> Dict[str, Any]:
    """Wrap multiple FHIR Condition resources into a FHIR Bundle."""
    return {
        "resourceType": "Bundle",
        "id": str(uuid.uuid4()),
        "type": bundle_type,
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total": len(conditions),
        "entry": [
            {
                "fullUrl": f"urn:uuid:{uuid.uuid4()}",
                "resource": cond,
            }
            for cond in conditions
        ],
    }
