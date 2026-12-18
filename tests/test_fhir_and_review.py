"""Unit tests for FHIR resource builders and clinician review store."""

import os
import uuid

from fhir_utils import (
    build_fhir_bundle,
    build_fhir_concept_map,
    build_fhir_condition,
    resolve_namaste_code,
)
from review_store import get_verified_mapping, load_verified_mappings, save_verified_mapping


def test_resolve_namaste_code_prefers_namc_code():
    assert resolve_namaste_code({"NAMC_CODE": "AA", "NAMC_term": "vAtavyAdhiH"}) == "AA"
    assert resolve_namaste_code({"NAMC_ID": "4", "NAMC_term": "vAtavyAdhiH"}) == "4"
    assert resolve_namaste_code({"NAMC_term": "vAtavyAdhiH"}) == "vAtavyAdhiH"


def test_build_fhir_condition_dual_coding():
    cond = build_fhir_condition(
        term_data={"NAMC_CODE": "AA", "NAMC_term": "vAtavyAdhiH"},
        candidate={"theCode": "8A00", "title": "Movement disorders"},
        patient_id="ABHA-999",
    )
    assert cond["resourceType"] == "Condition"
    assert cond["subject"]["reference"] == "Patient/ABHA-999"
    codings = cond["code"]["coding"]
    assert len(codings) == 2
    assert codings[0]["code"] == "AA"
    assert codings[1]["code"] == "8A00"


def test_build_fhir_concept_map_and_bundle():
    cmap = build_fhir_concept_map(
        [
            {
                "term_data": {"NAMC_CODE": "AA", "NAMC_term": "vAtavyAdhiH"},
                "candidate": {"theCode": "8A00", "title": "Movement disorders", "match_score": 85},
            }
        ]
    )
    assert cmap["resourceType"] == "ConceptMap"
    assert cmap["group"][0]["element"][0]["target"][0]["equivalence"] == "equivalent"

    cond = build_fhir_condition(
        {"NAMC_CODE": "AA", "NAMC_term": "vAtavyAdhiH"},
        {"theCode": "8A00", "title": "Movement disorders"},
    )
    bundle = build_fhir_bundle([cond])
    assert bundle["resourceType"] == "Bundle"
    assert bundle["total"] == 1
    assert bundle["entry"][0]["resource"]["resourceType"] == "Condition"


def test_review_store_upsert_and_lookup():
    store_path = f".tmp_reviews_{uuid.uuid4().hex}.csv"
    try:
        save_verified_mapping(
            namc_code="AA",
            namc_term="vAtavyAdhiH",
            icd11_code="8A00",
            icd11_title="Movement disorders",
            status="approved",
            reviewer="Dr. Sharma",
            notes="Initial approval",
            path=store_path,
        )
        save_verified_mapping(
            namc_code="AA",
            namc_term="vAtavyAdhiH",
            icd11_code="8A01",
            icd11_title="Updated disorder",
            status="overridden",
            reviewer="Dr. Sharma",
            notes="Refined code",
            path=store_path,
        )
        rows = load_verified_mappings(store_path)
        assert len(rows) == 1
        latest = get_verified_mapping("vAtavyAdhiH", path=store_path)
        assert latest is not None
        assert latest["icd11_code"] == "8A01"
        assert latest["status"] == "overridden"
    finally:
        if os.path.exists(store_path):
            os.remove(store_path)
