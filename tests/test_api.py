"""Unit tests for the FastAPI REST service."""

from unittest.mock import patch

from fastapi.testclient import TestClient

import api


client = TestClient(api.app)


def test_health_endpoint():
    with patch("api.load_reference_dataframe", return_value=None):
        resp = client.get("/health")
    assert resp.status_code == 200
    body = resp.json()
    assert body["status"] == "ok"
    assert body["dataset_loaded"] is False


def test_fhir_condition_endpoint():
    resp = client.post(
        "/fhir/condition",
        json={
            "namc_code": "AA",
            "namc_term": "vAtavyAdhiH",
            "icd11_code": "8A00",
            "icd11_title": "Movement disorders",
            "patient_id": "ABHA-42",
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["resourceType"] == "Condition"
    assert data["subject"]["reference"] == "Patient/ABHA-42"


def test_fhir_conceptmap_endpoint():
    resp = client.post(
        "/fhir/conceptmap",
        json={
            "map_id": "test-map",
            "items": [
                {
                    "namc_code": "AA",
                    "namc_term": "vAtavyAdhiH",
                    "icd11_code": "8A00",
                    "icd11_title": "Movement disorders",
                    "match_score": 90.0,
                }
            ],
        },
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["resourceType"] == "ConceptMap"
    assert data["id"] == "test-map"


def test_map_endpoint_with_mocked_live_api():
    with patch("api.load_reference_dataframe", return_value=None), patch(
        "api.fetch_icd_access_token", return_value="mock-token"
    ), patch(
        "api.rank_icd_candidates",
        return_value=[{"theCode": "MG26", "title": "Fever", "match_score": 92.0}],
    ):
        resp = client.post(
            "/map",
            json={"namc_term": "jvara", "short_definition": "Fever", "use_live_api": True},
        )
    assert resp.status_code == 200
    data = resp.json()
    assert data["candidates"][0]["theCode"] == "MG26"
