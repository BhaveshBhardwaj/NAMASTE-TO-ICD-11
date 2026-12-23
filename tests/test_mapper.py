import pandas as pd
import pytest
import requests

import icd_mapper
from icd_mapper import Candidate, ConfigurationError, IcdClient, build_condition, find_candidates
from preprocess_data import RAW_PATH, enrich, load_raw, map_to_icd


class FakeResponse:
    def __init__(self, payload, status=200):
        self.payload, self.status_code = payload, status

    def raise_for_status(self):
        if self.status_code >= 400:
            raise requests.HTTPError(response=self)

    def json(self):
        return self.payload


class FakeSession:
    """Stands in for the WHO API; fails the first `failures` searches with HTTP 503."""

    def __init__(self, failures=0):
        self.failures, self.tokens, self.searches = failures, 0, 0

    def post(self, url, **kwargs):
        assert kwargs.get("verify", True) is True
        self.tokens += 1
        return FakeResponse({"access_token": "t", "expires_in": 3600})

    def get(self, url, **kwargs):
        assert kwargs.get("verify", True) is True
        self.searches += 1
        if self.searches <= self.failures:
            return FakeResponse({}, 503)
        entities = [
            {"id": "u1", "title": "Cholera", "theCode": "1A00"},
            {"id": "u2", "title": "<em class='found'>Fever</em>, unspecified", "theCode": "MG26"},
        ]
        return FakeResponse({"destinationEntities": entities})


@pytest.fixture(autouse=True)
def no_retry_delay(monkeypatch):
    for function in (IcdClient.search, icd_mapper.generate_definition):
        monkeypatch.setattr(function.retry, "sleep", lambda seconds: None)


def test_candidates_are_deduplicated_cleaned_and_ranked():
    found = find_candidates(IcdClient("id", "secret", FakeSession()), "jvara", "fever")
    assert [candidate.code for candidate in found] == ["MG26", "1A00"]
    assert found[0].title == "Fever, unspecified"


def test_token_is_reused_until_it_expires():
    now = [100.0]
    session = FakeSession()
    client = IcdClient("id", "secret", session, clock=lambda: now[0])
    client.search("a")
    client.search("b")
    assert session.tokens == 1
    now[0] += 3600
    client.search("c")
    assert session.tokens == 2


def test_transient_errors_are_retried_but_bad_credentials_are_not():
    assert IcdClient("id", "secret", FakeSession(failures=2)).search("fever")

    class Unauthorised(FakeSession):
        def post(self, url, **kwargs):
            self.tokens += 1
            return FakeResponse({}, 401)

    session = Unauthorised()
    with pytest.raises(requests.HTTPError):
        IcdClient("id", "secret", session).search("fever")
    assert session.tokens == 1


def test_missing_credentials_are_named(monkeypatch):
    monkeypatch.delenv("ICD_CLIENT_ID", raising=False)
    with pytest.raises(ConfigurationError, match="ICD_CLIENT_ID"):
        IcdClient.from_env()


def test_search_treats_input_literally():
    frame = pd.read_parquet("mapped_namaste_data.parquet")
    assert len(icd_mapper.search_terms(frame, "(vAta)")) >= 1
    assert len(icd_mapper.search_terms(frame, "वातव्याधिः")) >= 1
    assert icd_mapper.search_terms(frame, "  ").empty


def test_condition_uses_the_namaste_code():
    condition = build_condition("AAA", "jvara", Candidate("MG26", "Fever", "u", 90), "p1")
    assert [coding["code"] for coding in condition["code"]["coding"]] == ["AAA", "MG26"]
    assert condition["verificationStatus"]["coding"][0]["code"] == "provisional"


def test_pipeline_resumes_and_retries_failed_terms(tmp_path):
    raw = pd.DataFrame(
        {
            "NAMC_term": ["a", "b", "b", "c"],
            "Short_definition": ["published", "", "", ""],
            "Long_definition": [""] * 4,
        }
    )
    checkpoint = tmp_path / "checkpoint.csv"
    calls = []

    def generate(term, _):
        calls.append(term)
        if term == "c" and calls.count("c") == 1:
            raise ValueError("no answer")
        return f"{term}, defined"

    first = enrich(raw, checkpoint, generate)
    assert list(first["Short_definition"]) == ["published", "b, defined", "b, defined", ""]
    second = enrich(raw, checkpoint, generate)
    assert calls == ["b", "c", "c"]
    assert second["Short_definition"].iloc[3] == "c, defined"

    mapped = map_to_icd(second, IcdClient("id", "secret", FakeSession()))
    assert mapped["cand1_icd_code"].notna().all()


def test_raw_dataset_loads():
    assert len(load_raw(RAW_PATH)) > 2800
