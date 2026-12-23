"""Core logic for mapping NAMASTE (NAMC) terms to ICD-11 codes. No UI code lives here."""

import html
import os
import re
import time
from dataclasses import dataclass

import pandas as pd
import requests
from rapidfuzz import fuzz
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential_jitter,
)

ICD_TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
ICD_SEARCH_URL = "https://id.who.int/icd/release/11/2025-01/mms/search"
GEMINI_URL = "https://generativelanguage.googleapis.com/v1beta/models/{model}:generateContent"
DEFAULT_GEMINI_MODEL = "gemini-flash-latest"

NAMASTE_SYSTEM = "http://health.gov.in/fhir/CodeSystem/NAMASTE"
ICD11_SYSTEM = "http://id.who.int/icd/release/11/mms"
SEARCH_COLUMNS = ["NAMC_term", "NAMC_term_diacritical", "NAMC_term_DEVANAGARI", "NAMC_CODE"]
TIMEOUT_SECONDS = 60


class ConfigurationError(RuntimeError):
    """A required credential is missing."""


@dataclass(frozen=True)
class Candidate:
    code: str
    title: str
    uri: str
    score: float


def require_env(name: str) -> str:
    value = os.getenv(name, "").strip()
    if not value:
        raise ConfigurationError(f"{name} is not set. Copy .env.example to .env and fill it in.")
    return value


def _is_transient(error: BaseException) -> bool:
    if isinstance(error, requests.HTTPError):
        return error.response.status_code == 429 or error.response.status_code >= 500
    return isinstance(error, (requests.ConnectionError, requests.Timeout))


with_retry = retry(
    retry=retry_if_exception(_is_transient),
    stop=stop_after_attempt(4),
    wait=wait_exponential_jitter(initial=1, max=30),
    reraise=True,
)


class IcdClient:
    """WHO ICD-11 API client that refreshes its OAuth token before it expires."""

    def __init__(self, client_id: str, client_secret: str, session=None, clock=time.monotonic):
        self._credentials = {"client_id": client_id, "client_secret": client_secret}
        self._session = session or requests.Session()
        self._clock = clock
        self._token = ""
        self._expires_at = 0.0

    @classmethod
    def from_env(cls) -> "IcdClient":
        return cls(require_env("ICD_CLIENT_ID"), require_env("ICD_CLIENT_SECRET"))

    def _access_token(self) -> str:
        if self._clock() >= self._expires_at:
            response = self._session.post(
                ICD_TOKEN_URL,
                data={
                    **self._credentials,
                    "scope": "icdapi_access",
                    "grant_type": "client_credentials",
                },
                timeout=TIMEOUT_SECONDS,
            )
            response.raise_for_status()
            payload = response.json()
            self._token = payload["access_token"]
            self._expires_at = self._clock() + payload.get("expires_in", 3600) - 60
        return self._token

    @with_retry
    def search(self, query: str) -> list[dict]:
        response = self._session.get(
            ICD_SEARCH_URL,
            headers={
                "Authorization": f"Bearer {self._access_token()}",
                "Accept": "application/json",
                "Accept-Language": "en",
                "API-Version": "v2",
            },
            params={"q": query, "useFlexisearch": "true", "flatResults": "true"},
            timeout=TIMEOUT_SECONDS,
        )
        response.raise_for_status()
        return response.json().get("destinationEntities") or []


def clean_title(title: str) -> str:
    """The API wraps matched words in <em> tags."""
    return html.unescape(re.sub(r"<[^>]+>", "", title)).strip()


def find_candidates(
    client, term: str, definition: str = "", long_definition: str = "", limit: int = 3
) -> list[Candidate]:
    """Search ICD-11 by definition, then term, and rank unique results by text similarity."""
    entities: dict[str, dict] = {}
    for text in (definition, term):
        query = " ".join(re.sub(r"[^\w\s]", " ", text or "").split())
        if query:
            for entity in client.search(query):
                if entity.get("id"):
                    entities.setdefault(entity["id"], entity)

    reference = " ".join(part for part in (term, definition, long_definition) if part)
    candidates = []
    for uri, entity in entities.items():
        title = clean_title(entity.get("title", ""))
        score = round(fuzz.token_set_ratio(reference.lower(), title.lower()), 2)
        candidates.append(Candidate(entity.get("theCode") or "", title, uri, score))
    return sorted(candidates, key=lambda candidate: candidate.score, reverse=True)[:limit]


@with_retry
def generate_definition(term: str, long_definition: str = "", session=requests) -> str:
    """Ask Gemini for a short English definition that is suitable as an ICD-11 search query."""
    prompt = (
        f"Ayurvedic medical term: '{term}'. Existing long definition: '{long_definition}'. "
        "Give a very concise clinical English definition suitable for searching ICD-11. "
        "Respond with only the definition."
    )
    response = session.post(
        GEMINI_URL.format(model=os.getenv("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL),
        headers={"x-goog-api-key": require_env("GEMINI_API_KEY")},
        json={"contents": [{"parts": [{"text": prompt}]}]},
        timeout=TIMEOUT_SECONDS,
    )
    response.raise_for_status()
    candidates = response.json().get("candidates") or []
    parts = candidates[0].get("content", {}).get("parts", []) if candidates else []
    definition = " ".join("".join(part.get("text", "") for part in parts).split())
    if not definition:
        raise ValueError(f"Gemini returned no definition for {term!r}")
    return definition


def search_terms(frame: pd.DataFrame, text: str) -> pd.DataFrame:
    """Case-insensitive literal search over transliterated, Devanagari and code columns."""
    text = text.strip()
    if not text:
        return frame.iloc[0:0]
    mask = pd.Series(False, index=frame.index)
    for column in SEARCH_COLUMNS:
        mask |= frame[column].str.contains(text, case=False, na=False, regex=False)
    return frame[mask]


def build_condition(namc_code: str, term: str, candidate: Candidate, patient_id: str) -> dict:
    """Dual-coded FHIR R4 Condition. The mapping is a suggestion, so it stays 'provisional'."""
    terminology = "http://terminology.hl7.org/CodeSystem"
    return {
        "resourceType": "Condition",
        "clinicalStatus": {
            "coding": [{"system": f"{terminology}/condition-clinical", "code": "active"}]
        },
        "verificationStatus": {
            "coding": [{"system": f"{terminology}/condition-ver-status", "code": "provisional"}]
        },
        "code": {
            "coding": [
                {"system": NAMASTE_SYSTEM, "code": namc_code, "display": term},
                {"system": ICD11_SYSTEM, "code": candidate.code, "display": candidate.title},
            ],
            "text": term,
        },
        "subject": {"reference": f"Patient/{patient_id}"},
    }
