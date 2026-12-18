"""Shared WHO ICD-11, Gemini definition enrichment, and fuzzy scoring helpers."""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Callable, Dict, List, Optional

from dotenv import load_dotenv

try:
    import requests
except ImportError:  # pragma: no cover
    requests = None

try:
    from tenacity import (
        retry,
        retry_if_exception_type,
        stop_after_attempt,
        wait_exponential_jitter,
    )
except ImportError:  # pragma: no cover
    def retry(*args, **kwargs):
        return lambda fn: fn

    def retry_if_exception_type(*args, **kwargs):
        return None

    def stop_after_attempt(*args, **kwargs):
        return None

    def wait_exponential_jitter(*args, **kwargs):
        return None

try:
    from rapidfuzz import fuzz
except ImportError:  # pragma: no cover - fallback for minimal test environments
    fuzz = None

try:
    import google.generativeai as genai
    from google.api_core import exceptions as google_exceptions
except ImportError:  # pragma: no cover
    genai = None
    google_exceptions = None

load_dotenv()

ICD_TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
ICD_SEARCH_URL = "https://id.who.int/icd/release/11/2025-01/mms/search"
NAMASTE_CS_URL = "http://health.gov.in/fhir/CodeSystem/NAMASTE"
ICD11_MMS_CS_URL = "http://id.who.int/icd/release/11/mms"
DEFAULT_GEMINI_MODEL = "gemini-1.5-flash-latest"


def get_env_bool(key: str, default: bool = True) -> bool:
    """Parse a boolean environment variable."""
    raw = os.getenv(key)
    if raw is None:
        return default
    return raw.strip().lower() in ("1", "true", "yes", "on")


def sanitize_query(text: str) -> str:
    """Remove punctuation/special characters so WHO ICD-11 search accepts the query."""
    if not text:
        return ""
    return re.sub(r"[^\w\s]", "", text).strip()


def strip_html_tags(text: str) -> str:
    """Strip HTML highlight tags returned in WHO ICD-11 titles."""
    if not text:
        return ""
    return re.sub(r"<[^<]+?>", "", text).strip()


def compute_match_score(source_text: str, target_text: str) -> float:
    """Compute a 0-100 token-set similarity score between two clinical strings."""
    if not source_text or not target_text:
        return 0.0
    if fuzz is not None:
        return round(float(fuzz.token_set_ratio(source_text, target_text)), 2)
    src_tokens = set(re.findall(r"\w+", source_text.lower()))
    tgt_tokens = set(re.findall(r"\w+", target_text.lower()))
    if not src_tokens or not tgt_tokens:
        return 0.0
    overlap = len(src_tokens & tgt_tokens)
    union = len(src_tokens | tgt_tokens)
    return round(100.0 * overlap / union, 2)


def build_definition_prompt(namc_term: str, long_def: str = "") -> str:
    """Build a standardized Gemini prompt for generating a concise clinical definition."""
    return (
        "Analyze the following Ayurvedic medical term and its existing long definition. "
        f"Term: '{namc_term}'. "
        f"Existing Long Definition: '{long_def}'. "
        "Based on this, provide a very concise, clinical English definition suitable for "
        "searching in a medical database like ICD-11. "
        "Respond with only the concise definition."
    )


def generate_definition(
    namc_term: str,
    long_def: str = "",
    api_key: Optional[str] = None,
    model_name: str = DEFAULT_GEMINI_MODEL,
) -> str:
    """Generate a concise clinical English definition for an Ayurvedic term using Gemini."""
    if genai is None:
        raise RuntimeError("google-generativeai package is not installed.")
    resolved_key = api_key or os.getenv("GEMINI_API_KEY", "")
    if not resolved_key:
        raise RuntimeError("GEMINI_API_KEY is not configured.")

    genai.configure(api_key=resolved_key)
    model = genai.GenerativeModel(model_name)
    prompt = build_definition_prompt(namc_term, long_def)

    retry_types = (Exception,)
    if google_exceptions is not None:
        retry_types = (
            google_exceptions.ResourceExhausted,
            google_exceptions.ServiceUnavailable,
            google_exceptions.InternalServerError,
        )

    @retry(
        wait=wait_exponential_jitter(initial=5, max=60),
        stop=stop_after_attempt(5),
        retry=retry_if_exception_type(retry_types),
        before_sleep=lambda rs: logging.info(
            "Gemini rate limit/server error. Retrying in %.2fs...", rs.next_action.sleep
        ),
    )
    def _call() -> str:
        response = model.generate_content(prompt)
        return response.text.strip().replace("\n", " ").replace('"', "'")

    return _call()


@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=5))
def fetch_icd_access_token(
    client_id: Optional[str] = None,
    client_secret: Optional[str] = None,
    session: Optional[requests.Session] = None,
    verify_ssl: Optional[bool] = None,
    timeout: int = 60,
) -> str:
    """Acquire an OAuth2 bearer token from the WHO ICD-11 token endpoint."""
    cid = client_id or os.getenv("ICD_CLIENT_ID", "")
    csec = client_secret or os.getenv("ICD_CLIENT_SECRET", "")
    if not cid or not csec:
        raise RuntimeError("ICD_CLIENT_ID and ICD_CLIENT_SECRET must be configured.")
    ssl_verify = get_env_bool("ICD_SSL_VERIFY", True) if verify_ssl is None else verify_ssl

    data = {
        "client_id": cid,
        "client_secret": csec,
        "scope": "icdapi_access",
        "grant_type": "client_credentials",
    }
    requester = session or requests
    resp = requester.post(ICD_TOKEN_URL, data=data, verify=ssl_verify, timeout=timeout)
    resp.raise_for_status()
    return resp.json()["access_token"]


@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=5))
def search_icd11(
    query: str,
    token: str,
    session: Optional[requests.Session] = None,
    verify_ssl: Optional[bool] = None,
    timeout: int = 60,
) -> List[Dict[str, Any]]:
    """Query the WHO ICD-11 MMS search endpoint and return destinationEntities."""
    ssl_verify = get_env_bool("ICD_SSL_VERIFY", True) if verify_ssl is None else verify_ssl
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/json",
        "Accept-Language": "en",
        "API-Version": "v2",
    }
    params = {"q": query, "useFlexisearch": "true", "flatResults": "true"}
    requester = session or requests
    resp = requester.get(
        ICD_SEARCH_URL, headers=headers, params=params, verify=ssl_verify, timeout=timeout
    )
    resp.raise_for_status()
    return resp.json().get("destinationEntities", [])


def rank_icd_candidates(
    namc_term: str,
    short_def: str = "",
    long_def: str = "",
    token: str = "",
    top_k: int = 3,
    session: Optional[requests.Session] = None,
    verify_ssl: Optional[bool] = None,
    on_query_error: Optional[Callable[[str, Exception], None]] = None,
) -> List[Dict[str, Any]]:
    """Search WHO ICD-11 for a NAMASTE term and rank deduplicated candidates by fuzzy score."""
    if not token:
        return []

    search_queries = [q for q in (short_def, namc_term) if q and q.strip()]
    agg_candidates: List[Dict[str, Any]] = []
    seen_uris = set()

    for q in search_queries:
        q_sanitized = sanitize_query(q)
        if not q_sanitized:
            continue
        try:
            results = search_icd11(
                q_sanitized, token, session=session, verify_ssl=verify_ssl
            )
            for item in results:
                uri = item.get("id")
                if uri and uri not in seen_uris:
                    agg_candidates.append(dict(item))
                    seen_uris.add(uri)
        except Exception as exc:
            if on_query_error is not None:
                on_query_error(q_sanitized, exc)
            else:
                logging.warning("ICD-11 query '%s' failed: %s", q_sanitized, exc)

    search_text = f"{namc_term} {short_def} {long_def}".strip()
    for cand in agg_candidates:
        cleaned_title = strip_html_tags(cand.get("title", ""))
        cand["title"] = cleaned_title
        cand["match_score"] = compute_match_score(search_text, cleaned_title)

    ranked = sorted(
        agg_candidates, key=lambda x: x.get("match_score", 0.0), reverse=True
    )
    return ranked[:top_k]


SEARCHABLE_COLUMNS = (
    "NAMC_term",
    "NAMC_CODE",
    "NAMC_term_diacritical",
    "NAMC_term_DEVANAGARI",
    "Short_definition",
)


def filter_namaste_dataframe(
    df: Any,
    query: str = "",
    ontology_branch: str = "All",
    min_score: float = 0.0,
) -> Any:
    """Filter a NAMASTE DataFrame by multi-field query, ontology branch, and score."""
    filtered = df
    if ontology_branch and ontology_branch != "All" and "Ontology_branches" in filtered.columns:
        filtered = filtered[
            filtered["Ontology_branches"].fillna("").astype(str) == ontology_branch
        ]

    if min_score > 0 and "cand1_score" in filtered.columns:
        scores = filtered["cand1_score"].fillna(0).astype(float)
        filtered = filtered[scores >= float(min_score)]

    q = (query or "").strip()
    if q:
        mask = None
        for col in SEARCHABLE_COLUMNS:
            if col in filtered.columns:
                col_mask = filtered[col].fillna("").astype(str).str.contains(
                    q, case=False, na=False, regex=False
                )
                mask = col_mask if mask is None else (mask | col_mask)
        if mask is not None:
            filtered = filtered[mask]

    return filtered


def extract_premapped_candidate(term_data: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Return the pre-computed ICD-11 candidate from Parquet row data if present."""
    code = term_data.get("cand1_icd_code")
    title = term_data.get("cand1_icd_title")
    score = term_data.get("cand1_score")
    if not code and not title:
        return None
    try:
        numeric_score = round(float(score), 2) if score is not None and score == score else 0.0
    except (TypeError, ValueError):
        numeric_score = 0.0
    return {
        "theCode": str(code) if code else "N/A",
        "title": str(title) if title else "Pre-mapped ICD-11 Term",
        "match_score": numeric_score,
        "source": "precomputed",
    }


def batch_map_queries(
    queries: List[str],
    reference_df: Any,
    token: str = "",
    use_live_fallback: bool = False,
    verify_ssl: Optional[bool] = None,
) -> List[Dict[str, Any]]:
    """Map a list of NAMC codes or terms against reference_df with optional live ICD-11 fallback."""
    results: List[Dict[str, Any]] = []
    for raw_q in queries:
        q = str(raw_q or "").strip()
        if not q:
            continue

        matched_row = None
        if reference_df is not None and not reference_df.empty:
            for col in ("NAMC_CODE", "NAMC_term", "NAMC_term_diacritical"):
                if col in reference_df.columns:
                    hits = reference_df[
                        reference_df[col].fillna("").astype(str).str.strip().str.lower()
                        == q.lower()
                    ]
                    if not hits.empty:
                        matched_row = hits.iloc[0].to_dict()
                        break

        if matched_row is not None:
            cand = extract_premapped_candidate(matched_row)
            if cand is None and use_live_fallback and token:
                live = rank_icd_candidates(
                    namc_term=matched_row.get("NAMC_term", q),
                    short_def=matched_row.get("Short_definition", ""),
                    long_def=matched_row.get("Long_definition", ""),
                    token=token,
                    top_k=1,
                    verify_ssl=verify_ssl,
                )
                cand = live[0] if live else None
            results.append(
                {
                    "input_query": q,
                    "NAMC_CODE": matched_row.get("NAMC_CODE", ""),
                    "NAMC_term": matched_row.get("NAMC_term", q),
                    "Short_definition": matched_row.get("Short_definition", ""),
                    "icd11_code": cand.get("theCode", "") if cand else "",
                    "icd11_title": cand.get("title", "") if cand else "",
                    "match_score": cand.get("match_score", 0.0) if cand else 0.0,
                    "source": cand.get("source", "live") if cand else "unmapped",
                }
            )
        else:
            cand = None
            if use_live_fallback and token:
                live = rank_icd_candidates(
                    namc_term=q, token=token, top_k=1, verify_ssl=verify_ssl
                )
                cand = live[0] if live else None
            results.append(
                {
                    "input_query": q,
                    "NAMC_CODE": "",
                    "NAMC_term": q,
                    "Short_definition": "",
                    "icd11_code": cand.get("theCode", "") if cand else "",
                    "icd11_title": cand.get("title", "") if cand else "",
                    "match_score": cand.get("match_score", 0.0) if cand else 0.0,
                    "source": "live" if cand else "not_found",
                }
            )

    return results
