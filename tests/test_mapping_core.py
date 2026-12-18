"""Unit tests for mapping_core utilities and ranking."""

from unittest.mock import patch

import mapping_core


def test_sanitize_query_removes_punctuation():
    assert mapping_core.sanitize_query("vAtavyAdhiH: (neurological)!") == "vAtavyAdhiH neurological"
    assert mapping_core.sanitize_query("") == ""


def test_strip_html_tags():
    assert mapping_core.strip_html_tags("<em class='found'>Fever</em> of unknown origin") == "Fever of unknown origin"


def test_compute_match_score_orders_relevant_higher():
    exact = mapping_core.compute_match_score("acute fever", "acute fever")
    partial = mapping_core.compute_match_score("acute fever", "chronic skin rash")
    assert exact > partial
    assert exact == 100.0


def test_rank_icd_candidates_deduplicates_and_sorts():
    fake_results = [
        {"id": "uri-1", "theCode": "MG26", "title": "<b>Fever</b> of unknown origin"},
        {"id": "uri-2", "theCode": "1A00", "title": "Cholera"},
        {"id": "uri-1", "theCode": "MG26", "title": "<b>Fever</b> of unknown origin"},
    ]
    with patch("mapping_core.search_icd11", return_value=fake_results):
        ranked = mapping_core.rank_icd_candidates(
            namc_term="jvara",
            short_def="Fever",
            token="dummy-token",
            top_k=3,
        )
    assert len(ranked) == 2
    assert ranked[0]["theCode"] == "MG26"
    assert ranked[0]["title"] == "Fever of unknown origin"


def test_extract_premapped_candidate():
    cand = mapping_core.extract_premapped_candidate(
        {"cand1_icd_code": "8E49", "cand1_icd_title": "Headache", "cand1_score": 88.5}
    )
    assert cand is not None
    assert cand["theCode"] == "8E49"
    assert cand["match_score"] == 88.5
    assert cand["source"] == "precomputed"

    assert mapping_core.extract_premapped_candidate({}) is None
