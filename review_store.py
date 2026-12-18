"""Persistent human-in-the-loop clinician review and mapping override store."""

from __future__ import annotations

import csv
import os
from datetime import datetime, timezone
from typing import Dict, List, Optional

DEFAULT_REVIEW_FILE = "verified_mappings.csv"

REVIEW_FIELDS = [
    "NAMC_CODE",
    "NAMC_term",
    "icd11_code",
    "icd11_title",
    "status",
    "reviewer",
    "notes",
    "updated_at",
]


def load_verified_mappings(path: str = DEFAULT_REVIEW_FILE) -> List[Dict[str, str]]:
    """Load all clinician-verified or overridden mappings from CSV."""
    if not os.path.exists(path):
        return []
    with open(path, "r", newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        return [dict(row) for row in reader]


def get_verified_mapping(
    namc_term: str, path: str = DEFAULT_REVIEW_FILE
) -> Optional[Dict[str, str]]:
    """Fetch the latest verified mapping for a given NAMC_term, if any."""
    target = (namc_term or "").strip()
    if not target:
        return None
    for row in reversed(load_verified_mappings(path)):
        if row.get("NAMC_term", "").strip() == target:
            return row
    return None


def save_verified_mapping(
    namc_code: str,
    namc_term: str,
    icd11_code: str,
    icd11_title: str,
    status: str = "approved",
    reviewer: str = "",
    notes: str = "",
    path: str = DEFAULT_REVIEW_FILE,
) -> Dict[str, str]:
    """Upsert a clinician-verified or overridden mapping into the CSV store."""
    existing = load_verified_mappings(path)
    entry = {
        "NAMC_CODE": (namc_code or "").strip(),
        "NAMC_term": (namc_term or "").strip(),
        "icd11_code": (icd11_code or "").strip(),
        "icd11_title": (icd11_title or "").strip(),
        "status": (status or "approved").strip(),
        "reviewer": (reviewer or "").strip(),
        "notes": (notes or "").strip(),
        "updated_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
    }

    updated = False
    for idx, row in enumerate(existing):
        if row.get("NAMC_term", "").strip() == entry["NAMC_term"]:
            existing[idx] = entry
            updated = True
            break
    if not updated:
        existing.append(entry)

    with open(path, "w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=REVIEW_FIELDS)
        writer.writeheader()
        writer.writerows(existing)

    return entry
