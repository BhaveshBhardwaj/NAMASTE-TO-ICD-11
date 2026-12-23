"""Build mapped_namaste_data.parquet: add AI definitions, then the best ICD-11 candidate.

Definitions are checkpointed after every term, so an interrupted run can be resumed.
"""

import argparse
import csv
import logging
from pathlib import Path

import pandas as pd
import requests
from dotenv import load_dotenv
from tqdm import tqdm

from icd_mapper import IcdClient, find_candidates, generate_definition

RAW_PATH = Path("NATIONAL AYURVEDA MORBIDITY CODES.csv")
CHECKPOINT_PATH = Path("enriched_namc_checkpoint.csv")
OUTPUT_PATH = Path("mapped_namaste_data.parquet")
FAILED_MARKER = "AI enrichment failed"

log = logging.getLogger(__name__)


def load_raw(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path, dtype=str).fillna("")
    return frame[frame["NAMC_term"].str.strip() != ""].reset_index(drop=True)


def load_checkpoint(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    saved = pd.read_csv(path, dtype=str).fillna("")
    saved = saved[(saved["Short_definition"] != "")]
    saved = saved[~saved["Short_definition"].str.contains(FAILED_MARKER)]
    return dict(zip(saved["NAMC_term"], saved["Short_definition"]))


def apply_definitions(frame: pd.DataFrame, definitions: dict[str, str]) -> pd.DataFrame:
    """Fill empty short definitions only; published ones are never overwritten."""
    filled = frame["NAMC_term"].map(definitions).fillna("")
    return frame.assign(
        Short_definition=frame["Short_definition"].where(frame["Short_definition"] != "", filled)
    )


def enrich(frame: pd.DataFrame, checkpoint: Path, generate=generate_definition) -> pd.DataFrame:
    definitions = load_checkpoint(checkpoint)
    frame = apply_definitions(frame, definitions)
    pending = frame[frame["Short_definition"] == ""].drop_duplicates("NAMC_term")

    is_new = not checkpoint.exists()
    with checkpoint.open("a", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle, lineterminator="\n")
        if is_new:
            writer.writerow(["NAMC_term", "Short_definition"])
        for row in tqdm(pending.itertuples(), total=len(pending), desc="Definitions"):
            try:
                definition = generate(row.NAMC_term, row.Long_definition)
            except (requests.RequestException, ValueError) as error:
                log.warning("No definition for %s: %s", row.NAMC_term, type(error).__name__)
                continue
            definitions[row.NAMC_term] = definition
            writer.writerow([row.NAMC_term, definition])
            handle.flush()
    return apply_definitions(frame, definitions)


def map_to_icd(frame: pd.DataFrame, client) -> pd.DataFrame:
    best = []
    for row in tqdm(frame.itertuples(), total=len(frame), desc="ICD-11"):
        try:
            candidates = find_candidates(
                client, row.NAMC_term, row.Short_definition, row.Long_definition, limit=1
            )
        except requests.RequestException as error:
            log.warning("ICD-11 search failed for %s: %s", row.NAMC_term, type(error).__name__)
            candidates = []
        best.append(candidates[0] if candidates else None)
    return frame.assign(
        cand1_score=[candidate.score if candidate else None for candidate in best],
        cand1_icd_code=[candidate.code if candidate else None for candidate in best],
        cand1_icd_title=[candidate.title if candidate else None for candidate in best],
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skip-ai", action="store_true", help="only use saved definitions")
    parser.add_argument("--limit", type=int, help="process only the first N terms")
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    load_dotenv()

    client = IcdClient.from_env()
    frame = load_raw(RAW_PATH)
    if args.limit:
        frame = frame.head(args.limit)
    if args.skip_ai:
        frame = apply_definitions(frame, load_checkpoint(CHECKPOINT_PATH))
    else:
        frame = enrich(frame, CHECKPOINT_PATH)
    result = map_to_icd(frame, client)
    result.to_parquet(args.output, index=False)
    log.info("Saved %d terms, %d mapped", len(result), result["cand1_icd_code"].notna().sum())


if __name__ == "__main__":
    main()
