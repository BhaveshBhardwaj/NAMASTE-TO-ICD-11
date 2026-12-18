# preprocess_data.py

import os
import re
import pandas as pd
import requests
import time
import logging
import warnings
from typing import List, Dict, Any
from dotenv import load_dotenv
load_dotenv()
from tqdm import tqdm
from urllib3.exceptions import InsecureRequestWarning

from mapping_core import (
    fetch_icd_access_token,
    generate_definition,
    rank_icd_candidates,
)

# --- Suppress Warnings & Configure Logging ---
warnings.filterwarnings('ignore', category=InsecureRequestWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# --- Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
ICD_CLIENT_ID = os.getenv("ICD_CLIENT_ID", "")
ICD_CLIENT_SECRET = os.getenv("ICD_CLIENT_SECRET", "")
ICD_SSL_VERIFY = os.getenv("ICD_SSL_VERIFY", "true").lower() in ("1", "true", "yes")
RAW_NAMC_CSV_PATH = "NATIONAL AYURVEDA MORBIDITY CODES.csv"

# --- CHECKPOINTING & OUTPUT FILES ---
CHECKPOINT_FILE_PATH = "enriched_namc_checkpoint.csv"
OUTPUT_FILE_PATH = "mapped_namaste_data.parquet"

# Use when paused in between runs
# def enrich_dataframe_with_llm(df: pd.DataFrame) -> pd.DataFrame:
#     """
#     MODIFIED VERSION: This function will now ONLY load from the checkpoint 
#     and will NOT make new calls to the Gemini API.
#     """
#     df_enriched = df.copy()

#     # --- RESUME LOGIC ---
#     # This part remains the same. It loads your existing progress.
#     if os.path.exists(CHECKPOINT_FILE_PATH):
#         logging.info(f"Checkpoint file found at '{CHECKPOINT_FILE_PATH}'. Loading previous progress.")
#         df_checkpoint = pd.read_csv(CHECKPOINT_FILE_PATH)
#         df_enriched.set_index('NAMC_term', inplace=True)
#         df_enriched.update(df_checkpoint.set_index('NAMC_term'))
#         df_enriched.reset_index(inplace=True)
#         processed_terms = set(df_checkpoint['NAMC_term'])
#         logging.info(f"Loaded {len(processed_terms)} existing definitions from checkpoint.")
#     # --- END RESUME LOGIC ---

#     # --- MODIFICATION ---
#     # We will now skip the part that generates new definitions.
#     logging.info("Skipping new AI enrichment. Proceeding directly to mapping with existing data.")
    
#     return df_enriched


#use when running end-to-end

def enrich_dataframe_with_llm(df: pd.DataFrame) -> pd.DataFrame:
    if not GEMINI_API_KEY:
        logging.error("Gemini API Key is not configured. AI enrichment cannot proceed.")
        return df
    
    df_enriched = df.copy()
    processed_terms = set()
    if os.path.exists(CHECKPOINT_FILE_PATH):
        logging.info(f"Checkpoint file found at '{CHECKPOINT_FILE_PATH}'. Loading previous progress.")
        df_checkpoint = pd.read_csv(CHECKPOINT_FILE_PATH)
        df_enriched.set_index('NAMC_term', inplace=True)
        df_enriched.update(df_checkpoint.set_index('NAMC_term'))
        df_enriched.reset_index(inplace=True)
        processed_terms = set(df_checkpoint['NAMC_term'])
        logging.info(f"Resuming. {len(processed_terms)} terms have already been enriched.")

    rows_to_enrich = df_enriched[
        (df_enriched['Short_definition'].isnull() | (df_enriched['Short_definition'] == '')) &
        (~df_enriched['NAMC_term'].isin(processed_terms))
    ]
    
    if rows_to_enrich.empty:
        logging.info("All terms have already been enriched. Skipping AI enrichment.")
        return df_enriched

    logging.info(f"Found {len(rows_to_enrich)} new rows with missing definitions. Starting AI enrichment...")
    
    with open(CHECKPOINT_FILE_PATH, 'a', newline='', encoding='utf-8') as f:
        if not processed_terms:
            f.write("NAMC_term,Short_definition\n")

        for row in tqdm(rows_to_enrich.itertuples(), total=len(rows_to_enrich), desc="Generating Definitions"):
            namc_term = getattr(row, "NAMC_term", "")
            if not namc_term: continue
            
            long_def_context = getattr(row, "Long_definition", "")
            try:
                definition = generate_definition(namc_term, long_def=long_def_context, api_key=GEMINI_API_KEY)
            except Exception as e:
                logging.error(f"FINAL ATTEMPT FAILED for '{namc_term}'. Error: {e}")
                definition = "AI enrichment failed after multiple retries."
            
            df_enriched.loc[row.Index, 'Short_definition'] = definition
            f.write(f'"{namc_term}","{definition}"\n')
            f.flush()
            
    return df_enriched

def map_namc_to_icd11(session: requests.Session, df: pd.DataFrame, token: str) -> pd.DataFrame:
    rows = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Mapping NAMC -> ICD-11"):
        row_dict = row._asdict()
        namc_term = row_dict.get("NAMC_term", "")
        short_def = row_dict.get("Short_definition", "")
        long_def = row_dict.get("Long_definition", "")

        top_candidates = rank_icd_candidates(
            namc_term=namc_term,
            short_def=short_def,
            long_def=long_def,
            token=token,
            top_k=1,
            session=session,
            verify_ssl=ICD_SSL_VERIFY,
        )

        if top_candidates:
            row_dict["cand1_score"] = top_candidates[0].get("match_score")
            row_dict["cand1_icd_code"] = top_candidates[0].get("theCode")
            row_dict["cand1_icd_title"] = top_candidates[0].get("title")
        rows.append(row_dict)

    return pd.DataFrame(rows)

def main():
    """Main function to run the entire pipeline and save the result."""
    logging.info("--- Starting Data Pre-processing Pipeline ---")
    try:
        df_raw = pd.read_csv(RAW_NAMC_CSV_PATH, dtype=str, on_bad_lines='skip').fillna('')
        logging.info(f"Loaded {len(df_raw)} rows from {RAW_NAMC_CSV_PATH}.")
    except FileNotFoundError:
        logging.error(f"FATAL: Data file not found at '{RAW_NAMC_CSV_PATH}'. Please create it.")
        return

    df_enriched = enrich_dataframe_with_llm(df_raw)
    
    with requests.Session() as session:
        logging.info("Acquiring ICD-11 API token for mapping...")
        access_token = fetch_icd_access_token(
            client_id=ICD_CLIENT_ID,
            client_secret=ICD_CLIENT_SECRET,
            session=session,
            verify_ssl=ICD_SSL_VERIFY,
        )
        logging.info("✅ ICD-11 token acquired.")
        df_mapped = map_namc_to_icd11(session, df_enriched, access_token)

    df_mapped.dropna(subset=['NAMC_term'], inplace=True)
    df_mapped = df_mapped[df_mapped['NAMC_term'].str.strip() != '']
    df_mapped.to_parquet(OUTPUT_FILE_PATH, index=False)
    
    logging.info(f"--- ✅ SUCCESS: Pre-processing complete. Final data saved to '{OUTPUT_FILE_PATH}' ---")
    logging.info(f"You can now delete the checkpoint file '{CHECKPOINT_FILE_PATH}' if you wish.")

if __name__ == "__main__":
    main()