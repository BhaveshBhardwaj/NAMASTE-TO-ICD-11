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
from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type
from rapidfuzz import fuzz
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions
from urllib3.exceptions import InsecureRequestWarning

# --- Suppress Warnings & Configure Logging ---
warnings.filterwarnings('ignore', category=InsecureRequestWarning)
logging.basicConfig(level=logging.INFO, format="%(asctime)s [%(levelname)s] %(message)s")

# --- Configuration ---
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "")
ICD_CLIENT_ID = os.getenv("ICD_CLIENT_ID", "")
ICD_CLIENT_SECRET = os.getenv("ICD_CLIENT_SECRET", "")
ICD_SSL_VERIFY = os.getenv("ICD_SSL_VERIFY", "true").lower() in ("1", "true", "yes")
RAW_NAMC_CSV_PATH = "NATIONAL AYURVEDA MORBIDITY CODES.csv"
ICD_TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
ICD_SEARCH_URL = "https://id.who.int/icd/release/11/2025-01/mms/search"

# --- CHECKPOINTING & OUTPUT FILES ---
CHECKPOINT_FILE_PATH = "enriched_namc_checkpoint.csv"
OUTPUT_FILE_PATH = "mapped_namaste_data.parquet"

@retry(
    wait=wait_exponential_jitter(initial=5, max=60),
    stop=stop_after_attempt(5),
    retry=retry_if_exception_type((
        google_exceptions.ResourceExhausted,
        google_exceptions.ServiceUnavailable,
        google_exceptions.InternalServerError,
    )),
    before_sleep=lambda retry_state: logging.info(f"Rate limit hit or server error. Retrying in {retry_state.next_action.sleep:.2f} seconds...")
)

def generate_definition_with_retry(model, prompt: str) -> str:
    response = model.generate_content(prompt)
    return response.text.strip().replace('\n', ' ').replace('"', "'")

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
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash-latest')
    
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
            
            # --- MODIFICATION 1: Use Long_definition as context for the AI prompt ---
            long_def_context = getattr(row, "Long_definition", "")
            prompt = (
                f"Analyze the following Ayurvedic medical term and its existing long definition. "
                f"Term: '{namc_term}'. "
                f"Existing Long Definition: '{long_def_context}'. "
                f"Based on this, provide a very concise, clinical English definition suitable for searching in a medical database like ICD-11. "
                f"Respond with only the concise definition."
            )
            
            try:
                definition = generate_definition_with_retry(model, prompt)
            except Exception as e:
                logging.error(f"FINAL ATTEMPT FAILED for '{namc_term}'. Error: {e}")
                definition = "AI enrichment failed after multiple retries."
            
            df_enriched.loc[row.Index, 'Short_definition'] = definition
            f.write(f'"{namc_term}","{definition}"\n')
            f.flush()
            
    return df_enriched

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=5))
def get_icd_access_token(session: requests.Session) -> str:
    if not ICD_CLIENT_ID or not ICD_CLIENT_SECRET:
        raise RuntimeError("ICD_CLIENT_ID and ICD_CLIENT_SECRET must be set in environment variables or .env.")
    data = {"client_id": ICD_CLIENT_ID, "client_secret": ICD_CLIENT_SECRET, "scope": "icdapi_access", "grant_type": "client_credentials"}
    resp = session.post(ICD_TOKEN_URL, data=data, verify=ICD_SSL_VERIFY, timeout=60)
    resp.raise_for_status()
    return resp.json()['access_token']

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=5))
def icd11_search(session: requests.Session, query: str, token: str) -> List[Dict[str, Any]]:
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", "Accept-Language": "en", "API-Version": "v2"}
    params = {"q": query, "useFlexisearch": "true", "flatResults": "true"}
    resp = session.get(ICD_SEARCH_URL, headers=headers, params=params, verify=ICD_SSL_VERIFY, timeout=60)
    resp.raise_for_status()
    return resp.json().get("destinationEntities", [])

def map_namc_to_icd11(session: requests.Session, df: pd.DataFrame, token: str) -> pd.DataFrame:
    rows = []
    for row in tqdm(df.itertuples(index=False), total=len(df), desc="Mapping NAMC -> ICD-11"):
        row_dict = row._asdict()
        namc_term = row_dict.get("NAMC_term", "")
        short_def = row_dict.get("Short_definition", "")
        # --- MODIFICATION 2: Use Long_definition for ICD-11 searching and scoring ---
        long_def = row_dict.get("Long_definition", "")
        
        # We still prioritize the short_def and namc_term for direct API queries
        search_queries = [q for q in [short_def, namc_term] if q and q.strip()]
        
        agg_candidates, seen_uris = [], set()
        for q in search_queries:
            q_sanitized = re.sub(r'[^\w\s]', '', q)
            if not q_sanitized.strip(): continue
            try:
                results = icd11_search(session, q_sanitized, token)
                for item in results:
                    if (uri := item.get("id")) and uri not in seen_uris:
                        agg_candidates.append(item)
                        seen_uris.add(uri)
            except Exception as e:
                logging.warning(f"Query '{q_sanitized}' failed: {e}")
        
        # We combine all text for the final, more accurate fuzzy score calculation
        namc_search_text = f"{namc_term} {short_def} {long_def}".strip()
        
        for cand in agg_candidates:
            icd_title = cand.get("title", "")
            icd_title_clean = re.sub('<[^<]+?>', '', icd_title)
            cand["match_score"] = round(fuzz.token_set_ratio(namc_search_text, icd_title_clean), 2)
            cand["title"] = icd_title_clean
            
        top_candidates = sorted(agg_candidates, key=lambda x: x.get("match_score", 0), reverse=True)[:1]
        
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
        access_token = get_icd_access_token(session)
        logging.info("✅ ICD-11 token acquired.")
        df_mapped = map_namc_to_icd11(session, df_enriched, access_token)

    df_mapped.dropna(subset=['NAMC_term'], inplace=True)
    df_mapped = df_mapped[df_mapped['NAMC_term'].str.strip() != '']
    df_mapped.to_parquet(OUTPUT_FILE_PATH, index=False)
    
    logging.info(f"--- ✅ SUCCESS: Pre-processing complete. Final data saved to '{OUTPUT_FILE_PATH}' ---")
    logging.info(f"You can now delete the checkpoint file '{CHECKPOINT_FILE_PATH}' if you wish.")

if __name__ == "__main__":
    main()