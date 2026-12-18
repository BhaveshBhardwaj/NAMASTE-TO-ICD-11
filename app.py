# app.py
import streamlit as st
import pandas as pd
import requests
import re
import os
import warnings

# --- Core Libraries ---
from mapping_core import (
    ICD11_MMS_CS_URL,
    NAMASTE_CS_URL,
    extract_premapped_candidate,
    fetch_icd_access_token,
    filter_namaste_dataframe,
    generate_definition,
    rank_icd_candidates,
)

# --- FHIR Libraries ---
from fhir.resources.condition import Condition
from fhir.resources.coding import Coding

# --- Suppress Warnings ---
from urllib3.exceptions import InsecureRequestWarning
warnings.filterwarnings('ignore', category=InsecureRequestWarning)

# =============================================================================
# CONFIGURATION
# =============================================================================

# --- API Keys & Credentials ---
from dotenv import load_dotenv
load_dotenv()

def _get_config(key: str, default: str = "") -> str:
    val = os.getenv(key)
    if val:
        return val
    try:
        return st.secrets.get(key, default)
    except Exception:
        return default

GEMINI_API_KEY = _get_config("GEMINI_API_KEY")
ICD_CLIENT_ID = _get_config("ICD_CLIENT_ID")
ICD_CLIENT_SECRET = _get_config("ICD_CLIENT_SECRET")
ICD_SSL_VERIFY = _get_config("ICD_SSL_VERIFY", "true").lower() in ("1", "true", "yes")

# --- File Paths & URLs ---
PROCESSED_FILE_PATH = "mapped_namaste_data.parquet"


# =============================================================================
# API HELPER FUNCTIONS
# =============================================================================

@st.cache_resource(ttl=3600)
def get_icd_access_token():
    if not ICD_CLIENT_ID or not ICD_CLIENT_SECRET:
        st.error("ICD-11 credentials are not configured. Set ICD_CLIENT_ID and ICD_CLIENT_SECRET in .env or Streamlit secrets.")
        return None
    try:
        return fetch_icd_access_token(
            client_id=ICD_CLIENT_ID,
            client_secret=ICD_CLIENT_SECRET,
            verify_ssl=ICD_SSL_VERIFY,
        )
    except requests.RequestException as e:
        st.error(f"Could not get ICD-11 Token: {e}")
        return None

def generate_definition_with_ai(namc_term: str, long_def: str = "") -> str:
    if not GEMINI_API_KEY:
        st.error("Gemini API Key is not configured. Please set it as an environment variable.")
        return ""
    try:
        return generate_definition(namc_term, long_def=long_def, api_key=GEMINI_API_KEY)
    except Exception as e:
        st.error(f"Gemini API call failed: {e}")
        return ""

def find_icd_mapping_for_term(namc_term: str, definition: str, long_def: str = ""):
    token = get_icd_access_token()
    if not token:
        return []
    return rank_icd_candidates(
        namc_term=namc_term,
        short_def=definition,
        long_def=long_def,
        token=token,
        top_k=3,
        verify_ssl=ICD_SSL_VERIFY,
        on_query_error=lambda q, e: st.warning(f"ICD-11 API call for query '{q}' failed: {e}"),
    )

# =============================================================================
# DATA LOADING
# =============================================================================

@st.cache_data
def load_data():
    try:
        return pd.read_parquet(PROCESSED_FILE_PATH)
    except FileNotFoundError:
        return None

# =============================================================================
# STREAMLIT USER INTERFACE
# =============================================================================

st.set_page_config(page_title="NAMASTE to ICD-11 Mapper", layout="wide")
st.title("🩺 Interactive NAMC to ICD-11 Mapping Tool")

mapped_df = load_data()

if mapped_df is not None:
    # --- SIDEBAR FILTERS ---
    with st.sidebar:
        st.header("🔎 Search & Filters")
        branches = ["All"]
        if "Ontology_branches" in mapped_df.columns:
            unique_branches = sorted(
                b for b in mapped_df["Ontology_branches"].dropna().astype(str).unique() if b.strip()
            )
            branches.extend(unique_branches)
        selected_branch = st.selectbox("Ontology Branch", branches)
        min_score = st.slider("Min Pre-mapped Score (%)", 0, 100, 0, step=5)

    st.markdown("Search by Ayurvedic term, NAMC code, Devanagari script, diacritics, or clinical definition.")
    
    st.markdown("<h5>1. Search NAMC term, code, or definition (e.g., 'asthi', 'jvara', 'AA')</h5>", unsafe_allow_html=True)
    search_term = st.text_input("Search Box", label_visibility="collapsed")

    if search_term or selected_branch != "All" or min_score > 0:
        filtered_df = filter_namaste_dataframe(
            mapped_df,
            query=search_term,
            ontology_branch=selected_branch,
            min_score=min_score,
        )
        
        if not filtered_df.empty:
            suggestion_map = {
                f"{row.NAMC_term} [{getattr(row, 'NAMC_CODE', '')}] ({getattr(row, 'NAMC_term_DEVANAGARI', '')})": row.NAMC_term
                for row in filtered_df.head(100).itertuples()
            }
            
            st.markdown(f"<h5>2. Choose from the suggested options ({len(filtered_df)} matches)</h5>", unsafe_allow_html=True)
            selected_formatted_term = st.selectbox("Choose from the suggested options", ["-"] + list(suggestion_map.keys()), label_visibility="collapsed")

            if selected_formatted_term != "-":
                selected_term = suggestion_map[selected_formatted_term]
                result_df = mapped_df[mapped_df['NAMC_term'].str.strip() == selected_term]

                if not result_df.empty:
                    term_data = result_df.iloc[0].to_dict()

                    if 'term' not in st.session_state or st.session_state.term != selected_term:
                        st.session_state.term = selected_term
                        st.session_state.definition = term_data.get('Short_definition', '')
                        premapped = extract_premapped_candidate(term_data)
                        st.session_state.candidates = [premapped] if premapped else []

                    st.divider()
                    st.header("3. View Definition and Find Mapping")

                    # --- NAMASTE TERM CARD ---
                    with st.container(border=True):
                        st.subheader(f"🌿 NAMASTE: {term_data['NAMC_term']}")
                        st.caption(term_data.get('NAMC_term_DEVANAGARI', ''))
                        
                        current_definition = st.session_state.get('definition', '')
                        if not current_definition or "AI enrichment failed" in current_definition:
                            st.info("This term needs a clinical definition for accurate mapping.")
                            if st.button("✨ Generate Definition with AI"):
                                with st.spinner("Calling AI..."):
                                    new_def = generate_definition_with_ai(term_data['NAMC_term'], term_data.get('Long_definition', ''))
                                    if new_def:
                                        st.session_state.definition = new_def
                                        st.rerun()
                        else:
                            st.write("**Clinical Definition:**")
                            st.write(f"> {current_definition}")
                            if st.button("🔍 Find Live ICD-11 Mappings"):
                                with st.spinner(f"Searching ICD-11 for '{selected_term}'..."):
                                    candidates = find_icd_mapping_for_term(
                                        term_data['NAMC_term'], 
                                        current_definition,
                                        term_data.get('Long_definition', '')
                                    )
                                    if candidates:
                                        st.session_state.candidates = candidates
                                    else:
                                        st.info("Live ICD-11 lookup returned no new results; keeping pre-mapped fallback if available.")
                                    st.rerun()

                    # --- RESULTS SECTION ---
                    if 'candidates' in st.session_state and st.session_state.candidates:
                        st.subheader("🌐 Top ICD-11 Mapping Candidates")
                        cols = st.columns(len(st.session_state.candidates))

                        for i, cand in enumerate(st.session_state.candidates):
                            with cols[i].container(border=True):
                                st.markdown(f"**{cand.get('title', 'No Title')}**")
                                c1, c2 = st.columns(2)
                                c1.metric("ICD-11 Code", cand.get('theCode', 'N/A'))
                                score = cand.get('match_score', 0)
                                c2.metric("Match Score", f"{score}%")
                                st.progress(int(score), text=f"Confidence: {int(score)}%")
                        
                        st.divider()
                        
                        # --- FHIR RESOURCE EXPANDER ---
                        with st.expander("📄 View Generated FHIR 'Condition' Resource"):
                            top_candidate = st.session_state.candidates[0]
                            condition_resource = Condition.construct(
                                clinicalStatus={"coding": [{"system": "http://terminology.hl7.org/CodeSystem/condition-clinical", "code": "active"}]},
                                subject={"reference": "Patient/ABHA-12345"},
                                code={
                                    "text": term_data['NAMC_term'],
                                    "coding": [
                                        Coding(system=NAMASTE_CS_URL, code=term_data['NAMC_term'], display=term_data['NAMC_term']).dict(),
                                        Coding(system=ICD11_MMS_CS_URL, code=top_candidate.get('theCode'), display=top_candidate.get('title')).dict()
                                    ]
                                }
                            )
                            st.json(condition_resource.json(indent=2))
        else:
            st.warning("No matching terms found in the processed data.")
else:
    st.error(f"Error: The processed data file '{PROCESSED_FILE_PATH}' was not found.", icon="🚨")
    st.info(f"Please run the `preprocess_data.py` script from your terminal to generate the required data file.")
    st.code("python preprocess_data.py")