# app.py
import streamlit as st
import pandas as pd
import requests
import re
import os
import warnings

# --- Core Libraries ---
from rapidfuzz import fuzz
from tenacity import retry, stop_after_attempt, wait_exponential_jitter, retry_if_exception_type
import google.generativeai as genai
from google.api_core import exceptions as google_exceptions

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
ICD_TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
ICD_SEARCH_URL = "https://id.who.int/icd/release/11/2025-01/mms/search"

# --- FHIR Canonical URLs ---
NAMASTE_CS_URL = "http://health.gov.in/fhir/CodeSystem/NAMASTE"
ICD11_MMS_CS_URL = "http://id.who.int/icd/release/11/mms"


# =============================================================================
# API HELPER FUNCTIONS
# =============================================================================

@st.cache_resource(ttl=3600)
def get_icd_access_token():
    if not ICD_CLIENT_ID or not ICD_CLIENT_SECRET:
        st.error("ICD-11 credentials are not configured. Set ICD_CLIENT_ID and ICD_CLIENT_SECRET in .env or Streamlit secrets.")
        return None
    data = {"client_id": ICD_CLIENT_ID, "client_secret": ICD_CLIENT_SECRET, "scope": "icdapi_access", "grant_type": "client_credentials"}
    try:
        resp = requests.post(ICD_TOKEN_URL, data=data, verify=ICD_SSL_VERIFY, timeout=60)
        resp.raise_for_status()
        return resp.json()['access_token']
    except requests.RequestException as e:
        st.error(f"Could not get ICD-11 Token: {e}")
        return None

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=5))
def icd11_search(query: str, token: str):
    headers = {"Authorization": f"Bearer {token}", "Accept": "application/json", "Accept-Language": "en", "API-Version": "v2"}
    params = {"q": query, "useFlexisearch": "true", "flatResults": "true"}
    resp = requests.get(ICD_SEARCH_URL, headers=headers, params=params, verify=ICD_SSL_VERIFY, timeout=60)
    resp.raise_for_status()
    return resp.json().get("destinationEntities", [])

@retry(
    wait=wait_exponential_jitter(initial=5, max=60), stop=stop_after_attempt(5),
    retry=retry_if_exception_type((google_exceptions.ResourceExhausted, google_exceptions.ServiceUnavailable)),
    before_sleep=lambda retry_state: st.warning(f"Rate limit hit. Retrying in {retry_state.next_action.sleep:.0f}s...")
)
def generate_definition_with_ai(namc_term: str, long_def: str = "") -> str:
    if not GEMINI_API_KEY:
        st.error("Gemini API Key is not configured. Please set it as an environment variable.")
        return ""
    genai.configure(api_key=GEMINI_API_KEY)
    model = genai.GenerativeModel('gemini-1.5-flash-latest')
    prompt = (
        f"Analyze the following Ayurvedic medical term and its existing long definition. "
        f"Term: '{namc_term}'. Existing Long Definition: '{long_def}'. "
        f"Based on this, provide a very concise, clinical English definition suitable for searching in a medical database like ICD-11. "
        f"Respond with only the concise definition."
    )
    response = model.generate_content(prompt)
    return response.text.strip().replace('\n', ' ').replace('"', "'")

def find_icd_mapping_for_term(namc_term: str, definition: str, long_def: str = ""):
    token = get_icd_access_token()
    if not token: return []
    search_queries = [q for q in [definition, namc_term] if q and q.strip()]
    agg_candidates, seen_uris = [], set()
    for q in search_queries:
        q_sanitized = re.sub(r'[^\w\s]', '', q)
        if not q_sanitized.strip(): continue
        try:
            results = icd11_search(q_sanitized, token)
            for item in results:
                if (uri := item.get("id")) and uri not in seen_uris:
                    agg_candidates.append(item)
                    seen_uris.add(uri)
        except Exception as e:
            st.warning(f"ICD-11 API call for query '{q_sanitized}' failed: {e}")
    search_text = f"{namc_term} {definition} {long_def}".strip()
    for cand in agg_candidates:
        icd_title_clean = re.sub('<[^<]+?>', '', cand.get("title", ""))
        cand["match_score"] = round(fuzz.token_set_ratio(search_text, icd_title_clean), 2)
        cand["title"] = icd_title_clean
    return sorted(agg_candidates, key=lambda x: x.get("match_score", 0), reverse=True)[:3]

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
    st.markdown("Start typing an Ayurvedic term to get suggestions. Select a term to find its corresponding ICD-11 codes.")
    
    st.markdown("<h5>1. Enter a partial NAMC term (e.g., 'asthi', 'jvara')</h5>", unsafe_allow_html=True)
    search_term = st.text_input("Search Box", label_visibility="collapsed")

    if search_term:
        filtered_df = mapped_df[mapped_df['NAMC_term'].str.contains(search_term, case=False, na=False)]
        
        if not filtered_df.empty:
            suggestion_map = {f"{row.NAMC_term} ({row.NAMC_term_DEVANAGARI})": row.NAMC_term for row in filtered_df.itertuples()}
            
            st.markdown("<h5>2. Choose from the suggested options</h5>", unsafe_allow_html=True)
            selected_formatted_term = st.selectbox("Choose from the suggested options", ["-"] + list(suggestion_map.keys()), label_visibility="collapsed")

            if selected_formatted_term != "-":
                selected_term = suggestion_map[selected_formatted_term]
                result_df = mapped_df[mapped_df['NAMC_term'].str.strip() == selected_term]

                if not result_df.empty:
                    term_data = result_df.iloc[0].to_dict()

                    if 'term' not in st.session_state or st.session_state.term != selected_term:
                        st.session_state.term = selected_term
                        st.session_state.definition = term_data.get('Short_definition', '')
                        st.session_state.candidates = []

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
                            if st.button("🔍 Find ICD-11 Mappings"):
                                with st.spinner(f"Searching ICD-11 for '{selected_term}'..."):
                                    candidates = find_icd_mapping_for_term(
                                        term_data['NAMC_term'], 
                                        current_definition,
                                        term_data.get('Long_definition', '')
                                    )
                                    st.session_state.candidates = candidates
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