import streamlit as st
import pandas as pd
import requests
import re
from rapidfuzz import fuzz
from tenacity import retry, stop_after_attempt, wait_exponential_jitter
import warnings
from urllib3.exceptions import InsecureRequestWarning
import google.generativeai as genai

# --- Suppress warnings for cleaner output ---
warnings.filterwarnings('ignore', category=InsecureRequestWarning)

# =============================================================================
# ---------------------------- CONFIGURATION ----------------------------------
# =============================================================================
# This section contains credentials and API endpoints from your notebook.
# For a real-world application, use st.secrets to protect your keys!

# --- ICD-11 Credentials ---
ICD_CLIENT_ID = '12f7a476-c580-4145-aaad-b52fe481a614_055a0af2-3a95-4a62-adc3-8106c96ad99d'
ICD_CLIENT_SECRET = 'r6rqk5X/VBkyjK0lUMxB0wxlq1IVnP0eLeex5anBPJs='

# --- File Paths ---
RAW_NAMC_CSV_PATH = "NATIONAL AYURVEDA MORBIDITY CODES.csv"

# --- API Settings ---
ICD_TOKEN_URL = "https://icdaccessmanagement.who.int/connect/token"
ICD_SEARCH_URL = "https://id.who.int/icd/release/11/2025-01/mms/search"
REQUESTS_TIMEOUT = 60

# =============================================================================
# -------------------- DATA AND API HELPER FUNCTIONS --------------------------
# =============================================================================
# These functions handle data loading and interactions with the ICD-11 and Gemini APIs.
# We use Streamlit's caching to make the app fast and efficient.

@st.cache_data
def load_namc_data():
    """Loads the NAMC data from the CSV file. Cached for performance."""
    try:
        df = pd.read_csv(RAW_NAMC_CSV_PATH, dtype=str, on_bad_lines='skip')
        # Ensure necessary columns exist and handle missing values
        for col in ['Short_definition', 'NAMC_term_DEVANAGARI']:
            if col not in df.columns:
                df[col] = ''
        df = df.fillna('')
        return df
    except FileNotFoundError:
        st.error(f"Error: The data file '{RAW_NAMC_CSV_PATH}' was not found. Please make sure it's in the same folder as the app.", icon="🚨")
        return None

@st.cache_resource(ttl=3600) # Cache the token for 1 hour
def get_icd_access_token():
    """Gets and caches the ICD-11 API access token."""
    headers = {"Content-Type": "application/x-www-form-urlencoded"}
    data = {
        "client_id": ICD_CLIENT_ID, 
        "client_secret": ICD_CLIENT_SECRET, 
        "scope": "icdapi_access", 
        "grant_type": "client_credentials"
    }
    with requests.Session() as session:
        resp = session.post(ICD_TOKEN_URL, headers=headers, data=data, timeout=REQUESTS_TIMEOUT, verify=False)
        resp.raise_for_status()
        return resp.json()['access_token']

@retry(stop=stop_after_attempt(3), wait=wait_exponential_jitter(initial=1, max=5))
def icd11_search(session, query, token):
    """Performs a search against the ICD-11 API."""
    headers = {
        "Authorization": f"Bearer {token}", 
        "Accept": "application/json", 
        "Accept-Language": "en", 
        "API-Version": "v2"
    }
    params = {"q": query, "useFlexisearch": "true", "flatResults": "true"}
    resp = session.get(ICD_SEARCH_URL, headers=headers, params=params, timeout=REQUESTS_TIMEOUT, verify=False)
    resp.raise_for_status()
    return resp.json().get("destinationEntities", [])

def score_candidate(namc_text, icd_text):
    """Calculates the similarity score between two text strings."""
    if not icd_text or not namc_text: return 0.0
    return round(fuzz.token_set_ratio(namc_text, icd_text), 2)

def configure_gemini():
    """Configures the Gemini API key from Streamlit's secrets."""
    try:
        genai.configure(api_key=st.secrets["GEMINI_API_KEY"])
    except Exception:
        st.error("Gemini API key not found. Please add it to your Streamlit secrets.", icon="🚨")
        st.stop()

def generate_definition_with_ai(namc_term: str, devanagari_term: str) -> str:
    """Generates a clinical definition for a single NAMC term using the Gemini AI."""
    model = genai.GenerativeModel('gemini-1.5-flash-latest')
    prompt = (
        f"Provide a concise, clinical English definition for the Ayurvedic medical term: '{namc_term}' "
        f"(Devanagari: '{devanagari_term}'). The definition should be suitable for searching in a "
        f"medical database like ICD-11. Respond with only the definition, no extra text."
    )
    try:
        response = model.generate_content(prompt)
        return response.text.strip().replace('\n', ' ')
    except Exception as e:
        st.error(f"Gemini API call failed: {e}")
        return ""

def find_icd_mappings_for_term(namc_term, short_def, token):
    """The core mapping logic for a single NAMC term."""
    search_queries = [q for q in [short_def, namc_term] if q and isinstance(q, str) and q.strip()]
    agg_candidates, seen_uris = [], set()

    with requests.Session() as session:
        for q in search_queries:
            q_sanitized = re.sub(r'[^\w\s]', '', q)
            if not q_sanitized.strip():
                continue
            try:
                results = icd11_search(session, q_sanitized, token)
                for item in results:
                    if (uri := item.get("id")) and uri not in seen_uris:
                        agg_candidates.append(item)
                        seen_uris.add(uri)
            except Exception as e:
                st.warning(f"API call for query '{q_sanitized}' failed: {e}")
    
    namc_search_text = f"{namc_term} {short_def}".strip()
    for cand in agg_candidates:
        icd_title = cand.get("title", "")
        icd_title_clean = re.sub('<[^<]+?>', '', icd_title)
        cand["match_score"] = score_candidate(namc_search_text, icd_title_clean)
        cand["title"] = icd_title_clean
        
    return sorted(agg_candidates, key=lambda x: x.get("match_score", 0), reverse=True)[:3]


# =============================================================================
# -------------------------- STREAMLIT UI -------------------------------------
# =============================================================================

st.set_page_config(page_title="NAMC to ICD-11 Mapper", layout="wide")
st.title("🩺 Interactive NAMC to ICD-11 Mapping Tool")
st.markdown("Start typing an Ayurvedic term to get suggestions. Select a term to find its corresponding ICD-11 codes.")

# Load the data once
df_namc = load_namc_data()

if df_namc is not None:
    # --- Step 1: User Input and Auto-Suggestion ---
    user_input = st.text_input(
        "**1. Enter a partial NAMC term (e.g., 'asthi', 'jvara')**", ""
    )

    suggestions = []
    if user_input:
        suggestions = df_namc[df_namc['NAMC_term'].str.contains(user_input, case=False, na=False)]['NAMC_term'].tolist()

    if suggestions:
        # --- Step 2: User Selection from Options ---
        selected_term = st.selectbox(
            "**2. Choose from the suggested options**",
            ["--- Select a Term ---"] + suggestions,
            key="namc_selectbox"
        )

        # --- Step 3: Get Mappings and Display Results ---
        if selected_term != "--- Select a Term ---":
            st.markdown("---")
            
            # Retrieve term details from the main dataframe
            term_row = df_namc[df_namc['NAMC_term'] == selected_term].iloc[0]
            
            # Use session state to manage the definition for the selected term
            if 'definition' not in st.session_state or st.session_state.get('term') != selected_term:
                st.session_state.term = selected_term
                st.session_state.definition = term_row.get('Short_definition', '')

            # Display the current definition or a message if it's missing
            if st.session_state.definition:
                st.write(f"**Existing Definition:** *{st.session_state.definition}*")
            else:
                st.info("This term does not have a pre-existing English definition.")
                # Show the AI generation button only if the definition is missing
                if st.button("✨ Generate Definition with AI"):
                    with st.spinner("Calling Gemini AI to create a definition..."):
                        configure_gemini() # Ensure API key is configured
                        devanagari_term = term_row.get('NAMC_term_DEVANAGARI', '')
                        new_definition = generate_definition_with_ai(selected_term, devanagari_term)
                        if new_definition:
                            st.session_state.definition = new_definition
                            st.rerun() # Rerun to display the new definition immediately

            # Main action button to perform the mapping
            if st.button("🔍 Find ICD-11 Mappings"):
                with st.spinner(f"Searching ICD-11 for '{selected_term}'..."):
                    try:
                        access_token = get_icd_access_token()
                        # Use the definition from session state for mapping
                        top_candidates = find_icd_mappings_for_term(
                            selected_term, 
                            st.session_state.definition, 
                            access_token
                        )

                        st.subheader(f"✅ Top 3 ICD-11 Mapping Candidates")
                        if not top_candidates:
                            st.warning("No potential ICD-11 matches were found.")
                        else:
                            for i, cand in enumerate(top_candidates, 1):
                                col1, col2 = st.columns([4, 1])
                                with col1:
                                    st.markdown(f"**{i}. {cand.get('title', 'No Title')}**")
                                    st.markdown(f"&nbsp;&nbsp;&nbsp;&nbsp;*ICD-11 Code: `{cand.get('theCode', 'N/A')}`*")
                                with col2:
                                    st.metric(label="Match Score", value=f"{cand.get('match_score', 0)}%")
                    
                    except requests.exceptions.HTTPError as e:
                        st.error(f"Authentication Failed for ICD-11 API. Details: {e.response.text}")
                    except Exception as e:
                        st.error(f"An unexpected error occurred: {e}")

    elif user_input:
        st.info("No matching NAMC terms found. Please try a different search.")