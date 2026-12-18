# app.py
import streamlit as st
import pandas as pd
import requests
import re
import os
import warnings

# --- Core Libraries ---
import json
from fhir_utils import build_fhir_bundle, build_fhir_concept_map, build_fhir_condition
from mapping_core import (
    ICD11_MMS_CS_URL,
    NAMASTE_CS_URL,
    batch_map_queries,
    extract_premapped_candidate,
    fetch_icd_access_token,
    filter_namaste_dataframe,
    generate_definition,
    rank_icd_candidates,
)
from review_store import (
    DEFAULT_REVIEW_FILE,
    get_verified_mapping,
    load_verified_mappings,
    save_verified_mapping,
)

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

    tab_single, tab_batch, tab_analytics = st.tabs(
        ["🔍 Single Term Mapping", "📦 Batch CSV Mapping", "📊 Dataset Analytics"]
    )

    with tab_single:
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
                            with st.expander("📄 View & Export Generated FHIR Resources", expanded=False):
                                f_col1, f_col2 = st.columns(2)
                                cand_labels = [
                                    f"#{idx + 1}: {c.get('theCode', 'N/A')} — {c.get('title', 'No Title')} ({c.get('match_score', 0)}%)"
                                    for idx, c in enumerate(st.session_state.candidates)
                                ]
                                selected_cand_idx = f_col1.selectbox(
                                    "Select ICD-11 Candidate for FHIR Binding",
                                    options=list(range(len(cand_labels))),
                                    format_func=lambda i: cand_labels[i],
                                )
                                patient_id_input = f_col2.text_input("Patient ABHA / ID", value="ABHA-12345")

                                chosen_candidate = st.session_state.candidates[selected_cand_idx]
                                condition_dict = build_fhir_condition(
                                    term_data, chosen_candidate, patient_id=patient_id_input
                                )
                                concept_map_dict = build_fhir_concept_map(
                                    [{"term_data": term_data, "candidate": chosen_candidate}]
                                )

                                fhir_tab1, fhir_tab2 = st.tabs(["FHIR Condition", "FHIR ConceptMap"])
                                with fhir_tab1:
                                    condition_json = json.dumps(condition_dict, indent=2)
                                    st.json(condition_dict)
                                    st.download_button(
                                        "⬇️ Download Condition JSON",
                                        data=condition_json,
                                        file_name=f"condition_{term_data.get('NAMC_CODE', 'namc')}.json",
                                        mime="application/json",
                                    )
                                with fhir_tab2:
                                    concept_map_json = json.dumps(concept_map_dict, indent=2)
                                    st.json(concept_map_dict)
                                    st.download_button(
                                        "⬇️ Download ConceptMap JSON",
                                        data=concept_map_json,
                                        file_name=f"conceptmap_{term_data.get('NAMC_CODE', 'namc')}.json",
                                        mime="application/json",
                                    )

                            # --- CLINICIAN REVIEW & OVERRIDE ---
                            with st.expander("🩺 Clinician Review & Mapping Override"):
                                existing_review = get_verified_mapping(term_data["NAMC_term"])
                                if existing_review:
                                    st.success(
                                        f"Verified ({existing_review['status']}): "
                                        f"**{existing_review['icd11_code']}** — {existing_review['icd11_title']} "
                                        f"(by {existing_review.get('reviewer') or 'Clinician'} at {existing_review['updated_at']})"
                                    )
                                review_mode = st.radio(
                                    "Review Action",
                                    ["Approve Selected Candidate", "Manual Override"],
                                    horizontal=True,
                                )
                                r_col1, r_col2 = st.columns(2)
                                if review_mode == "Approve Selected Candidate":
                                    override_code = r_col1.text_input(
                                        "ICD-11 Code",
                                        value=str(chosen_candidate.get("theCode", "")),
                                        disabled=True,
                                    )
                                    override_title = r_col2.text_input(
                                        "ICD-11 Title",
                                        value=str(chosen_candidate.get("title", "")),
                                        disabled=True,
                                    )
                                    review_status = "approved"
                                else:
                                    override_code = r_col1.text_input(
                                        "Override ICD-11 Code",
                                        value=existing_review["icd11_code"] if existing_review else "",
                                    )
                                    override_title = r_col2.text_input(
                                        "Override ICD-11 Title",
                                        value=existing_review["icd11_title"] if existing_review else "",
                                    )
                                    review_status = "overridden"

                                r_col3, r_col4 = st.columns(2)
                                reviewer_name = r_col3.text_input(
                                    "Reviewer Name / ID",
                                    value=existing_review.get("reviewer", "") if existing_review else "",
                                )
                                review_notes = r_col4.text_input(
                                    "Clinical Notes",
                                    value=existing_review.get("notes", "") if existing_review else "",
                                )

                                if st.button("💾 Save Verified Mapping"):
                                    if not override_code.strip():
                                        st.warning("Please provide a valid ICD-11 code before saving.")
                                    else:
                                        save_verified_mapping(
                                            namc_code=str(term_data.get("NAMC_CODE", "")),
                                            namc_term=term_data["NAMC_term"],
                                            icd11_code=override_code,
                                            icd11_title=override_title,
                                            status=review_status,
                                            reviewer=reviewer_name,
                                            notes=review_notes,
                                        )
                                        st.success("Saved verified mapping to review log.")
                                        st.rerun()

                                all_reviews = load_verified_mappings()
                                if all_reviews:
                                    reviews_csv = pd.DataFrame(all_reviews).to_csv(index=False)
                                    st.download_button(
                                        f"⬇️ Export All Verified Mappings ({len(all_reviews)})",
                                        data=reviews_csv,
                                        file_name=DEFAULT_REVIEW_FILE,
                                        mime="text/csv",
                                    )
            else:
                st.warning("No matching terms found in the processed data.")

    with tab_batch:
        st.subheader("📦 Batch NAMASTE to ICD-11 Mapping")
        st.markdown("Upload a CSV containing a `NAMC_term` or `NAMC_CODE` column to map multiple codes at once and export as CSV or a FHIR `Bundle`.")
        uploaded_file = st.file_uploader("Upload CSV", type=["csv"])
        b_col1, b_col2 = st.columns(2)
        use_live = b_col1.checkbox("Use live WHO ICD-11 API fallback for unmapped terms", value=False)
        batch_patient = b_col2.text_input("Patient ID for FHIR Bundle", value="ABHA-12345")

        if uploaded_file is not None:
            batch_input_df = pd.read_csv(uploaded_file, dtype=str).fillna("")
            candidate_cols = [c for c in ("NAMC_CODE", "NAMC_term") if c in batch_input_df.columns]
            if not candidate_cols:
                st.error("CSV must contain at least a `NAMC_CODE` or `NAMC_term` column.")
            else:
                target_col = st.selectbox("Column to map", candidate_cols)
                if st.button("🚀 Run Batch Mapping"):
                    token = get_icd_access_token() if use_live else ""
                    with st.spinner("Mapping batch terms..."):
                        batch_results = batch_map_queries(
                            queries=batch_input_df[target_col].tolist(),
                            reference_df=mapped_df,
                            token=token or "",
                            use_live_fallback=use_live,
                            verify_ssl=ICD_SSL_VERIFY,
                        )
                    st.session_state.batch_results = batch_results

                if st.session_state.get("batch_results"):
                    res_df = pd.DataFrame(st.session_state.batch_results)
                    st.dataframe(res_df, use_container_width=True)
                    conditions = [
                        build_fhir_condition(
                            {"NAMC_CODE": r["NAMC_CODE"], "NAMC_term": r["NAMC_term"]},
                            {"theCode": r["icd11_code"], "title": r["icd11_title"]},
                            patient_id=batch_patient,
                        )
                        for r in st.session_state.batch_results
                        if r.get("icd11_code")
                    ]
                    bundle = build_fhir_bundle(conditions)
                    d1, d2 = st.columns(2)
                    d1.download_button(
                        "⬇️ Download Mapped CSV",
                        data=res_df.to_csv(index=False),
                        file_name="batch_namaste_icd11_mapped.csv",
                        mime="text/csv",
                    )
                    d2.download_button(
                        f"⬇️ Download FHIR Bundle ({len(conditions)} Conditions)",
                        data=json.dumps(bundle, indent=2),
                        file_name="namaste_icd11_bundle.json",
                        mime="application/json",
                    )

    with tab_analytics:
        st.subheader("📊 NAMASTE-to-ICD-11 Mapping Coverage & Quality")
        total_terms = len(mapped_df)
        has_def = (
            mapped_df["Short_definition"].fillna("").astype(str).str.strip() != ""
        ).sum() if "Short_definition" in mapped_df.columns else 0
        has_icd = (
            mapped_df["cand1_icd_code"].fillna("").astype(str).str.strip() != ""
        ).sum() if "cand1_icd_code" in mapped_df.columns else 0
        avg_score = (
            round(float(mapped_df["cand1_score"].dropna().astype(float).mean()), 2)
            if "cand1_score" in mapped_df.columns and not mapped_df["cand1_score"].dropna().empty
            else 0.0
        )
        verified_count = len(load_verified_mappings())

        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total NAMC Terms", f"{total_terms:,}")
        m2.metric("With Short Definition", f"{has_def:,}", f"{(100 * has_def / total_terms):.1f}%" if total_terms else "0%")
        m3.metric("Pre-mapped to ICD-11", f"{has_icd:,}", f"{(100 * has_icd / total_terms):.1f}%" if total_terms else "0%")
        m4.metric("Avg Match Score / Verified", f"{avg_score}%", f"{verified_count} reviewed")

        c_left, c_right = st.columns(2)
        with c_left:
            if "cand1_score" in mapped_df.columns:
                st.markdown("**Match Score Distribution**")
                scores = mapped_df["cand1_score"].dropna().astype(float)
                bins = pd.cut(scores, bins=[0, 40, 60, 80, 100], labels=["0-40%", "40-60%", "60-80%", "80-100%"])
                st.bar_chart(bins.value_counts().sort_index())
        with c_right:
            if "Ontology_branches" in mapped_df.columns:
                st.markdown("**Top Ontology Branches**")
                branch_counts = (
                    mapped_df["Ontology_branches"]
                    .fillna("")
                    .astype(str)
                    .loc[lambda s: s.str.strip() != ""]
                    .value_counts()
                    .head(10)
                )
                if not branch_counts.empty:
                    st.bar_chart(branch_counts)
                else:
                    st.info("No ontology branch annotations found in the dataset.")
else:
    st.error(f"Error: The processed data file '{PROCESSED_FILE_PATH}' was not found.", icon="🚨")
    st.info(f"Please run the `preprocess_data.py` script from your terminal to generate the required data file.")
    st.code("python preprocess_data.py")