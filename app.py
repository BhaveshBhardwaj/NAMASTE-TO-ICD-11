"""Streamlit interface for finding ICD-11 codes for NAMASTE terms."""

import pandas as pd
import requests
import streamlit as st
from dotenv import load_dotenv

from icd_mapper import (
    ConfigurationError,
    IcdClient,
    build_condition,
    find_candidates,
    generate_definition,
    search_terms,
)

DATA_PATH = "mapped_namaste_data.parquet"
MAX_SUGGESTIONS = 200


@st.cache_data
def load_data() -> pd.DataFrame:
    return pd.read_parquet(DATA_PATH)


@st.cache_resource
def icd_client() -> IcdClient:
    return IcdClient.from_env()


def run_safely(label: str, action):
    """Run a network action and show failures without exposing request details."""
    try:
        with st.spinner(label):
            return action()
    except ConfigurationError as error:
        st.error(str(error))
    except (requests.RequestException, ValueError, KeyError) as error:
        st.error(f"The external service request failed ({type(error).__name__}). Try again later.")
    return None


def select_term(frame: pd.DataFrame) -> pd.Series | None:
    text = st.text_input("Search by term, Devanagari or NAMC code", placeholder="jvara, asthi")
    if not text:
        return None
    matches = search_terms(frame, text)
    if matches.empty:
        st.warning("No matching terms found.")
        return None
    if len(matches) > MAX_SUGGESTIONS:
        st.caption(f"Showing the first {MAX_SUGGESTIONS} of {len(matches)} matches.")
        matches = matches.head(MAX_SUGGESTIONS)

    index = st.selectbox(
        "Choose a term",
        matches.index,
        index=None,
        format_func=lambda i: (
            f"{frame.at[i, 'NAMC_term']} ({frame.at[i, 'NAMC_term_DEVANAGARI']}) "
            f"· {frame.at[i, 'NAMC_CODE']}"
        ),
    )
    return None if index is None else frame.loc[index]


def show_term(row: pd.Series) -> None:
    code = row["NAMC_CODE"]
    if st.session_state.get("code") != code:
        st.session_state.update(code=code, definition=row["Short_definition"], candidates=None)

    st.subheader(row["NAMC_term"])
    st.caption(f"{row['NAMC_term_DEVANAGARI']} · {code}")
    if row["Long_definition"]:
        st.write(row["Long_definition"])

    definition = st.text_area("Clinical definition used for the search", key="definition")
    generate, search = st.columns(2)

    def fill_definition():
        result = run_safely(
            "Generating a definition...",
            lambda: generate_definition(row["NAMC_term"], row["Long_definition"]),
        )
        if result:
            st.session_state.definition = result

    generate.button("Generate definition with AI", on_click=fill_definition)
    if search.button("Find ICD-11 codes", type="primary"):
        st.session_state.candidates = run_safely(
            "Searching ICD-11...",
            lambda: find_candidates(
                icd_client(), row["NAMC_term"], definition, row["Long_definition"]
            ),
        )

    candidates = st.session_state.candidates
    if candidates is None:
        return
    if not candidates:
        st.info("No ICD-11 candidates found. Try editing the definition.")
        return

    st.subheader("Suggested ICD-11 codes")
    st.caption("Scores measure text similarity, not clinical accuracy. A clinician must confirm.")
    for column, candidate in zip(st.columns(len(candidates)), candidates):
        column.metric(candidate.code or "No code", f"{candidate.score:.0f}%")
        column.write(candidate.title)

    chosen = st.radio(
        "Code to use in the FHIR record",
        candidates,
        format_func=lambda candidate: f"{candidate.code} {candidate.title}",
    )
    patient_id = st.text_input("Patient ID", value="example")
    with st.expander("FHIR Condition"):
        st.json(build_condition(code, row["NAMC_term"], chosen, patient_id))


def main() -> None:
    load_dotenv()
    st.set_page_config(page_title="NAMASTE to ICD-11", layout="wide")
    st.title("NAMASTE to ICD-11 mapping")
    try:
        frame = load_data()
    except FileNotFoundError:
        st.error(f"{DATA_PATH} was not found. Run: python preprocess_data.py")
        return
    row = select_term(frame)
    if row is not None:
        show_term(row)


main()
