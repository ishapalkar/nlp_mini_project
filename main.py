"""
Streamlit UI for legal clause analysis.
"""

import os
import pandas as pd
import streamlit as st

from agent import run_clause_workflow
from pdf_utils import extract_text_from_pdf


DATASET_PATH = "legal_contract_clauses.csv"


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    """
    Load dataset and normalize expected clause text column.
    """
    df = pd.read_csv(path)
    if "clause_text" not in df.columns:
        # Fallback: first column treated as clause text if schema differs.
        first_col = df.columns[0]
        df = df.rename(columns={first_col: "clause_text"})
    df["clause_text"] = df["clause_text"].fillna("").astype(str)
    return df


def main() -> None:
    st.title("Legal Clause AI Assistant")
    st.caption("LangChain + Groq powered clause classification and analysis")
    api_key_input = st.sidebar.text_input("Groq API Key (optional)", type="password")
    if api_key_input.strip():
        os.environ["GROQ_API_KEY"] = api_key_input.strip()
        st.sidebar.success("Using sidebar API key for this session.")
    else:
        st.sidebar.caption("Using GROQ_API_KEY from .env")

    # STEP 2: Load dataset and show sample.
    try:
        df = load_dataset(DATASET_PATH)
        st.subheader("Dataset Sample")
        st.write(df[["clause_text"]].head(5))
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        return

    st.subheader("Input Clause")

    # A) Manual text input
    manual_clause = st.text_area("Enter clause manually", height=150)

    # B) Dataset dropdown selection
    clause_options = ["-- Select clause from dataset --"] + df["clause_text"].tolist()
    selected_clause = st.selectbox("Or choose clause from dataset", clause_options, index=0)

    # C) PDF upload
    uploaded_pdf = st.file_uploader("Or upload PDF file", type=["pdf"])

    if st.button("Analyze Clause"):
        clause_text = ""
        is_pdf_input = False

        # Priority: PDF > manual text > dataset selection.
        if uploaded_pdf is not None:
            try:
                clause_text = extract_text_from_pdf(uploaded_pdf)
                is_pdf_input = True
            except Exception as exc:
                st.error(f"PDF extraction failed: {exc}")
                return
        elif manual_clause.strip():
            clause_text = manual_clause.strip()
        elif selected_clause != "-- Select clause from dataset --":
            clause_text = selected_clause.strip()

        if not clause_text:
            st.warning("Please provide input via text, dataset, or PDF.")
            return

        with st.spinner("Analyzing clause..."):
            try:
                results = run_clause_workflow(clause_text, use_retrieval=is_pdf_input)
            except Exception as exc:
                st.error(f"Analysis failed: {exc}")
                return

        st.success("Clause analysis completed.")
        if results.get("retrieval_used"):
            st.write(
                f"RAG applied: split into {results.get('total_chunks', 0)} chunks, "
                f"retrieved top {results.get('retrieved_chunks', 0)} chunks."
            )
        st.subheader("Results")
        st.write(f"**Clause Type:** {results.get('clause_type', '')}")
        st.write(f"**Summary:** {results.get('summary', '')}")
        st.write(f"**Risk Level:** {results.get('risk', '')}")
        st.write(f"**Translation (Hindi):** {results.get('translation_hi', '')}")
        st.subheader("Detailed Clause Analysis")
        st.write(results.get("detailed_analysis", ""))


if __name__ == "__main__":
    main()
