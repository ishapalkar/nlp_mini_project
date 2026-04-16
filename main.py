"""
Streamlit UI for legal clause analysis.
"""

import os
import re
from collections import Counter
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
import plotly.express as px

from agent import run_clause_workflow
from pdf_utils import extract_text_from_pdf


DATASET_PATH = "legal_contract_clauses.csv"
RISK_LABELS = ["low", "medium", "high"]
RISK_SCORES = {"low": 0.3, "medium": 0.65, "high": 0.95}
STOPWORDS = {
    "the", "and", "for", "that", "with", "this", "from", "have", "will", "shall",
    "into", "within", "their", "there", "here", "where", "when", "which", "your",
    "you", "are", "not", "but", "any", "all", "its", "our", "can", "has", "had",
    "was", "were", "been", "being", "than", "then", "upon", "such", "also", "may",
    "must", "only", "each", "both", "between", "under", "over", "after", "before",
}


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


def normalize_risk_label(label: str) -> str:
    """Map free-form risk output to low/medium/high when possible."""
    text = (label or "").strip().lower()
    for candidate in RISK_LABELS:
        if candidate in text:
            return candidate
    return "unknown"


def text_metrics(text: str) -> dict[str, float]:
    """Compute basic document metrics for quick quality inspection."""
    cleaned = (text or "").strip()
    words = re.findall(r"\b\w+\b", cleaned)
    sentences = [s for s in re.split(r"[.!?]+", cleaned) if s.strip()]
    word_count = len(words)
    sentence_count = len(sentences)
    char_count = len(cleaned)
    avg_sentence_len = (word_count / sentence_count) if sentence_count else 0.0
    return {
        "Words": float(word_count),
        "Sentences": float(sentence_count),
        "Characters": float(char_count),
        "Avg Words / Sentence": round(avg_sentence_len, 2),
    }


def top_term_frequencies(text: str, top_n: int = 10) -> pd.Series:
    """Return top keyword frequencies for visualization."""
    tokens = re.findall(r"\b[a-zA-Z]{3,}\b", (text or "").lower())
    filtered = [tok for tok in tokens if tok not in STOPWORDS]
    freq = Counter(filtered)
    top_items = freq.most_common(top_n)
    if not top_items:
        return pd.Series(dtype="int64")
    return pd.Series({k: v for k, v in top_items}, name="frequency")


def create_risk_gauge_chart(risk_label: str, risk_score: float) -> go.Figure:
    """Create an interactive risk level gauge chart."""
    colors = ["#28a745", "#ffc107", "#dc3545"]  # green, yellow, red
    risk_map = {"low": 0, "medium": 1, "high": 2}
    color_idx = risk_map.get(risk_label.lower(), 1)
    
    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=risk_score * 100,
        title={"text": "Risk Level Score"},
        domain={"x": [0, 1], "y": [0, 1]},
        gauge={
            "axis": {"range": [0, 100]},
            "bar": {"color": colors[color_idx]},
            "steps": [
                {"range": [0, 33], "color": "#e8f5e9"},
                {"range": [33, 66], "color": "#fff3e0"},
                {"range": [66, 100], "color": "#ffebee"},
            ],
            "threshold": {
                "line": {"color": "red", "width": 4},
                "thickness": 0.75,
                "value": 90,
            }
        }
    ))
    fig.update_layout(
        height=350,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font={"size": 14},
    )
    return fig


def create_clause_distribution_pie(df: pd.DataFrame, selected_type: str = None) -> go.Figure:
    """Create pie chart for clause type distribution."""
    if "clause_type" not in df.columns:
        return None
    
    clause_dist = df["clause_type"].value_counts()
    colors = px.colors.qualitative.Set3
    
    fig = go.Figure(data=[go.Pie(
        labels=clause_dist.index,
        values=clause_dist.values,
        marker={"colors": colors},
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    )])
    
    fig.update_layout(
        title="Distribution of Clause Categories",
        height=400,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_risk_distribution_pie(df: pd.DataFrame) -> go.Figure:
    """Create pie chart for risk level distribution."""
    if "risk_level" not in df.columns:
        return None
    
    risk_dist = df["risk_level"].value_counts()
    risk_colors = {"low": "#28a745", "medium": "#ffc107", "high": "#dc3545"}
    colors = [risk_colors.get(str(label).lower(), "#cccccc") for label in risk_dist.index]
    
    fig = go.Figure(data=[go.Pie(
        labels=risk_dist.index,
        values=risk_dist.values,
        marker={"colors": colors},
        hovertemplate="<b>%{label}</b><br>Count: %{value}<br>%{percent}<extra></extra>",
    )])
    
    fig.update_layout(
        title="Risk Level Distribution in Dataset",
        height=400,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_word_frequency_bar(top_terms: pd.Series) -> go.Figure:
    """Create interactive word frequency bar chart."""
    if top_terms.empty:
        return None
    
    df_freq = pd.DataFrame({
        "word": top_terms.index,
        "frequency": top_terms.values
    }).sort_values("frequency", ascending=True)
    
    fig = go.Figure(data=[
        go.Bar(
            y=df_freq["word"],
            x=df_freq["frequency"],
            orientation="h",
            marker={"color": df_freq["frequency"], "colorscale": "Viridis"},
            hovertemplate="<b>%{y}</b><br>Frequency: %{x}<extra></extra>",
        )
    ])
    
    fig.update_layout(
        title="Top Keywords Frequency",
        xaxis_title="Frequency",
        yaxis_title="Word",
        height=350,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="closest",
    )
    fig.update_yaxes(automargin=True)
    return fig


def create_text_metrics_radar(metrics: dict) -> go.Figure:
    """Create radar chart for text metrics."""
    # Normalize metrics for better visualization
    normalized = {
        "Words": min(metrics["Words"] / 500, 1.0) * 100,
        "Sentences": min(metrics["Sentences"] / 10, 1.0) * 100,
        "Avg Words/Sent": min(metrics["Avg Words / Sentence"] / 30, 1.0) * 100,
    }
    
    fig = go.Figure(data=go.Scatterpolar(
        r=list(normalized.values()),
        theta=list(normalized.keys()),
        fill="toself",
        marker={"color": "#0f5f4b"},
        line={"color": "#25745f", "width": 2},
        hovertemplate="<b>%{theta}</b><br>Score: %{r:.0f}%<extra></extra>",
    ))
    
    fig.update_layout(
        polar=dict(radialaxis=dict(visible=True, range=[0, 100])),
        title="Document Structure Profile",
        height=400,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
    )
    return fig


def create_clause_length_distribution(df: pd.DataFrame, current_length: int = None) -> go.Figure:
    """Create histogram of clause lengths in dataset."""
    if "clause_text" not in df.columns:
        return None
    
    lengths = df["clause_text"].str.len()
    
    fig = go.Figure()
    fig.add_trace(go.Histogram(
        x=lengths,
        nbinsx=30,
        name="Dataset",
        marker={"color": "rgba(79, 127, 127, 0.7)"},
        hovertemplate="<b>Length Range</b><br>%{x}<br>Count: %{y}<extra></extra>",
    ))
    
    if current_length:
        fig.add_vline(
            x=current_length,
            line_dash="dash",
            line_color="red",
            annotation_text="Current Document",
            annotation_position="top right",
        )
    
    fig.update_layout(
        title="Clause Length Distribution in Dataset",
        xaxis_title="Character Count",
        yaxis_title="Number of Clauses",
        height=350,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    return fig


def create_risk_by_clause_type(df: pd.DataFrame) -> go.Figure:
    """Create grouped bar chart of risk levels by clause type."""
    if "clause_type" not in df.columns or "risk_level" not in df.columns:
        return None
    
    risk_by_type = df.groupby(["clause_type", "risk_level"]).size().unstack(fill_value=0)
    
    fig = go.Figure()
    risk_colors = {"low": "#28a745", "medium": "#ffc107", "high": "#dc3545"}
    
    for risk in risk_by_type.columns:
        fig.add_trace(go.Bar(
            name=str(risk).capitalize(),
            x=risk_by_type.index,
            y=risk_by_type[risk],
            marker={"color": risk_colors.get(str(risk).lower(), "#cccccc")},
            hovertemplate="<b>%{x}</b><br>" + f"{risk}: " + "%{y}<extra></extra>",
        ))
    
    fig.update_layout(
        title="Risk Levels Across Clause Types",
        xaxis_title="Clause Type",
        yaxis_title="Count",
        barmode="group",
        height=350,
        margin={"l": 0, "r": 0, "t": 40, "b": 0},
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        hovermode="x unified",
    )
    fig.update_xaxes(automargin=True)
    return fig


def inject_custom_css() -> None:
    """Apply a modern visual style for the dashboard."""
    st.markdown(
        """
        <style>
            .stApp {
                background: linear-gradient(180deg, #f5f9ff 0%, #eef6f2 100%);
            }
            .block-container {
                padding-top: 1.2rem;
                max-width: 1100px;
            }
            .hero {
                background: linear-gradient(120deg, #0f5f4b 0%, #25745f 100%);
                padding: 1.2rem 1.4rem;
                border-radius: 14px;
                color: white;
                margin-bottom: 0.8rem;
                box-shadow: 0 8px 28px rgba(15, 95, 75, 0.22);
            }
            .hero h2 {
                margin: 0;
                font-size: 1.6rem;
                letter-spacing: 0.3px;
            }
            .hero p {
                margin: 0.4rem 0 0 0;
                opacity: 0.92;
            }
            div[data-testid="stMetric"] {
                border: 1px solid #dcefe5;
                border-radius: 10px;
                padding: 8px;
                background: #ffffff;
            }
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_analysis_page(df: pd.DataFrame) -> None:
    """Render user-input analysis workflow and input-based visualizations."""
    left_col, right_col = st.columns([1.15, 1], gap="large")

    with left_col:
        st.subheader("Input Document")
        manual_clause = st.text_area("Enter clause manually", height=210, placeholder="Paste any legal clause here...")
        clause_options = ["-- Select clause from dataset --"] + df["clause_text"].tolist()
        selected_clause = st.selectbox("Or choose from dataset", clause_options, index=0)
        uploaded_pdf = st.file_uploader("Or upload PDF", type=["pdf"])
        analyze_clicked = st.button("Analyze Document", type="primary", use_container_width=True)

    with right_col:
        st.subheader("Quick Stats")
        stat1, stat2, stat3 = st.columns(3)
        stat1.metric("Dataset Rows", f"{len(df)}")
        unique_types = df["clause_type"].nunique() if "clause_type" in df.columns else 0
        stat2.metric("Clause Types", f"{unique_types}")
        stat3.metric("Risk Labels", "3")
        with st.expander("Dataset Preview", expanded=False):
            preview_cols = [col for col in ["clause_text", "clause_type", "risk_level"] if col in df.columns]
            st.dataframe(df[preview_cols].head(5), use_container_width=True)

    if not analyze_clicked:
        return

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

    st.success("Document analysis completed.")

    risk_text = str(results.get("risk", ""))
    risk_label = normalize_risk_label(risk_text)
    risk_score = RISK_SCORES.get(risk_label, 0.5)
    metrics = text_metrics(clause_text)
    top_terms = top_term_frequencies(clause_text, top_n=10)

    tabs = st.tabs(["Overview", "Visual Metrics", "Detailed Analysis"])

    with tabs[0]:
        c1, c2, c3 = st.columns(3)
        c1.metric("Clause Type", str(results.get("clause_type", "")))
        c2.metric("Risk", risk_label.capitalize() if risk_label != "unknown" else "Unknown")
        c3.metric("Words", f"{int(metrics['Words'])}")
        st.markdown("### Summary")
        st.write(str(results.get("summary", "")))
        st.markdown("### Translation (Hindi)")
        st.write(str(results.get("translation_hi", "")))
        if results.get("retrieval_used"):
            st.info(
                f"RAG applied: split into {results.get('total_chunks', 0)} chunks and retrieved "
                f"{results.get('retrieved_chunks', 0)} chunks."
            )

    with tabs[1]:
        st.markdown("### Risk Analysis")
        col1, col2 = st.columns(2)

        with col1:
            fig_gauge = create_risk_gauge_chart(risk_label, risk_score)
            st.plotly_chart(fig_gauge, use_container_width=True)

        with col2:
            st.markdown("**Risk Level Interpretation**")
            if risk_label == "low":
                st.success("Low Risk - Standard clause with minimal concerns")
            elif risk_label == "medium":
                st.warning("Medium Risk - Review for potential issues")
            else:
                st.error("High Risk - Requires careful legal review")

            st.markdown("**Confidence Score**")
            st.progress(risk_score, text=f"{risk_score:.2%}")

        st.divider()

        st.markdown("### Document Structure Analysis")
        fig_radar = create_text_metrics_radar(metrics)
        st.plotly_chart(fig_radar, use_container_width=True)

        col_metrics = st.columns(4)
        col_metrics[0].metric("Word Count", f"{int(metrics['Words'])}")
        col_metrics[1].metric("Sentences", f"{int(metrics['Sentences'])}")
        col_metrics[2].metric("Characters", f"{int(metrics['Characters'])}")
        col_metrics[3].metric("Avg Words/Sent", f"{metrics['Avg Words / Sentence']}")

        st.divider()

        st.markdown("### Keyword Analysis")
        if top_terms.empty:
            st.info("Not enough text to extract keyword frequencies.")
        else:
            fig_keywords = create_word_frequency_bar(top_terms)
            st.plotly_chart(fig_keywords, use_container_width=True)

        if results.get("retrieval_used"):
            st.divider()
            st.markdown("### RAG Retrieval Coverage")
            total = int(results.get("total_chunks", 0))
            got = int(results.get("retrieved_chunks", 0))
            coverage_pct = (got / total * 100) if total > 0 else 0

            fig_coverage = go.Figure(go.Indicator(
                mode="gauge+number",
                value=coverage_pct,
                title={"text": "Retrieval Coverage"},
                number={"suffix": "%"},
                gauge={
                    "axis": {"range": [0, 100]},
                    "bar": {"color": "#0f5f4b"},
                    "steps": [
                        {"range": [0, 50], "color": "#e8f5e9"},
                        {"range": [50, 100], "color": "#c8e6c9"},
                    ],
                }
            ))
            fig_coverage.update_layout(height=300, margin={"l": 0, "r": 0, "t": 40, "b": 0})
            st.plotly_chart(fig_coverage, use_container_width=True)
            st.caption(f"Retrieved {got} out of {total} chunks ({coverage_pct:.1f}%)")

    with tabs[2]:
        st.markdown("### Detailed Clause Analysis")
        st.write(str(results.get("detailed_analysis", "")))


def render_dataset_page(df: pd.DataFrame) -> None:
    """Render dataset-wide visualizations on a dedicated page."""
    st.subheader("Dataset Visualizations")

    top_row_1, top_row_2, top_row_3 = st.columns(3)
    top_row_1.metric("Total Clauses", f"{len(df)}")
    top_row_2.metric("Clause Types", f"{df['clause_type'].nunique() if 'clause_type' in df.columns else 0}")
    top_row_3.metric("Risk Categories", f"{df['risk_level'].nunique() if 'risk_level' in df.columns else 0}")

    st.divider()

    col_dist1, col_dist2 = st.columns(2)
    with col_dist1:
        fig_clause = create_clause_distribution_pie(df)
        if fig_clause:
            st.plotly_chart(fig_clause, use_container_width=True)

    with col_dist2:
        fig_risk = create_risk_distribution_pie(df)
        if fig_risk:
            st.plotly_chart(fig_risk, use_container_width=True)

    st.divider()

    st.markdown("### Clause Length Distribution")
    fig_length = create_clause_length_distribution(df)
    if fig_length:
        st.plotly_chart(fig_length, use_container_width=True)

    st.divider()

    st.markdown("### Risk Levels by Clause Type")
    fig_risk_type = create_risk_by_clause_type(df)
    if fig_risk_type:
        st.plotly_chart(fig_risk_type, use_container_width=True)

    with st.expander("Dataset Preview", expanded=False):
        preview_cols = [col for col in ["clause_text", "clause_type", "risk_level"] if col in df.columns]
        st.dataframe(df[preview_cols].head(20), use_container_width=True)


def main() -> None:
    st.set_page_config(page_title="Legal Clause AI Assistant", page_icon="\u2696\ufe0f", layout="wide")
    inject_custom_css()
    st.markdown(
        """
        <div class="hero">
            <h2>Legal Clause AI Assistant</h2>
            <p>Analyze a document on one page, explore dataset trends on another.</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    api_key_input = st.sidebar.text_input("Groq API Key (optional)", type="password")
    if api_key_input.strip():
        os.environ["GROQ_API_KEY"] = api_key_input.strip()
        st.sidebar.success("Using sidebar API key for this session.")
    else:
        st.sidebar.caption("Using GROQ_API_KEY from .env")

    page = st.sidebar.radio("Navigation", ["Analyze Document", "Dataset Insights"])

    try:
        df = load_dataset(DATASET_PATH)
    except Exception as exc:
        st.error(f"Failed to load dataset: {exc}")
        return

    if page == "Analyze Document":
        render_analysis_page(df)
    else:
        render_dataset_page(df)


if __name__ == "__main__":
    main()
