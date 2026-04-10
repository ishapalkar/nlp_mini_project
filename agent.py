"""
LangChain-compatible orchestration for clause analysis workflow.

This module keeps the required workflow order:
classify -> summarize -> risk -> translate.
"""

from typing import Any, Dict

from rag_pipeline import build_retrieved_context
from tools import (
    classify_tool,
    summarize_tool,
    risk_analysis_tool,
    translate_tool,
    detailed_analysis_tool,
)


def run_clause_workflow(clause_text: str, use_retrieval: bool = False) -> Dict[str, Any]:
    """
    Run the agentic workflow in strict order using LangChain tools.
    """
    text = clause_text.strip()
    if not text:
        raise ValueError("Clause text is empty.")

    analysis_input = text
    total_chunks = 0
    retrieved_chunks = 0

    # For long PDF documents, send only retrieved context to LLM tools.
    if use_retrieval:
        context, total_chunks, retrieved_chunks = build_retrieved_context(text, k=3)
        if context:
            analysis_input = context

    # Execute tools in the required sequence.
    clause_type = classify_tool.invoke(analysis_input).strip()
    summary = summarize_tool.invoke(analysis_input).strip()
    risk = risk_analysis_tool.invoke(analysis_input).strip()
    translation_hi = translate_tool.invoke(analysis_input).strip()
    detailed_analysis = detailed_analysis_tool.invoke(analysis_input).strip()

    return {
        "clause_type": clause_type,
        "summary": summary,
        "risk": risk,
        "translation_hi": translation_hi,
        "detailed_analysis": detailed_analysis,
        "retrieval_used": use_retrieval,
        "total_chunks": total_chunks,
        "retrieved_chunks": retrieved_chunks,
        "agent_final": "Workflow completed",
    }
