"""
LangChain tools for clause analysis.
"""

from langchain.tools import tool

from config import call_groq

ALLOWED_CATEGORIES = [
    "Termination",
    "Confidentiality",
    "Payment",
    "Liability",
    "Arbitration",
]


CLASSIFICATION_SYSTEM_PROMPT = (
    "You are a legal clause classifier. "
    "Allowed output categories are exactly: "
    "Termination, Confidentiality, Payment, Liability, Arbitration. "
    "Return ONLY one category from this list."
)

SUMMARY_SYSTEM_PROMPT = (
    "You are a legal clause summarizer. "
    "Return a detailed summary in exactly 6-7 short lines. "
    "Each line should cover one key aspect: purpose, obligations, rights, conditions, timeline/payment/termination impact, risks, and practical implication. "
    "Use plain language and do not add a heading."
)

RISK_SYSTEM_PROMPT = (
    "You are a legal risk analyst. Return risk level and reason. "
    "Use format exactly: <Low/Medium/High> - <short reason>."
)

TRANSLATION_SYSTEM_PROMPT = (
    "You are a translator. Translate legal text into clear Hindi."
)

DETAILED_ANALYSIS_SYSTEM_PROMPT = (
    "You are a legal contract analyst. Provide a detailed but concise clause analysis. "
    "Output must contain exactly these headings:\n"
    "1) Key Obligations\n"
    "2) Rights & Restrictions\n"
    "3) Risk Triggers\n"
    "4) Missing Safeguards\n"
    "5) Negotiation Suggestions\n"
    "Keep each heading to 2-4 bullet points."
)


@tool("classify_tool")
def classify_tool(context: str) -> str:
    """
    Classify clause into one of:
    Termination, Confidentiality, Payment, Liability, Arbitration.
    """
    prompt = (
        "Classify this legal clause using only the provided retrieved context.\n\n"
        f"Context:\n{context}"
    )
    raw = call_groq(
        prompt=prompt,
        system_prompt=CLASSIFICATION_SYSTEM_PROMPT,
        temperature=0.0,
        max_tokens=30,
    )
    normalized = raw.strip().splitlines()[0]
    for category in ALLOWED_CATEGORIES:
        if category.lower() in normalized.lower():
            return category
    return normalized


@tool("summarize_tool")
def summarize_tool(context: str) -> str:
    """Generate a detailed 6-7 line summary for a clause."""
    prompt = (
        "Summarize this legal clause in exactly 6-7 lines using only the provided context.\n"
        "Keep each line concise and specific.\n\n"
        f"Context:\n{context}"
    )
    return call_groq(
        prompt=prompt,
        system_prompt=SUMMARY_SYSTEM_PROMPT,
        temperature=0.2,
        max_tokens=220,
    )


@tool("risk_analysis_tool")
def risk_analysis_tool(context: str) -> str:
    """Return Low/Medium/High risk with short reason."""
    prompt = (
        "Analyze risk level for this legal clause.\n"
        "Return exactly: <Low/Medium/High> - <reason>.\n\n"
        f"Context:\n{context}"
    )
    return call_groq(
        prompt=prompt,
        system_prompt=RISK_SYSTEM_PROMPT,
        temperature=0.1,
        max_tokens=100,
    )


@tool("translate_tool")
def translate_tool(context: str) -> str:
    """Translate clause to Hindi."""
    prompt = (
        "Translate the following legal clause context into Hindi.\n\n"
        f"Context:\n{context}"
    )
    return call_groq(
        prompt=prompt,
        system_prompt=TRANSLATION_SYSTEM_PROMPT,
        temperature=0.2,
        max_tokens=300,
    )


@tool("detailed_analysis_tool")
def detailed_analysis_tool(context: str) -> str:
    """Generate structured detailed legal analysis of a clause."""
    prompt = (
        "Analyze the following user-provided legal clause in detail.\n"
        "Keep the response structured and practical. Use only the retrieved context.\n\n"
        f"Context:\n{context}"
    )
    return call_groq(
        prompt=prompt,
        system_prompt=DETAILED_ANALYSIS_SYSTEM_PROMPT,
        temperature=0.2,
        max_tokens=600,
    )
