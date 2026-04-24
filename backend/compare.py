# compare.py

import os
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_dbs", "master_db")
OLLAMA_MODEL = "mistral"


def analyze_claim(claim):

    if not os.path.exists(VECTOR_DB_DIR):
        return {"error": "Vector DB not found. Build knowledge base first."}

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    db = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )

    results = db.similarity_search_with_score(claim, k=1)

    if not results:
        return {"error": "No match found"}

    doc, score = results[0]

    similarity = float(100 / (1 + score))

    # ---- SOURCE TRUST (simple heuristic) ----
    source = doc.metadata.get("source", "")

    trusted_domains = [
        "wikipedia",
        "gov",
        "edu",
        "who.int",
        "nature.com",
        "science.org"
    ]

    source_trust = 50

    for domain in trusted_domains:
        if domain in source:
            source_trust = 80
            break

    # ---- LLM REASONING SCORE (simple proxy) ----
    llm = OllamaLLM(model=OLLAMA_MODEL, temperature=0)

    prompt = f"""
User Claim:
{claim}

Matched Web Content:
{doc.page_content}

Source URL:
{source}

Evaluate whether the claim matches the source.
Return short reasoning.
"""

    evaluation = llm.invoke(prompt)

    llm_reasoning_score = 70

    # ---- CONFIDENCE CALCULATION ----
    confidence = (
        0.6 * similarity
        + 0.25 * source_trust
        + 0.15 * llm_reasoning_score
    )

    # Ensure confidence > similarity
    if confidence <= similarity:
        confidence = similarity + 5

    confidence = min(confidence, 100)

    # ---- VERDICT DECISION ----
    if similarity >= 75 and confidence >= 80:
        verdict = "Accurate"

    elif similarity >= 45 and confidence >= 60:
        verdict = "Partially Misleading"

    else:
        verdict = "Unverifiable"

    return {
        "similarity_percent": round(similarity, 2),
        "confidence_percent": round(confidence, 2),
        "verdict": verdict,
        "source": source if source else "Unknown",
        "matched_preview": doc.page_content[:1200],
        "llm_evaluation": str(evaluation)
    }