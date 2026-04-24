# rag_engine.py

import os
import json
import ollama
import requests
from bs4 import BeautifulSoup
from dotenv import load_dotenv

from langchain.schema import Document
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_ollama import OllamaLLM
from tavily import TavilyClient

load_dotenv()

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_DB_DIR = "vector_dbs/master_db"
OLLAMA_MODEL = "mistral"

client = TavilyClient(api_key=os.getenv("TAVILY_API_KEY"))
headers = {"User-Agent": "Mozilla/5.0"}


def extract_keywords(text, top_n=8):
    prompt = f"""
Extract top {top_n} keywords.
Return ONLY JSON list.
Paragraph:
{text}
"""

    response = ollama.chat(
        model="mistral",
        messages=[{"role": "user", "content": prompt}],
        options={"temperature": 0.2}
    )

    try:
        return json.loads(response["message"]["content"])
    except:
        return []
    
def build_vector_db(keywords):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    documents = []

    for keyword in keywords:
        response = client.search(query=keyword, max_results=2)

        for item in response["results"]:
            content = scrape_webpage(item["url"])
            if not content:
                continue

            documents.append(
                Document(
                    page_content=content,
                    metadata={
                        "source": item["url"],
                        "keyword": keyword
                    }
                )
            )

    if not documents:
        return False

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=800,
        chunk_overlap=150
    )

    chunks = splitter.split_documents(documents)

    os.makedirs(VECTOR_DB_DIR, exist_ok=True)

    Chroma.from_documents(
        chunks,
        embeddings,
        persist_directory=VECTOR_DB_DIR
    )

    return True

def analyze_claim(claim):
    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)

    db = Chroma(
        persist_directory=VECTOR_DB_DIR,
        embedding_function=embeddings
    )

    results = db.similarity_search_with_score(claim, k=1)

    if not results:
        return None

    doc, score = results[0]
    similarity = float(100 / (1 + score))

    llm = OllamaLLM(model=OLLAMA_MODEL, temperature=0)

    prompt = f"""
User Claim:
{claim}

Matched Content:
{doc.page_content}

Source:
{doc.metadata.get("source")}

Evaluate trust and give confidence %.
"""

    evaluation = llm.invoke(prompt)

    return {
        "similarity": similarity,
        "source": doc.metadata.get("source"),
        "preview": doc.page_content[:1500],
        "evaluation": evaluation
    }