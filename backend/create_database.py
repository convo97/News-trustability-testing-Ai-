# create_database.py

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
from tavily import TavilyClient


# =============================
# CONFIG
# =============================

EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
VECTOR_DB_DIR = os.path.join(BASE_DIR, "vector_dbs", "master_db")

load_dotenv()
api_key = os.getenv("TAVILY_API_KEY")
client = TavilyClient(api_key=api_key)

headers = {"User-Agent": "Mozilla/5.0"}


# =============================
# KEYWORD EXTRACTION
# =============================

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


# =============================
# SCRAPER
# =============================

def scrape_webpage(url):
    try:
        response = requests.get(url, headers=headers, timeout=10)
        soup = BeautifulSoup(response.text, "html.parser")

        for tag in soup(["script", "style"]):
            tag.extract()

        return soup.get_text(separator=" ", strip=True)[:5000]

    except:
        return None


# =============================
# BUILD VECTOR DATABASE
# =============================

def build_vector_db(paragraph):

    keywords = extract_keywords(paragraph)

    if not keywords:
        return {"status": "failed", "keywords": []}

    embeddings = HuggingFaceEmbeddings(model_name=EMBED_MODEL)
    documents = []

    for keyword in keywords:

        response = client.search(query=keyword, max_results=3)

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
        return {"status": "failed", "keywords": keywords}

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

    return {
        "status": "success",
        "keywords": keywords,
        "documents_collected": len(documents),
        "chunks_created": len(chunks)
    }