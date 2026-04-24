from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from create_database import build_vector_db
from compare import analyze_claim

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

class Paragraph(BaseModel):
    paragraph: str

class Claim(BaseModel):
    claim: str

@app.post("/build")
def build(req: Paragraph):
    return build_vector_db(req.paragraph)

@app.post("/analyze")
def analyze(req: Claim):
    return analyze_claim(req.claim)