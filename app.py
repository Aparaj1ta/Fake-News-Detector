"""
FastAPI backend for the news detector.

Run:  uvicorn app:app --reload
Docs: http://127.0.0.1:8000/docs
"""
import re
from pathlib import Path

import joblib
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, HttpUrl

MODEL_PATH = Path("models/model.joblib")

app = FastAPI(title="News Detector API", version="1.0.0")

# Allow a frontend (React, plain HTML, etc.) to call this API during development
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

model = None


@app.on_event("startup")
def load_model():
    global model
    if not MODEL_PATH.exists():
        raise RuntimeError("Model not found. Run `python train.py` first.")
    model = joblib.load(MODEL_PATH)


class TextRequest(BaseModel):
    text: str = Field(..., min_length=30, description="Headline and/or article body")


class UrlRequest(BaseModel):
    url: HttpUrl


class Prediction(BaseModel):
    label: str
    confidence: float
    truth_score: float  # 0-100 meter: how likely the news is true
    verdict: str        # human-readable band for the score
    meter: str          # text gauge, e.g. [########------] 62%
    probabilities: dict


def verdict_for(score: float) -> str:
    if score >= 85:
        return "Very likely true"
    if score >= 65:
        return "Probably true"
    if score >= 45:
        return "Uncertain - verify with other sources"
    if score >= 25:
        return "Probably false"
    return "Very likely false"


def make_meter(score: float, width: int = 20) -> str:
    filled = round(score / 100 * width)
    return f"[{'#' * filled}{'-' * (width - filled)}] {score:.0f}%"


def clean(text: str) -> str:
    text = re.sub(r"http\S+", " ", text)
    return re.sub(r"\s+", " ", text).strip().lower()


def predict_text(text: str) -> Prediction:
    proba = model.predict_proba([clean(text)])[0]  # classes: [0=fake, 1=real]
    fake_p, real_p = float(proba[0]), float(proba[1])
    label = "real" if real_p >= fake_p else "fake"
    truth_score = round(real_p * 100, 1)
    return Prediction(
        label=label,
        confidence=round(max(fake_p, real_p), 4),
        truth_score=truth_score,
        verdict=verdict_for(truth_score),
        meter=make_meter(truth_score),
        probabilities={"fake": round(fake_p, 4), "real": round(real_p, 4)},
    )


def extract_article(url: str) -> str:
    try:
        resp = requests.get(url, timeout=10, headers={"User-Agent": "Mozilla/5.0 (NewsDetector)"})
        resp.raise_for_status()
    except requests.RequestException as e:
        raise HTTPException(status_code=400, detail=f"Could not fetch URL: {e}")

    soup = BeautifulSoup(resp.text, "html.parser")
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()
    title = soup.title.get_text(strip=True) if soup.title else ""
    paragraphs = [p.get_text(" ", strip=True) for p in soup.find_all("p")]
    text = f"{title}. " + " ".join(paragraphs)
    if len(text) < 100:
        raise HTTPException(status_code=422, detail="Not enough article text found at that URL.")
    return text


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/predict", response_model=Prediction)
def predict(req: TextRequest):
    return predict_text(req.text)


@app.post("/predict-url", response_model=Prediction)
def predict_url(req: UrlRequest):
    return predict_text(extract_article(str(req.url)))
