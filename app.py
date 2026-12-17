"""
News Detector backend.

Run:  uvicorn app:app --reload
UI:   http://127.0.0.1:8000
Docs: http://127.0.0.1:8000/docs

Pipeline:  input (text / PDF / URL / image)  ->  extract text  ->  detect language
           ->  translate to English if needed  ->  classify  ->  truth meter
           ->  optional web search for related coverage
"""
import io
import os
import re
from pathlib import Path
from typing import List, Optional

import joblib
import pytesseract
import requests
from bs4 import BeautifulSoup
from ddgs import DDGS
from deep_translator import GoogleTranslator
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from langdetect import DetectorFactory, LangDetectException, detect
from PIL import Image
from pydantic import BaseModel, Field, HttpUrl
from pypdf import PdfReader

from trust import TRUST_LEVELS, classify_url

DetectorFactory.seed = 0  # make language detection deterministic

MODEL_PATH = Path("models/model.joblib")
MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_TRANSLATE_CHARS = 15_000

# OCR languages (Tesseract codes, joined with "+"), e.g. "eng+hin+ben".
# Each language needs its Tesseract language pack installed.
OCR_LANGS = os.getenv("OCR_LANGS", "eng")
if os.getenv("TESSERACT_CMD"):  # Windows: path to tesseract.exe
    pytesseract.pytesseract.tesseract_cmd = os.environ["TESSERACT_CMD"]

app = FastAPI(title="News Detector API", version="2.0.0")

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


# ----------------------------- schemas -----------------------------

class TextRequest(BaseModel):
    text: str = Field(..., min_length=30, description="Headline and/or article body")


class UrlRequest(BaseModel):
    url: HttpUrl


class Source(BaseModel):
    title: str
    url: str
    snippet: str
    domain: str = ""
    trust_score: int = 45        # 0-100
    trust_level: str = "unknown"  # most_trusted | trusted | unknown | low_trust | least_trusted
    trust_reason: str = ""


class Prediction(BaseModel):
    label: str
    confidence: float
    truth_score: float  # 0-100 meter: how likely the news is true
    verdict: str
    meter: str
    probabilities: dict


class AnalysisResult(Prediction):
    input_type: str
    detected_language: str
    translated: bool
    original_preview: str
    english_preview: str
    searched_web: bool
    sources: List[Source]                 # all results, most trusted first
    most_trusted_sources: List[Source]    # trust_level == most_trusted
    least_trusted_sources: List[Source]   # trust_level == low_trust or least_trusted
    trust_summary: dict                   # count of sources per trust level
    input_source: Optional[Source] = None  # trust rating of the submitted URL (URL input only)


# ----------------------------- scoring -----------------------------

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


# ------------------------- text extraction -------------------------

def extract_from_url(url: str) -> str:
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


def extract_from_pdf(data: bytes) -> str:
    try:
        reader = PdfReader(io.BytesIO(data))
        pages = reader.pages[:MAX_PDF_PAGES]
        text = " ".join((p.extract_text() or "") for p in pages)
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"Could not read PDF: {e}")
    if len(text.strip()) < 30:
        raise HTTPException(
            status_code=422,
            detail="No text found in this PDF (it may be a scan). Export a page as an image and use the Image option.",
        )
    return text


def extract_from_image(data: bytes) -> str:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise HTTPException(status_code=400, detail="That file is not a readable image.")
    try:
        text = pytesseract.image_to_string(img, lang=OCR_LANGS)
    except pytesseract.TesseractNotFoundError:
        raise HTTPException(
            status_code=500,
            detail="Tesseract OCR is not installed. Install it, or set TESSERACT_CMD to its path.",
        )
    except pytesseract.TesseractError as e:
        raise HTTPException(
            status_code=500,
            detail=f"OCR failed (is the language pack for '{OCR_LANGS}' installed?): {e}",
        )
    if len(text.strip()) < 30:
        raise HTTPException(status_code=422, detail="Could not read enough text from the image.")
    return text


async def read_upload(file: Optional[UploadFile]) -> bytes:
    if file is None:
        raise HTTPException(status_code=422, detail="Please choose a file.")
    data = await file.read()
    if len(data) > MAX_UPLOAD_BYTES:
        raise HTTPException(status_code=413, detail="File is too large (max 10 MB).")
    return data


# ---------------------------- translation ----------------------------

def chunk_text(text: str, size: int = 4500) -> List[str]:
    """Split text into pieces under the translator's per-request limit."""
    chunks, cur = [], ""
    for sent in re.split(r"(?<=[.!?\u0964])\s+", text):
        while len(sent) > size:
            if cur:
                chunks.append(cur)
                cur = ""
            chunks.append(sent[:size])
            sent = sent[size:]
        if cur and len(cur) + len(sent) + 1 > size:
            chunks.append(cur)
            cur = sent
        else:
            cur = f"{cur} {sent}".strip()
    if cur:
        chunks.append(cur)
    return [c for c in chunks if c]


def translate_to_english(text: str):
    """Returns (english_text, detected_language_code, was_translated)."""
    try:
        lang = detect(text[:2000])
    except LangDetectException:
        return text, "unknown", False
    if lang == "en":
        return text, lang, False
    try:
        translator = GoogleTranslator(source="auto", target="en")
        parts = [translator.translate(c) for c in chunk_text(text[:MAX_TRANSLATE_CHARS])]
        return " ".join(p for p in parts if p), lang, True
    except Exception as e:
        raise HTTPException(status_code=502, detail=f"Translation failed: {e}")


# ---------------------------- web search ----------------------------

def make_source(title: str, url: str, snippet: str) -> Source:
    return Source(title=title, url=url, snippet=snippet, **classify_url(url))


def web_search(english_text: str, max_results: int = 8) -> List[Source]:
    """Search the web and return results rated for trust, most trusted first."""
    query = re.sub(r"\s+", " ", english_text)[:150].strip() + " fact check"
    try:
        with DDGS() as ddgs:
            results = list(ddgs.text(query, max_results=max_results))
    except Exception:
        return []
    sources = [
        make_source(r.get("title", "")[:200], r.get("href", ""), r.get("body", "")[:240])
        for r in results
        if r.get("href", "").startswith(("http://", "https://"))
    ]
    return sorted(sources, key=lambda s: s.trust_score, reverse=True)


def split_by_trust(sources: List[Source]):
    summary = {level: 0 for level in TRUST_LEVELS}
    for s in sources:
        summary[s.trust_level] += 1
    most = [s for s in sources if s.trust_level == "most_trusted"]
    least = [s for s in sources if s.trust_level in ("low_trust", "least_trusted")]
    return summary, most, least


# ----------------------------- pipeline -----------------------------

def analyze_text(
    raw: str, input_type: str, force_search: bool, source_url: Optional[str] = None
) -> AnalysisResult:
    raw = re.sub(r"\s+", " ", raw).strip()
    if len(raw) < 30:
        raise HTTPException(status_code=422, detail="Need at least 30 characters of text.")

    english, lang, translated = translate_to_english(raw)
    pred = predict_text(english)

    # Search when asked to, or automatically when the model is unsure
    uncertain = 45 <= pred.truth_score < 65
    do_search = force_search or uncertain
    sources = web_search(english) if do_search else []
    summary, most_trusted, least_trusted = split_by_trust(sources)
    input_source = make_source("Submitted URL", source_url, "") if source_url else None

    return AnalysisResult(
        **pred.model_dump(),
        input_type=input_type,
        detected_language=lang,
        translated=translated,
        original_preview=raw[:500],
        english_preview=english[:500],
        searched_web=do_search,
        sources=sources,
        most_trusted_sources=most_trusted,
        least_trusted_sources=least_trusted,
        trust_summary=summary,
        input_source=input_source,
    )


# ----------------------------- routes -----------------------------

@app.get("/", include_in_schema=False)
def index():
    return FileResponse("index.html")


@app.get("/health")
def health():
    return {"status": "ok", "model_loaded": model is not None}


@app.post("/analyze", response_model=AnalysisResult)
async def analyze(
    input_type: str = Form(..., description="text | pdf | url | image"),
    text: Optional[str] = Form(None),
    url: Optional[str] = Form(None),
    file: Optional[UploadFile] = File(None),
    search_web: bool = Form(False),
):
    source_url = None
    if input_type == "text":
        raw = text or ""
    elif input_type == "url":
        if not url or not url.startswith(("http://", "https://")):
            raise HTTPException(status_code=422, detail="Enter a full URL starting with http:// or https://")
        raw = extract_from_url(url)
        source_url = url
    elif input_type == "pdf":
        raw = extract_from_pdf(await read_upload(file))
    elif input_type == "image":
        raw = extract_from_image(await read_upload(file))
    else:
        raise HTTPException(status_code=422, detail="input_type must be text, pdf, url or image.")

    return analyze_text(raw, input_type, search_web, source_url)


# Simple JSON endpoints, kept for API clients
@app.post("/predict", response_model=AnalysisResult)
def predict(req: TextRequest):
    return analyze_text(req.text, "text", False)


@app.post("/predict-url", response_model=AnalysisResult)
def predict_url(req: UrlRequest):
    return analyze_text(extract_from_url(str(req.url)), "url", False, str(req.url))
