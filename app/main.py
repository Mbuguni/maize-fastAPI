import os
import re
import json
from typing import Dict, Optional
import logging

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from google import genai
from fastapi import Request #for expert chatting

app = FastAPI(title="Maize Disease Recommendations API")

API_KEY = os.getenv("API_KEY", "CHANGE_ME")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "CHANGE_ME")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not GEMINI_API_KEY or GEMINI_API_KEY == "CHANGE_ME":
    raise RuntimeError("GEMINI_API_KEY is not set")

client = genai.Client(api_key=GEMINI_API_KEY)

# logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# last raw response for debugging
LAST_GEMINI_RAW: Optional[str] = None

# ─────────────────────────────────────────────
# FALLBACK RESPONSES
# ─────────────────────────────────────────────
FALLBACK_RESPONSES = {
    "maize lethal necrosis": {
        "title": "Ugonjwa wa Necrosis Hatari ya Mahindi (MLN)",
        "summary": (
            "MLN ni ugonjwa hatari sana unaosababishwa na mchanganyiko wa virusi viwili: "
            "Maize Chlorotic Mottle Virus (MCMV) na Sugarcane Mosaic Virus (SCMV). "
            "Ugonjwa huu unaweza kuangamiza shamba lote haraka sana na hauna tiba baada ya kuenea."
        ),
        "severity": "Juu",
        "tips": [
            "Ng'oa na teketeza (choma) mimea yote iliyoathirika mara moja bila kuchelewa.",
            "Dhibiti wadudu wahusika hasa vidukari (aphids) kwa dawa kama Imidacloprid.",
            "Tumia mbegu safi zilizoidhinishwa na zisizo na virusi vya MLN.",
            "Epuka kulima mahindi karibu na mashamba yaliyoathirika na utekeleze mzunguko wa mazao.",
            "Hakikisha zana za kilimo zinasafishwa vizuri kabla ya kutumia shambani."
        ]
    },
    "maize streak virus": {
        "title": "Ugonjwa wa Mistari ya Mahindi (MSV)",
        "summary": (
            "MSV ni ugonjwa unaosababishwa na virusi vya Maize Streak Virus unaoenezwa na "
            "wadudu wadogo wanaoitwa leafhoppers. Dalili kuu ni mistari ya njano kwenye majani "
            "ambayo hupunguza uwezo wa mmea kufanya usanisinuru na kupunguza mavuno kwa kiasi kikubwa."
        ),
        "severity": "Wastani",
        "tips": [
            "Dhibiti wadudu leafhoppers kwa dawa za wadudu kama Cypermethrin au Lambda-cyhalothrin.",
            "Panda aina za mahindi zinazostahimili MSV kama SEEDCO SC403 au DK8031.",
            "Panda mapema mwanzoni mwa msimu wa mvua ili kupunguza hatari ya kushambuliwa.",
            "Ondoa na teketeza mimea iliyoathirika vibaya ili kuzuia kuenea kwa virusi.",
            "Weka shamba safi kwa kuondoa magugu yanayoweza kuficha wadudu wahusika."
        ]
    },
    "gray leaf spot": {
        "title": "Ugonjwa wa Madoa ya Kijivu (GLS)",
        "summary": (
            "Gray Leaf Spot ni ugonjwa wa ukungu unaosababishwa na Cercospora zeae-maydis. "
            "Huonekana kama madoa ya kijivu au kahawia kwenye majani yanayoenea haraka "
            "katika hali ya unyevu na joto. Unaweza kupunguza mavuno kati ya 20% hadi 50%."
        ),
        "severity": "Wastani",
        "tips": [
            "Tumia dawa za ukungu (fungicide) kama Mancozeb au Propiconazole mapema iwezekanavyo.",
            "Panda aina za mahindi zinazostahimili GLS kama H614D au DKC8033.",
            "Tekeleza mzunguko wa mazao — usipande mahindi shamba moja mara mbili mfululizo.",
            "Epuka umwagiliaji wa juu (overhead irrigation) ambao huongeza unyevu kwenye majani.",
            "Baada ya mavuno, lima mabaki ya mimea ardhini ili kupunguza vyanzo vya ugonjwa."
        ]
    },
    "healthy": {
        "title": "Mahindi Yenye Afya Nzuri",
        "summary": (
            "Mmea wako wa mahindi unaonekana kuwa na afya nzuri. "
            "Hakuna dalili za ugonjwa zilizogunduliwa. "
            "Endelea na utunzaji mzuri ili kuhakikisha mavuno bora."
        ),
        "severity": "Chini",
        "tips": [
            "Endelea kumwagilia mara kwa mara kulingana na mahitaji ya mmea.",
            "Weka mbolea ipasavyo — tumia NPK wakati wa kupanda na urea baadaye.",
            "Angalia dalili za ugonjwa au wadudu kila wiki ili kugundua mapema.",
            "Dhibiti magugu shambani ili kupunguza ushindani wa virutubisho.",
            "Hakikisha mifereji ya maji inafanya kazi vizuri ili kuzuia maji kusimama."
        ]
    }
}


def get_fallback(label: str) -> dict:
    label_lower = label.lower().strip()
    if label_lower in FALLBACK_RESPONSES:
        return FALLBACK_RESPONSES[label_lower]
    if "necrosis" in label_lower or "mln" in label_lower:
        return FALLBACK_RESPONSES["maize lethal necrosis"]
    if "streak" in label_lower or "msv" in label_lower:
        return FALLBACK_RESPONSES["maize streak virus"]
    if "gray" in label_lower or "grey" in label_lower or "gls" in label_lower:
        return FALLBACK_RESPONSES["gray leaf spot"]
    if "healthy" in label_lower:
        return FALLBACK_RESPONSES["healthy"]
    return FALLBACK_RESPONSES["healthy"]


def clean_response(text: str) -> str:
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    return text.strip()


def extract_json(text: str) -> dict:
    # Try full parse
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    # Try extracting JSON block
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("No JSON object found in Gemini response")
    return json.loads(match.group(0))


def call_gemini(payload) -> dict:
    global LAST_GEMINI_RAW
    
    prompt = f"""
You are an agricultural expert assistant for East African farmers.
A maize leaf image was analyzed by a TFLite model.

Prediction:
- Disease: {payload.label}
- Confidence: {payload.confidence:.1%}
- All scores: {payload.scores}

Respond in Swahili. Return ONLY a raw JSON object with NO markdown,
NO code fences, NO extra text before or after.

Use exactly these keys:
{{
  "title": "short disease title in Swahili",
  "summary": "2-3 sentence summary of the disease in Swahili",
  "severity": "Chini / Wastani / Juu",
  "tips": [
    "tip 1 in Swahili",
    "tip 2 in Swahili",
    "tip 3 in Swahili",
    "tip 4 in Swahili",
    "tip 5 in Swahili"
  ]
}}
"""
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        # Try common response shapes from the GenAI SDK
        text = None
        if hasattr(response, "text") and response.text:
            text = response.text
        else:
            # Try nested output/content structure
            try:
                out = getattr(response, "output", None)
                if out:
                    # handle list-like output
                    if isinstance(out, (list, tuple)) and len(out) > 0:
                        first = out[0]
                        c = getattr(first, "content", None)
                        if c and isinstance(c, (list, tuple)) and len(c) > 0:
                            text = getattr(c[0], "text", None) or str(c[0])
                        else:
                            text = str(first)
                    else:
                        text = str(out)
            except Exception:
                text = None

        if not text:
            # Fallback to stringifying the whole response
            text = str(response)

        # store raw text for debugging
        LAST_GEMINI_RAW = text

        logger.info("Gemini raw response: %s", text)
        text = clean_response(text)
        return extract_json(text)
    except Exception as e:
        logger.exception("Gemini call failed")
        # try to capture response string if available
        try:
            LAST_GEMINI_RAW = str(response)
        except Exception:
            pass
        raise

class RecommendationRequest(BaseModel):
    label: str = Field(..., min_length=1)
    confidence: float = Field(..., ge=0.0, le=1.0)
    scores: Dict[str, float]
    image_name: Optional[str] = None


@app.post("/recommendations")
def recommendations(payload: RecommendationRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    last_exc = None
    try:
        parsed = call_gemini(payload)
        return {
            "label": payload.label,
            "confidence": payload.confidence,
            "image_name": payload.image_name,
            "recommendations": parsed,
            "source": "gemini"
        }
    except Exception as e:
        logger.exception("First Gemini attempt failed")
        last_exc = e
        # retry once
        try:
            parsed = call_gemini(payload)
            return {
                "label": payload.label,
                "confidence": payload.confidence,
                "image_name": payload.image_name,
                "recommendations": parsed,
                "source": "gemini"
            }
        except Exception as e2:
            logger.exception("Second Gemini attempt failed")
            last_exc = e2
            fallback = get_fallback(payload.label)
            # include error message for local debugging
            return {
                "label": payload.label,
                "confidence": payload.confidence,
                "image_name": payload.image_name,
                "recommendations": fallback,
                "source": "fallback",
                "gemini_error": str(last_exc)
            }


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}

from fastapi import Request

class ChatRequest(BaseModel):
    message: str
    history: Optional[list] = None  # List of {"role":"...", "content":"..."}
    scan_context: Optional[dict] = None

@app.post("/chat")
def chat(
    payload: ChatRequest,
    x_api_key: str = Header(None),
):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    # Compose a prompt for Gemini using the user's message, chat history, scan_context
    prompt = "You are an expert agricultural chat assistant. "
    if payload.scan_context:
        prompt += f"\nRelevant scan info: {payload.scan_context}\n"
    if payload.history:
        for turn in payload.history[-10:]:
            prompt += f"\n{turn['role'].capitalize()}: {turn['content']}"
    prompt += f"\nExpert: {payload.message}\nAssistant (reply only in Swahili):"

    # Call Gemini
    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        # (Extract 'text' or use same cleaning as in recommendations)
        if hasattr(response, "text") and response.text:
            reply = response.text.strip()
        else:
            reply = str(response)
        return {"reply": reply}
    except Exception as e:
        logger.exception("Gemini chat call failed")
        return {"reply": "Samahani, kuna shida kwenye kupata majibu ya AI sasa hivi."}