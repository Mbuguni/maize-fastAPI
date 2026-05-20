import os
import re
import json
from typing import Dict, Optional
import logging

from fastapi import FastAPI, Header, HTTPException
from pydantic import BaseModel, Field
from google import genai
from fastapi import Request

app = FastAPI(title="Maize Disease Recommendations API")

API_KEY = os.getenv("API_KEY", "CHANGE_ME")
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY", "CHANGE_ME")
MODEL_NAME = os.getenv("GEMINI_MODEL", "gemini-2.5-flash")

if not GEMINI_API_KEY or GEMINI_API_KEY == "CHANGE_ME":
    raise RuntimeError("GEMINI_API_KEY is not set")

client = genai.Client(api_key=GEMINI_API_KEY)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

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
    },

    # ─────────────────────────────────────────────
    # NON-MAIZE FALLBACK
    # ─────────────────────────────────────────────
    "not_maize": {
        "title": "Mmea Huu Si Mahindi",
        "summary": (
            "Picha uliyopiga haikutambuliwa kama jani la mahindi. "
            "Mfumo huu umeboreshwa kwa ajili ya kugundua magonjwa ya mahindi pekee. "
            "Tafadhali piga picha ya jani la mahindi ili upate matokeo sahihi."
        ),
        "severity": "Haijulikani",
        "tips": [
            "Hakikisha unapiga picha ya jani la mahindi, si mmea mwingine.",
            "Piga picha karibu zaidi ili mfumo uweze kutambua vizuri.",
            "Hakikisha mwanga wa kutosha wakati wa kupiga picha.",
            "Jani liwe wazi na lisifunikwe na vitu vingine.",
            "Kama una wasiwasi kuhusu mmea mwingine, wasiliana na mtaalamu wa kilimo."
        ]
    }
}


def get_fallback(label: str) -> dict:
    label_lower = label.lower().strip()

    # Known maize diseases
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

    # Non-maize / unknown label
    return FALLBACK_RESPONSES["not_maize"]


def clean_response(text: str) -> str:
    text = re.sub(r"```json\s*", "", text)
    text = re.sub(r"```\s*", "", text)
    return text.strip()


def extract_json(text: str) -> dict:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"\{.*\}", text, flags=re.S)
    if not match:
        raise ValueError("No JSON object found in Gemini response")
    return json.loads(match.group(0))


def detect_language(text: str) -> str:
    """
    Simple language detector — checks for common Swahili words.
    Returns 'sw' for Swahili, 'en' for English.
    """
    swahili_markers = [
        "je", "ni", "na", "ya", "wa", "kwa", "una", "ina",
        "ugonjwa", "shamba", "mahindi", "tafadhali", "jinsi",
        "nini", "vipi", "hatua", "dawa", "mbegu", "mkulima",
        "mazao", "msimu", "saidia", "naweza", "wewe", "mimi"
    ]
    words = text.lower().split()
    hits = sum(1 for w in words if w in swahili_markers)
    # If 2+ Swahili marker words found, treat as Swahili
    return "sw" if hits >= 2 else "en"


def call_gemini(payload) -> dict:
    global LAST_GEMINI_RAW

    prompt = f"""
You are an agricultural expert assistant for East African farmers.
A maize leaf image was analyzed by a TFLite model.

Prediction:
- Disease: {payload.label}
- Confidence: {payload.confidence:.1%}
- All scores: {payload.scores}

IMPORTANT RULES:
- If the label suggests the image is NOT a maize leaf (e.g. unknown plant, 
  wrong crop, unclear image), set severity to "Haijulikani" and instruct 
  the farmer to retake the photo with a maize leaf.
- Always respond in Swahili.
- Return ONLY a raw JSON object with NO markdown, NO code fences, 
  NO extra text before or after.

Use exactly these keys:
{{
  "title": "short disease title in Swahili",
  "summary": "2-3 sentence summary in Swahili",
  "severity": "Chini / Wastani / Juu / Haijulikani",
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
        text = None
        if hasattr(response, "text") and response.text:
            text = response.text
        else:
            try:
                out = getattr(response, "output", None)
                if out:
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
            text = str(response)

        LAST_GEMINI_RAW = text
        logger.info("Gemini raw response: %s", text)
        text = clean_response(text)
        return extract_json(text)

    except Exception as e:
        logger.exception("Gemini call failed")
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
            return {
                "label": payload.label,
                "confidence": payload.confidence,
                "image_name": payload.image_name,
                "recommendations": fallback,
                "source": "fallback",
                "gemini_error": str(last_exc)
            }


# ─────────────────────────────────────────────
# CHAT ENDPOINT
# Rule: Swahili in → Swahili out
#       English in → English out
# ─────────────────────────────────────────────

class ChatRequest(BaseModel):
    message: str
    history: Optional[list] = None
    scan_context: Optional[dict] = None


@app.post("/chat")
def chat(payload: ChatRequest, x_api_key: str = Header(None)):
    if x_api_key != API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API key")

    # Detect language from the message
    lang = detect_language(payload.message)
    
    if lang == "sw":
        language_instruction = (
            "The expert is writing in Swahili. "
            "You MUST reply in Swahili only. Do not use any English."
        )
    else:
        language_instruction = (
            "The expert is writing in English. "
            "You MUST reply in English only. Do not use any Swahili."
        )

    # Build prompt
    prompt = (
        "You are an expert agricultural assistant specializing in "
        "East African maize farming and plant diseases.\n"
        f"{language_instruction}\n"
    )

    # Inject scan context if provided
    if payload.scan_context:
        prompt += f"\nRelevant scan info: {payload.scan_context}\n"

    # Inject last 10 turns of history
    if payload.history:
        prompt += "\nConversation history:\n"
        for turn in payload.history[-10:]:
            role = turn.get("role", "user").capitalize()
            content = turn.get("content", "")
            prompt += f"{role}: {content}\n"

    prompt += f"\nExpert: {payload.message}\nAssistant:"

    try:
        response = client.models.generate_content(
            model=MODEL_NAME,
            contents=prompt,
        )
        if hasattr(response, "text") and response.text:
            reply = response.text.strip()
        else:
            reply = str(response)

        return {
            "reply": reply,
            "detected_language": lang   # useful for Flutter to know
        }

    except Exception as e:
        logger.exception("Gemini chat call failed")
        if lang == "sw":
            error_msg = "Samahani, kuna shida kwenye kupata majibu ya AI sasa hivi."
        else:
            error_msg = "Sorry, there was a problem getting an AI response right now."
        return {
            "reply": error_msg,
            "detected_language": lang
        }


@app.get("/health")
def health():
    return {"status": "ok", "model": MODEL_NAME}