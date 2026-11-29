import os
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel

app = FastAPI(
    title="Shop Khata & Voice Stock Assistant",
    description="Dynamic credit and payment ledger, button-triggered voice-to-text stock notes, and instant stock Q&A for small shops.",
    version="0.2.0",
)


class PurchaseItem(BaseModel):
    item_name: str
    quantity: float = 1.0
    unit_price: float


class CreditRecordRequest(BaseModel):
    customer_name: str
    phone: Optional[str] = ""
    items: List[PurchaseItem] = []
    amount_paid: float = 0.0
    notes: Optional[str] = ""


class VoiceRecordRequest(BaseModel):
    transcript: str
    language: str = "te-IN"
    provider: str = "openai"
    recorded_via_button: bool = True
    title: Optional[str] = ""


class StockQuestionRequest(BaseModel):
    question: str
    language: str = "te-IN"
    provider: str = "openai"


class LedgerEntry(BaseModel):
    entry_id: str
    timestamp: str
    items_summary: str
    purchase_total: float
    paid_amount: float
    balance_after: float
    notes: str


class CustomerProfile(BaseModel):
    customer_id: str
    customer_name: str
    phone: str
    total_purchased: float
    total_paid: float
    balance_due: float
    entries: List[LedgerEntry]


class SavedStockNote(BaseModel):
    record_id: str
    timestamp: str
    title: str
    transcript: str
    language: str
    provider: str
    key_status: str
    recorded_via_button: bool


CUSTOMERS_DATA: Dict[str, CustomerProfile] = {}
STOCK_NOTES_DATA: List[SavedStockNote] = []


def check_api_key_status(provider: str) -> str:
    selected = (provider or "").strip().lower()
    if selected == "google":
        key_val = os.getenv("GOOGLE_API_KEY", "").strip()
        return "configured" if key_val else "key not set"
    key_val = os.getenv("OPENAI_API_KEY", "").strip()
    return "configured" if key_val else "key not set"


def build_localized_answer(
    language: str,
    found_status: Optional[bool],
    en_text: str,
    te_text: str,
    hi_text: str,
) -> str:
    lang = (language or "te-IN").strip().lower()
    if lang.startswith("hi"):
        if found_status is True:
            return f"हाँ, उपलब्ध है। {hi_text}"
        if found_status is False:
            return f"नहीं, सेव किए गए रिकॉर्ड में नहीं मिला। {hi_text}"
        return hi_text
    if lang.startswith("en"):
        if found_status is True:
            return f"Yes, available. {en_text}"
        if found_status is False:
            return f"No, not found in saved records. {en_text}"
        return en_text
    # Telugu (te-IN) default
    if found_status is True:
        return f"అవును, ఉంది. {te_text}"
    if found_status is False:
        return f"లేదు, సేవ్ చేసిన రికార్డ్స్‌లో కనిపించలేదు. {te_text}"
    return te_text


def extract_search_keywords(question: str) -> List[str]:
    filler_words = {
        "is", "there", "any", "do", "we", "have", "in", "stock", "left", "available",
        "the", "of", "for", "a", "an", "what", "how", "much", "undha", "unda", "unnaya",
        "undo", "undhi", "entha", "migilindi", "ఉందా", "ఉన్నాయా", "ఉంది", "ఎంత",
        "మిగిలింది", "స్టాక్", "గురించి", "చెప్పు", "అసలు", "है", "क्या", "स्टॉक",
        "बचा", "है", "उपलब्ध", "बताओ",
    }
    words = re.findall(r"[\w\u0c00-\u0c7f\u0900-\u097f]+", (question or "").lower())
    return [w for w in words if len(w) > 1 and w not in filler_words]


def answer_stock_query(question: str, language: str) -> Dict[str, Any]:
    clean_q = (question or "").strip()
    if not clean_q:
        msg = build_localized_answer(
            language,
            None,
            "Please enter a question about your stock or saved records.",
            "దయచేసి స్టాక్ లేదా సేవ్ చేసిన రికార్డ్ గురించి ప్రశ్న అడగండి.",
            "कृपया स्टॉक या सेव किए गए रिकॉर्ड के बारे में प्रश्न पूछें।",
        )
        return {"found": None, "answer": msg, "matches": []}

    keywords = extract_search_keywords(clean_q)
    matches: List[Dict[str, str]] = []

    for note in STOCK_NOTES_DATA:
        combined = f"{note.title} {note.transcript}".lower()
        if any(kw in combined for kw in keywords):
            matches.append(
                {
                    "source": "saved_voice_record",
                    "record_id": note.record_id,
                    "detail": note.transcript,
                    "timestamp": note.timestamp,
                }
            )

    for cust in CUSTOMERS_DATA.values():
        for entry in cust.entries:
            combined = f"{cust.customer_name} {entry.items_summary} {entry.notes}".lower()
            if any(kw in combined for kw in keywords):
                matches.append(
                    {
                        "source": "customer_ledger",
                        "customer_name": cust.customer_name,
                        "detail": entry.items_summary,
                        "timestamp": entry.timestamp,
                    }
                )

    if not STOCK_NOTES_DATA and not CUSTOMERS_DATA:
        msg = build_localized_answer(
            language,
            False,
            "No records have been saved yet.",
            "ఇంకా ఎలాంటి రికార్డ్స్ సేవ్ చేయలేదు.",
            "अभी तक कोई रिकॉर्ड सेव नहीं किया गया है।",
        )
        return {"found": False, "answer": msg, "matches": []}

    if matches:
        top_summary = " | ".join(m["detail"] for m in matches[:3])
        msg = build_localized_answer(
            language,
            True,
            f"Found in saved records: {top_summary}",
            f"సేవ్ చేసిన రికార్డ్‌లో వివరం: {top_summary}",
            f"सेव किए गए रिकॉर्ड में विवरण: {top_summary}",
        )
        return {"found": True, "answer": msg, "matches": matches}

    msg = build_localized_answer(
        language,
        False,
        f"No matching record found for '{clean_q}'.",
        f"'{clean_q}' కి సంబంధించిన రికార్డ్ ఏదీ దొరకలేదు.",
        f"'{clean_q}' से जुड़ा कोई रिकॉर्ड नहीं मिला।",
    )
    return {"found": False, "answer": msg, "matches": []}


@app.get("/health")
def health_check() -> Dict[str, Any]:
    return {
        "status": "ok",
        "app": "Shop Khata & Voice Stock Assistant",
        "openai_key_status": check_api_key_status("openai"),
        "google_key_status": check_api_key_status("google"),
        "customers_count": len(CUSTOMERS_DATA),
        "voice_records_count": len(STOCK_NOTES_DATA),
    }


@app.get("/api/customers")
def get_customers() -> Dict[str, Any]:
    ordered = sorted(CUSTOMERS_DATA.values(), key=lambda c: c.customer_name.lower())
    total_due = round(sum(c.balance_due for c in ordered), 2)
    return {
        "customers": ordered,
        "count": len(ordered),
        "total_balance_due": total_due,
    }


@app.post("/api/customers/save", response_model=CustomerProfile, status_code=201)
def save_customer_credit(payload: CreditRecordRequest) -> CustomerProfile:
    clean_name = " ".join((payload.customer_name or "").strip().split())
    if not clean_name:
        raise HTTPException(status_code=400, detail="Customer name is required.")

    slug = re.sub(r"[^a-z0-9]+", "-", clean_name.lower()).strip("-")
    if not slug:
        slug = f"customer-{uuid.uuid4().hex[:6]}"
    customer_id = f"cust-{slug}"

    purchase_total = 0.0
    item_parts: List[str] = []

    for item in payload.items:
        item_title = " ".join((item.item_name or "").strip().split())
        if not item_title:
            continue
        qty = max(0.01, float(item.quantity))
        unit_price = max(0.0, float(item.unit_price))
        line_total = round(qty * unit_price, 2)
        purchase_total = round(purchase_total + line_total, 2)
        item_parts.append(f"{item_title} ({qty} x {unit_price} = {line_total})")

    paid_now = max(0.0, round(float(payload.amount_paid), 2))
    note_text = (payload.notes or "").strip()

    if purchase_total == 0.0 and paid_now == 0.0 and not note_text:
        raise HTTPException(status_code=400, detail="Enter item details, amount paid, or note.")

    prev_profile = CUSTOMERS_DATA.get(customer_id)
    prev_purchased = prev_profile.total_purchased if prev_profile else 0.0
    prev_paid = prev_profile.total_paid if prev_profile else 0.0
    prev_entries = list(prev_profile.entries) if prev_profile else []

    new_total_purchased = round(prev_purchased + purchase_total, 2)
    new_total_paid = round(prev_paid + paid_now, 2)
    new_balance_due = round(max(0.0, new_total_purchased - new_total_paid), 2)

    new_entry = LedgerEntry(
        entry_id=f"ent-{uuid.uuid4().hex[:8]}",
        timestamp=datetime.utcnow().isoformat() + "Z",
        items_summary=", ".join(item_parts) if item_parts else "Payment / Balance entry",
        purchase_total=purchase_total,
        paid_amount=paid_now,
        balance_after=new_balance_due,
        notes=note_text,
    )

    updated_profile = CustomerProfile(
        customer_id=customer_id,
        customer_name=clean_name,
        phone=(payload.phone or "").strip() or (prev_profile.phone if prev_profile else ""),
        total_purchased=new_total_purchased,
        total_paid=new_total_paid,
        balance_due=new_balance_due,
        entries=[new_entry] + prev_entries,
    )
    CUSTOMERS_DATA[customer_id] = updated_profile
    return updated_profile


@app.get("/api/voice-notes")
def get_voice_notes() -> Dict[str, Any]:
    return {"records": STOCK_NOTES_DATA, "count": len(STOCK_NOTES_DATA)}


@app.post("/api/voice-notes/save", response_model=SavedStockNote, status_code=201)
def save_voice_note(payload: VoiceRecordRequest) -> SavedStockNote:
    clean_transcript = " ".join((payload.transcript or "").strip().split())
    if not clean_transcript:
        raise HTTPException(status_code=400, detail="Transcribed text cannot be empty.")

    key_status = check_api_key_status(payload.provider)
    clean_title = (payload.title or "").strip() or clean_transcript[:45]

    saved_note = SavedStockNote(
        record_id=f"note-{uuid.uuid4().hex[:8]}",
        timestamp=datetime.utcnow().isoformat() + "Z",
        title=clean_title,
        transcript=clean_transcript,
        language=(payload.language or "te-IN").strip(),
        provider=(payload.provider or "openai").strip().lower(),
        key_status=key_status,
        recorded_via_button=bool(payload.recorded_via_button),
    )
    STOCK_NOTES_DATA.insert(0, saved_note)
    return saved_note


@app.post("/api/stock/query")
def query_stock(payload: StockQuestionRequest) -> Dict[str, Any]:
    key_status = check_api_key_status(payload.provider)
    outcome = answer_stock_query(payload.question, payload.language)
    return {
        "question": payload.question,
        "language": payload.language,
        "provider": (payload.provider or "openai").lower(),
        "key_status": key_status,
        "found": outcome["found"],
        "answer": outcome["answer"],
        "matches": outcome["matches"],
    }


@app.get("/", response_class=HTMLResponse)
def ui_home() -> str:
    openai_status = check_api_key_status("openai")
    google_status = check_api_key_status("google")
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>Shop Khata &amp; Voice Stock Assistant</title>
  <style>
    * {{ box-sizing: border-box; font-family: Arial, sans-serif; }}
    body {{ margin: 0; background: #f3f5f9; color: #111827; }}
    header {{ background: #1e3a8a; color: #ffffff; padding: 16px 24px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; }}
    .status-group {{ display: flex; gap: 8px; flex-wrap: wrap; }}
    .status-pill {{ background: #1d4ed8; padding: 6px 10px; border-radius: 6px; font-size: 12px; border: 1px solid rgba(255,255,255,0.25); }}
    .status-missing {{ background: #7f1d1d; color: #fee2e2; }}
    .main-grid {{ max-width: 1140px; margin: 22px auto; padding: 0 16px; display: grid; grid-template-columns: 1fr 1fr; gap: 20px; }}
    @media (max-width: 860px) {{ .main-grid {{ grid-template-columns: 1fr; }} }}
    .panel {{ background: #ffffff; border-radius: 10px; padding: 18px; box-shadow: 0 2px 8px rgba(0,0,0,0.06); }}
    h2 {{ margin: 0 0 8px; font-size: 18px; }}
    p.desc {{ margin: 0 0 12px; font-size: 13px; color: #4b5563; }}
    label {{ display: block; font-size: 12px; font-weight: bold; margin-top: 10px; margin-bottom: 4px; color: #374151; }}
    input, select, textarea {{ width: 100%; padding: 9px; border: 1px solid #cbd5e1; border-radius: 6px; font-size: 14px; }}
    .cols-2 {{ display: grid; grid-template-columns: 1fr 1fr; gap: 10px; }}
    .cols-3 {{ display: grid; grid-template-columns: 2fr 1fr 1fr; gap: 8px; }}
    button {{ margin-top: 12px; background: #1d4ed8; color: #ffffff; border: none; padding: 10px 14px; border-radius: 6px; cursor: pointer; font-weight: bold; font-size: 13px; }}
    button:hover {{ background: #1e40af; }}
    button.btn-save {{ background: #15803d; }}
    button.btn-save:hover {{ background: #166534; }}
    button.btn-record {{ background: #b91c1c; }}
    button.btn-record.active {{ background: #dc2626; outline: 3px solid #fca5a5; }}
    .record-card {{ border: 1px solid #e5e7eb; border-radius: 8px; padding: 12px; margin-top: 10px; background: #f9fafb; }}
    .badge-due {{ display: inline-block; background: #fef3c7; color: #92400e; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: bold; }}
    .badge-clear {{ display: inline-block; background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 999px; font-size: 12px; font-weight: bold; }}
    .result-box {{ margin-top: 12px; background: #0f172a; color: #f8fafc; padding: 12px; border-radius: 8px; font-size: 13px; white-space: pre-wrap; }}
    ul {{ margin: 8px 0 0; padding-left: 18px; font-size: 12px; color: #374151; }}
  </style>
</head>
<body>
  <header>
    <div>
      <strong>Shop Khata &amp; Voice Stock Assistant</strong> — Credit Ledger &amp; Voice Stock Q&amp;A
    </div>
    <div class="status-group">
      <span class="status-pill {'status-missing' if openai_status != 'configured' else ''}">OpenAI: {openai_status}</span>
      <span class="status-pill {'status-missing' if google_status != 'configured' else ''}">Google: {google_status}</span>
    </div>
  </header>

  <div class="main-grid">
    <!-- SECTION 1: DYNAMIC CREDIT & PAYMENT RECORD -->
    <div class="panel">
      <h2>1. Credit &amp; Payment Record</h2>
      <p class="desc">
        Enter any customer, purchased item(s), quantity, price, and paid amount. Balance updates automatically and saves to the customer profile.
      </p>

      <div class="cols-2">
        <div>
          <label for="cust-name">Customer Name</label>
          <input id="cust-name" type="text" placeholder="Enter customer name" />
        </div>
        <div>
          <label for="cust-phone">Phone (Optional)</label>
          <input id="cust-phone" type="text" placeholder="Enter phone number" />
        </div>
      </div>

      <label>Purchased Item (Optional)</label>
      <div class="cols-3">
        <input id="item-name" type="text" placeholder="Item / Medicine / Product" />
        <input id="item-qty" type="number" step="0.1" min="0.1" placeholder="Qty" />
        <input id="item-price" type="number" step="0.5" min="0" placeholder="Unit Price" />
      </div>

      <div class="cols-2">
        <div>
          <label for="paid-amount">Amount Paid</label>
          <input id="paid-amount" type="number" step="0.5" min="0" value="0" />
        </div>
        <div>
          <label for="entry-note">Notes (Optional)</label>
          <input id="entry-note" type="text" placeholder="Optional note" />
        </div>
      </div>

      <button class="btn-save" onclick="saveCustomerRecord()">Save Record</button>
    </div>

    <!-- SECTION 2: BUTTON-TRIGGERED VOICE RECORDING -> TRANSCRIBE -> SAVE -->
    <div class="panel">
      <h2>2. Record Voice &rarr; Speech-to-Text &rarr; Save</h2>
      <p class="desc">
        Click <strong>Record</strong> to start recording. Speech is transcribed to text so you can review and save your record.
      </p>

      <div class="cols-2">
        <div>
          <label for="preferred-lang">Language (Speech &amp; Answers)</label>
          <select id="preferred-lang">
            <option value="te-IN" selected>Telugu (తెలుగు)</option>
            <option value="en-US">English</option>
            <option value="hi-IN">Hindi (हिन्दी)</option>
          </select>
        </div>
        <div>
          <label for="provider-select">API Key Status Check</label>
          <select id="provider-select">
            <option value="openai">OpenAI</option>
            <option value="google">Google</option>
          </select>
        </div>
      </div>

      <div style="margin-top: 10px;">
        <button id="record-btn" class="btn-record" onclick="toggleRecord()">Record</button>
        <span id="record-state" style="margin-left: 10px; font-size: 12px; font-weight: bold; color: #4b5563;">Idle (Click Record to start)</span>
      </div>

      <label for="note-title">Record Title (Optional)</label>
      <input id="note-title" type="text" placeholder="Optional title" />

      <label for="transcript-box">Transcribed Text (Edit if needed, then Save)</label>
      <textarea id="transcript-box" rows="3" placeholder="Click Record and speak, or type transcribed text here..."></textarea>

      <button class="btn-save" onclick="saveVoiceRecord()">Save Transcribed Record</button>
    </div>

    <!-- SECTION 3: INSTANT STOCK AVAILABILITY Q&A -->
    <div class="panel">
      <h2>3. Ask Stock Availability</h2>
      <p class="desc">
        Ask if a stock or item is available. Answers directly in your selected language from saved records without manual file searching.
      </p>

      <label for="question-input">Ask a Question</label>
      <input id="question-input" type="text" placeholder="Ask if a stock or item is available..." />

      <button onclick="askStockQuestion()">Get Answer</button>
      <div id="answer-display" class="result-box">Ask a question to check saved records.</div>
    </div>

    <!-- SECTION 4: SAVED LEDGER & VOICE RECORDS -->
    <div class="panel">
      <h2>4. Saved Records</h2>
      <div id="summary-line" style="font-size: 13px; color: #374151; margin-bottom: 8px;"></div>
      <div id="customers-container"></div>
      <div id="voices-container" style="margin-top: 12px;"></div>
    </div>
  </div>

  <script>
    let isRecording = false;
    let recognizer = null;

    function toggleRecord() {{
      const btn = document.getElementById("record-btn");
      const stateEl = document.getElementById("record-state");
      const lang = document.getElementById("preferred-lang").value;
      const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;

      if (!isRecording) {{
        isRecording = true;
        btn.textContent = "Stop Recording";
        btn.classList.add("active");
        stateEl.textContent = "Recording started...";

        if (SpeechRecognition) {{
          recognizer = new SpeechRecognition();
          recognizer.lang = lang;
          recognizer.continuous = true;
          recognizer.interimResults = true;
          recognizer.onresult = (event) => {{
            let text = "";
            for (let i = 0; i < event.results.length; i++) {{
              text += event.results[i][0].transcript + " ";
            }}
            document.getElementById("transcript-box").value = text.trim();
          }};
          recognizer.onerror = () => {{
            stateEl.textContent = "Recording active (type or paste text if mic is unavailable).";
          }};
          try {{ recognizer.start(); }} catch (e) {{}}
        }} else {{
         
