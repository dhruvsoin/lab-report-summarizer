# 🧬 Lab Report Summarizer

Upload blood or urine lab report PDFs and get back structured results, plain-English AI summaries, status flags (Normal / High / Low), six clinical-style charts, and a combined downloadable PDF report.

Available as a **Streamlit web app** and a **FastAPI REST service**, both built on one shared core module.

## Features

- **PDF text extraction** with `pdfplumber` (multi-file upload)
- **LLM parsing** via [Groq](https://groq.com) into structured JSON (patient info, tests, units, reference ranges, summary)
- **Automatic classification** of each test against its reference range (Normal / High / Low / Abnormal / Unknown)
- **Six charts**: status donut, bar with reference whiskers, bullet chart, position-in-range, % deviation lollipop, results strip
- **Combined PDF report** and raw JSON download

## Setup

```bash
git clone https://github.com/<your-username>/lab-report-summarizer.git
cd lab-report-summarizer
python -m venv .venv
.venv\Scripts\activate          # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env            # then put your Groq API key in .env
```

Get a free API key at <https://console.groq.com>.

## Usage

**Web app**

```bash
streamlit run app.py
```

**REST API**

```bash
uvicorn fast_lab:app --reload
```

| Endpoint | Description |
|---|---|
| `POST /parse_report/` | Multipart upload of one or more PDFs (`files`). Returns parsed JSON, counts, and a `pdf_download_url`. |
| `GET /download_report/{filename}` | Download a generated PDF. |

Interactive docs at <http://127.0.0.1:8000/docs>.

## Configuration

| Variable | Default | Purpose |
|---|---|---|
| `GROQ_API_KEY` | — (required) | Groq API key |
| `GROQ_MODELS` | `llama-3.3-70b-versatile,llama-3.1-8b-instant` | Comma-separated models, tried in order |

## Project layout

```
app.py          Streamlit UI
fast_lab.py     FastAPI service
lab_core.py     Extraction, LLM parsing, classification, charts, PDF builder
```

## Limitations

- Scanned / image-only PDFs are not supported (no OCR).
- Report text is sent to the Groq API for parsing — don't upload data you aren't permitted to share.
- Parsing is done by an LLM and can contain mistakes. **This tool is not medical advice**; always verify against the original report and consult a clinician.
