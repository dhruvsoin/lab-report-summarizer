"""FastAPI service for Lab Report Summarizer.

Run:  uvicorn fast_lab:app --reload
"""
import os
import re
import tempfile
import uuid
from typing import List

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.responses import FileResponse

from lab_core import get_api_key, extract_text, parse_with_llm, make_pdf, is_abnormal

app = FastAPI(title="Lab Report API", version="1.1.0")
OUT_DIR = os.path.join(tempfile.gettempdir(), "lab_reports")
os.makedirs(OUT_DIR, exist_ok=True)
SAFE_NAME = re.compile(r"^[A-Za-z0-9_.\-]+\.pdf$")


@app.post("/parse_report/")
async def parse_report(files: List[UploadFile] = File(...)):
    """Upload one or more PDF lab reports; returns parsed JSON and a PDF download URL."""
    if not get_api_key():
        raise HTTPException(status_code=500, detail="GROQ_API_KEY is not configured.")
    for f in files:
        if f.content_type != "application/pdf":
            raise HTTPException(400, f"File '{f.filename}' must be a PDF.")

    all_parsed, source_names = [], []
    try:
        for f in files:
            text = extract_text(await f.read())
            if not text.strip():
                raise HTTPException(
                    422, f"No extractable text in '{f.filename}'. Scanned/image-only PDFs are not supported.")
            all_parsed.append(parse_with_llm(text))
            source_names.append(f.filename)

        pdf_out = make_pdf(all_parsed, source_names)
        out_name = f"{uuid.uuid4().hex}.pdf"
        out_path = os.path.join(OUT_DIR, out_name)
        with open(out_path, "wb") as fh:
            fh.write(pdf_out)

        flat = [t for p in all_parsed for t in p.get("test_results", [])]
        return {
            "parsed_json": all_parsed,
            "combined_json": [{"source": n, "data": p} for n, p in zip(source_names, all_parsed)],
            "test_results_json": {t.get("test_name", ""): t.get("value", "") for t in flat},
            "pdf_download_url": f"/download_report/{out_name}",
            "total_files_processed": len(files),
            "total_reports_merged": len(all_parsed),
            "unique_tests_found": len(flat),
            "abnormal_count": sum(1 for t in flat if is_abnormal(t)),
            "pdf_file_size": len(pdf_out),
        }
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, f"Parsing error: {e}")


@app.get("/download_report/{filename}")
def download_report(filename: str):
    """Download a previously generated PDF report."""
    if not SAFE_NAME.match(filename):
        raise HTTPException(400, "Invalid filename.")
    path = os.path.join(OUT_DIR, filename)
    if not os.path.exists(path):
        raise HTTPException(404, "File not found.")
    return FileResponse(path, filename=filename, media_type="application/pdf")
