import json
import traceback
from html import escape

import streamlit as st

from lab_core import (
    get_api_key, extract_text, parse_with_llm, classify_test, is_abnormal,
    make_pdf, _first_float, _parse_range,
    chart_donut, chart_bar, chart_bullet, chart_boxplot, chart_lollipop, chart_strip,
)

st.set_page_config(page_title="Lab Report Analyzer", page_icon="🧬", layout="centered")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;600;700&display=swap');
html,body,[class*="css"]{ font-family:'Inter',sans-serif; }
.stApp{ background:#0f1117; color:#e0e0e0; }
.hero{ background:linear-gradient(135deg,#1a1f3a 0%,#2d1b69 100%);
  border:1px solid #3d3580; border-radius:16px;
  padding:2rem 2.5rem; margin-bottom:2rem; text-align:center; }
.hero h1{ font-size:2.2rem; font-weight:700; margin:0;
  background:linear-gradient(90deg,#a78bfa,#60a5fa);
  -webkit-background-clip:text; -webkit-text-fill-color:transparent; }
.hero p{ color:#9ca3af; margin-top:.5rem; font-size:1rem; }
.stat-card{ background:#1e2130; border:1px solid #2d3151;
  border-radius:12px; padding:1.1rem 1.2rem; text-align:center; }
.stat-card .num{ font-size:1.8rem; font-weight:700; color:#a78bfa; }
.stat-card .lbl{ font-size:.78rem; color:#6b7280; text-transform:uppercase; letter-spacing:.05em; }
.result-box{ background:#161b2e; border:1px solid #2d3151;
  border-radius:12px; padding:1.4rem 1.6rem; margin:.8rem 0; }
.result-box h3{ margin:0 0 .8rem 0; font-size:1rem; color:#a78bfa; }
.badge{ display:inline-block; padding:2px 10px; border-radius:99px; font-size:.75rem; font-weight:600; }
.badge-ok { background:#14532d; color:#86efac; }
.badge-hi { background:#7f1d1d; color:#fca5a5; }
.badge-lo { background:#78350f; color:#fcd34d; }
.badge-unk{ background:#1f2937; color:#9ca3af; }
table{ width:100%; border-collapse:collapse; }
th{ background:#1e2130; color:#a78bfa; text-align:left;
    padding:8px 12px; font-size:.8rem; text-transform:uppercase; }
td{ padding:8px 12px; border-bottom:1px solid #1e2130; font-size:.85rem; }
tr:last-child td{ border-bottom:none; }
.stButton>button{ background:linear-gradient(135deg,#7c3aed,#4f46e5)!important;
  color:white!important; border:none!important; border-radius:8px!important;
  padding:.6rem 2rem!important; font-weight:600!important; }
.stDownloadButton>button{ background:linear-gradient(135deg,#059669,#0d9488)!important;
  color:white!important; border:none!important; border-radius:8px!important; font-weight:600!important; }
</style>
""", unsafe_allow_html=True)

def badge_html(status):
    cls = {"Normal": "badge-ok", "High": "badge-hi", "Abnormal": "badge-hi", "Low": "badge-lo"}.get(status, "badge-unk")
    return f'<span class="badge {cls}">{status}</span>'


# ══════════════════════════════════════════════════════════════════════════════
st.markdown("""
<div class="hero">
  <h1>🧬 Lab Report Analyzer</h1>
  <p>Upload blood &amp; urine PDFs — AI parsing, 5 distinct charts, combined downloadable report</p>
</div>
""", unsafe_allow_html=True)

if not get_api_key():
    st.error("GROQ_API_KEY not found. Copy .env.example to .env and add your key.")
    st.stop()

uploaded = st.file_uploader("Upload PDF lab report(s)", type=["pdf"],
                            accept_multiple_files=True,
                            help="Upload one or multiple blood/urine PDFs.")

if uploaded:
    st.info(f"**{len(uploaded)} file(s) ready.** Click below to analyze.")
    if st.button("🔬 Analyze & Generate Combined Report"):
        all_parsed, source_names = [], []
        for up in uploaded:
            with st.spinner(f"Analyzing **{up.name}**…"):
                try:
                    text=extract_text(up.read())
                    if not text.strip():
                        st.warning(f"No text in **{up.name}** — scanned/image PDF?"); continue
                    parsed=parse_with_llm(text)
                    all_parsed.append(parsed); source_names.append(up.name)
                except Exception as e:
                    st.error(f"Failed: **{up.name}** — {e}")
                    st.code(traceback.format_exc())

        if not all_parsed:
            st.error("No reports could be parsed."); st.stop()

        all_tests_flat = []


        # ───────────────────────────────────────────────────────────────
        # STEP 1: Tables & summaries for every report
        # ───────────────────────────────────────────────────────────────
        st.markdown("## 📊 Reports Summary")

        for parsed, fname in zip(all_parsed, source_names):
            tests   = parsed.get("test_results", [])
            rtype   = (parsed.get("report_type") or "other").upper()
            rt_key  = parsed.get("report_type") or "other"   # "blood" / "urine"
            patient = parsed.get("patient_info", {})
            summary = parsed.get("summary", "")
            # Tag tests so chart_strip can filter urine
            for t in tests:
                t["_rt"] = rt_key
            all_tests_flat.extend(tests)
            abn = sum(1 for t in tests if is_abnormal(t))

            st.markdown(f"### 📄 {fname}")

            # Stat cards
            c1,c2,c3 = st.columns(3)
            c1.markdown(f'<div class="stat-card"><div class="num">{len(tests)}</div><div class="lbl">Tests</div></div>', unsafe_allow_html=True)
            c2.markdown(f'<div class="stat-card"><div class="num" style="color:#fca5a5">{abn}</div><div class="lbl">Abnormal</div></div>', unsafe_allow_html=True)
            c3.markdown(f'<div class="stat-card"><div class="num" style="color:#86efac">{rtype}</div><div class="lbl">Type</div></div>', unsafe_allow_html=True)

            # Patient info
            pi = st.columns(3)
            pi[0].metric("Name", patient.get("name","N/A"))
            pi[1].metric("Age",  patient.get("age","N/A"))
            pi[2].metric("Sex",  patient.get("sex","N/A"))

            # AI summary
            if summary and summary != "N/A":
                st.markdown(
                    f'<div class="result-box"><h3>🤖 AI Summary</h3>'
                    f'<p style="color:#d1d5db;line-height:1.7">{escape(str(summary))}</p></div>',
                    unsafe_allow_html=True)

            # Results table
            rows_html = "".join(
                f"<tr><td><b>{escape(str(t.get('test_name','')))}</b></td>"
                f"<td>{escape(str(t.get('value','')))} {escape(str(t.get('unit','')))}</td>"
                f"<td>{escape(str(t.get('reference_range','')))}</td>"
                f"<td>{badge_html(classify_test(t.get('value',''), t.get('reference_range','')))}</td></tr>"
                for t in tests)
            st.markdown(
                f'<div class="result-box"><h3>🧪 Test Results</h3>'
                f'<table><thead><tr><th>Test</th><th>Value</th><th>Reference</th><th>Status</th></tr></thead>'
                f'<tbody>{rows_html}</tbody></table></div>',
                unsafe_allow_html=True)
            st.markdown("---")

        st.markdown("")

        # ───────────────────────────────────────────────────────────────
        # STEP 2: Visual Analysis
        # ───────────────────────────────────────────────────────────────
        st.markdown("## 📊 Visual Analysis")
        num_flat = [t for t in all_tests_flat
                    if _first_float(t.get("value","")) is not None
                    and _parse_range(t.get("reference_range",""))[0] is not None]
        src = num_flat or all_tests_flat

        # Row 1: Donut + Bar side by side
        st.markdown("#### Status Overview & Measured Values")
        ca, cb = st.columns([1, 2])
        dn = chart_donut(all_tests_flat)
        if dn: ca.image(dn, use_container_width=True)
        bar = chart_bar(src)
        if bar: cb.image(bar, use_container_width=True)

        # Row 2: Bullet chart full width
        st.markdown("#### Bullet Chart")
        b = chart_bullet(src)
        if b: st.image(b, use_container_width=True)

        # Row 3: Box plot full width
        st.markdown("#### Value Position within Reference Range")
        bp = chart_boxplot(src)
        if bp: st.image(bp, use_container_width=True)

        # Row 4: Lollipop deviation
        st.markdown("#### Deviation from Normal Range")
        lo = chart_lollipop(src)
        if lo: st.image(lo, use_container_width=True)

        # Row 5: Status strip
        urine_flat = [t for t in all_tests_flat if t.get("_rt")=="urine"] or all_tests_flat
        st.markdown("#### Test Results Strip")
        st_img = chart_strip(urine_flat)
        if st_img: st.image(st_img, use_container_width=True)

        st.markdown("")

        # ───────────────────────────────────────────────────────────────
        # STEP 3: Download
        # ───────────────────────────────────────────────────────────────

        # Build combined JSON payload
        combined_json = [
            {"source": fname, "data": parsed}
            for fname, parsed in zip(source_names, all_parsed)
        ]
        json_bytes = json.dumps(combined_json, indent=2, ensure_ascii=False).encode("utf-8")

        with st.spinner("Building PDF..."):
            try:
                pdf_b = make_pdf(all_parsed, source_names)
                st.success("Combined report ready!")
                col_pdf, col_json = st.columns(2)
                col_pdf.download_button(
                    "⬇️  Download Combined Report PDF",
                    data=pdf_b, file_name="lab_report_combined.pdf",
                    mime="application/pdf", key="dl_pdf")
                col_json.download_button(
                    "📄  Download Raw JSON",
                    data=json_bytes, file_name="lab_report_data.json",
                    mime="application/json", key="dl_json")
            except Exception as e:
                st.error(f"PDF failed: {e}")
                st.code(traceback.format_exc())

        # JSON preview expander
        with st.expander("🔍 View Raw JSON Data"):
            st.json(combined_json)

