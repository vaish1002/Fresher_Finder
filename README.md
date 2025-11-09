# Fresher Finder v3 — AI Agent (0–2 Years)

Search and list **freshers (0–2 yrs)** from:
- **CSV uploads**
- **Resume folders** (PDF/DOCX/TXT) — parses text to estimate experience
- **ATS/APIs** — Greenhouse, Lever, Workable, Zoho Recruit (enter credentials)

## Features
- Heuristic experience detection:
  1) numeric "experience" column,
  2) regex in text (`1.5 years`, `2 yrs`, `1 yr`),
  3) graduation-year heuristic.
- Skill and location filters with a simple boolean query language.
- Export filtered candidates to CSV.

## Run locally
```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
streamlit run app_v3.py
```

## Notes
- Resume parsing is best-effort text extraction (no external LLM needed).
- Some ATS require extra endpoints for full resume text/attachments — extend as needed.
- Keep your API keys/tokens secure (use environment variables for production).