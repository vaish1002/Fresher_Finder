import re
import io
import time
import json
import pandas as pd
import numpy as np
import streamlit as st
from datetime import datetime, date
from typing import List, Dict, Any, Optional

# Optional deps for resume parsing
try:
    from PyPDF2 import PdfReader
except Exception:
    PdfReader = None

try:
    import docx2txt
except Exception:
    docx2txt = None

import requests
from requests.auth import HTTPBasicAuth

st.set_page_config(page_title="Fresher Finder v3 — AI Agent (0–2 yrs)", layout="wide")
st.title("🤖 Fresher Finder v3 — AI Agent for 0–2 Years Applicants")
st.caption("Search and list freshers from CSVs, resume files, or ATS APIs. No external LLM key required.")

with st.expander("How this agent works", expanded=False):
    st.markdown("""
    **Goal:** Find candidates with **0–2 years** of experience ("freshers").  
    **Sources:**  
    - **CSV Upload** — Map columns and filter.  
    - **Resume Folder** — Drop PDFs/DOCX/TXT; the agent parses text to estimate experience.  
    - **ATS/APIs** — Greenhouse, Lever, Workable, Zoho Recruit (provide credentials).  

    **Experience Estimation (fallback logic):**  
    1. Numeric *experience* column (if present)  
    2. Regex from text, e.g., "`1.5 years`", "`2 yrs`", "`1 yr`"  
    3. If **Graduation Year** exists, use `current_year - grad_year` when <= 3  

    **Search & Filters:** experience range (defaults 0–2), skills, location. Export results.
    """)

# ---------------------- Regex & Helpers ----------------------
YEAR_RE = re.compile(r'\b(20\d{2}|19\d{2})\b')
EXP_RE = re.compile(r'(?<!\d)(\d{1,2}(?:\.\d+)?)\s*(?:\+?\s*)?(?:years?|yrs|yr|y)\b', flags=re.IGNORECASE)

def parse_grad_year(text):
    if not isinstance(text, str):
        return None
    years = [int(y) for y in YEAR_RE.findall(text)]
    if not years: return None
    now_year = datetime.now().year
    plausible = [y for y in years if 1990 <= y <= now_year]
    return max(plausible) if plausible else None

def parse_experience_text(text):
    """Extract first occurrence like '1.5 years' or '2 yrs' from text."""
    if isinstance(text, (int, float)) and not pd.isna(text):
        return float(text)
    if not isinstance(text, str):
        return None
    m = EXP_RE.search(text)
    if m:
        try: return float(m.group(1))
        except: return None
    return None

def coalesce_experience(row, exp_col, text_col, grad_year_col):
    now_year = datetime.now().year
    # 1) numeric
    val = None
    if exp_col:
        raw = row.get(exp_col, None)
        if isinstance(raw, str):
            try: val = float(raw)
            except: val = parse_experience_text(raw)
        elif isinstance(raw, (int,float)) and not pd.isna(raw):
            val = float(raw)
    # 2) regex from text
    if val is None and text_col:
        val = parse_experience_text(row.get(text_col, None))
    # 3) grad year heuristic
    if val is None and grad_year_col:
        gy_raw = row.get(grad_year_col, None)
        gy = None
        if isinstance(gy_raw, (int,float)) and not pd.isna(gy_raw):
            gy = int(gy_raw)
        elif isinstance(gy_raw, str):
            try: gy = int(gy_raw.strip())
            except: gy = parse_grad_year(gy_raw)
        if gy and 1990 <= gy <= now_year:
            diff = now_year - gy
            if 0 <= diff <= 3:
                val = float(diff)
    return val

def normalize_skills(cell):
    if not isinstance(cell, str): return []
    parts = re.split(r'[,\|/;]+', cell)
    return [p.strip().lower() for p in parts if p.strip()]

# ---------------------- Resume Parsing ----------------------
def extract_text_from_pdf(file):
    if PdfReader is None:
        return ""
    try:
        reader = PdfReader(file)
        text = []
        for page in reader.pages:
            try:
                text.append(page.extract_text() or "")
            except Exception:
                continue
        return "\n".join(text)
    except Exception:
        return ""

def extract_text_from_docx(file):
    if docx2txt is None:
        return ""
    try:
        # docx2txt expects a path; use buffer fallback
        return docx2txt.process(file)
    except Exception:
        return ""

def extract_text_generic(uploaded_file):
    name = uploaded_file.name.lower()
    if name.endswith(".pdf"):
        return extract_text_from_pdf(uploaded_file)
    if name.endswith(".docx"):
        # write to temp because docx2txt prefers path
        import tempfile, shutil
        with tempfile.TemporaryDirectory() as td:
            temp_path = os.path.join(td, uploaded_file.name)
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.getbuffer())
            try:
                return extract_text_from_docx(temp_path)
            except Exception:
                return ""
    if name.endswith(".txt"):
        try:
            return uploaded_file.read().decode("utf-8", errors="ignore")
        except Exception:
            return ""
    # unsupported type
    return ""

# ---------------------- ATS Connectors (metadata only) ----------------------
def greenhouse_fetch_candidates(api_key: str, created_after: Optional[str], created_before: Optional[str], per_page: int = 100):
    url = "https://harvest.greenhouse.io/v1/candidates"
    params = {"per_page": per_page}
    if created_after: params["created_after"] = created_after
    if created_before: params["created_before"] = created_before
    all_rows, page = [], 1
    while True:
        resp = requests.get(url, params={**params, "page": page}, auth=HTTPBasicAuth(api_key, ""))
        if resp.status_code == 429: time.sleep(2); continue
        resp.raise_for_status()
        batch = resp.json()
        if not batch: break
        all_rows.extend(batch)
        page += 1
        if len(batch) < per_page: break
    out = []
    for c in all_rows:
        first = c.get("first_name","") or ""
        last = c.get("last_name","") or ""
        name = (first + " " + last).strip() or c.get("name","") or ""
        emails = ", ".join(e.get("value","") for e in c.get("email_addresses",[]) if e.get("value"))
        loc = None
        if c.get("addresses"): loc = c["addresses"][0].get("value")
        out.append({"name": name or None, "email": emails or None, "location": loc, "resume_text": None, "graduation_year": None, "experience": None})
    return pd.DataFrame(out)

def lever_fetch_candidates(api_key: str, updated_after: Optional[int] = None, limit: int = 100):
    base = "https://api.lever.co/v1/candidates"
    params = {"limit": limit}
    if updated_after: params["updated_at_start"] = updated_after
    out, offset = [], None
    while True:
        q = dict(params)
        if offset: q["offset"] = offset
        resp = requests.get(base, params=q, auth=HTTPBasicAuth(api_key, ""))
        if resp.status_code == 429: time.sleep(2); continue
        resp.raise_for_status()
        data = resp.json()
        out.extend(data.get("data", []))
        offset = data.get("next")
        if not offset: break
    rows = []
    for c in out:
        name = c.get("name") or ""
        emails = ", ".join(c.get("emails", []) or [])
        rows.append({"name": name or None, "email": emails or None, "location": None, "resume_text": None, "graduation_year": None, "experience": None})
    return pd.DataFrame(rows)

def workable_fetch_candidates(subdomain: str, token: str, updated_after: Optional[str] = None, limit: int = 100):
    base = f"https://{subdomain}.workable.com/spi/v3/candidates"
    params = {"limit": limit}
    if updated_after: params["updated_after"] = updated_after
    out, next_url, q = [], base, params
    headers = {"Authorization": f"Bearer {token}"}
    while True:
        resp = requests.get(next_url, params=q, headers=headers)
        if resp.status_code == 429: time.sleep(2); continue
        resp.raise_for_status()
        data = resp.json()
        items = data.get("candidates") or data.get("results") or data.get("items") or []
        out.extend(items)
        next_url = data.get("next"); q = None
        if not next_url: break
    rows = []
    for c in out:
        name = c.get("name") or (str(c.get("first_name",""))+" "+str(c.get("last_name",""))).strip()
        emails = None
        if isinstance(c.get("emails"), list): emails = ", ".join([e for e in c.get("emails") if e])
        elif c.get("email"): emails = c.get("email")
        rows.append({"name": name or None, "email": emails or None, "location": c.get("location"), "resume_text": None, "graduation_year": None, "experience": None})
    return pd.DataFrame(rows)

def zoho_fetch_candidates(access_token: str, page: int = 1, per_page: int = 100, max_pages: int = 10, domain: str = "https://recruit.zoho.com"):
    headers = {"Authorization": f"Zoho-oauthtoken {access_token}"}
    out = []
    for p in range(page, page + max_pages):
        url = f"{domain}/recruit/v2/Candidates"
        resp = requests.get(url, params={"page": p, "per_page": per_page}, headers=headers)
        if resp.status_code == 429: time.sleep(2); continue
        resp.raise_for_status()
        data = resp.json()
        arr = data.get("data", [])
        if not arr: break
        out.extend(arr)
        if len(arr) < per_page: break
    rows = []
    for c in out:
        name = c.get("Full_Name") or (" ".join(filter(None, [c.get("First_Name"), c.get("Last_Name")]))) or None
        rows.append({"name": name, "email": c.get("Email"), "location": c.get("Current_Address") or c.get("City"), "resume_text": c.get("Summary"), "graduation_year": c.get("Graduation_Year"), "experience": None})
    return pd.DataFrame(rows)

# ---------------------- Source Selection ----------------------
st.subheader("Data source")
src = st.radio("Choose a source", ["CSV Upload", "Resume Folder (PDF/DOCX/TXT)", "Online ATS/API"], horizontal=True)

df = None

if src == "CSV Upload":
    up = st.file_uploader("Upload a CSV", type=["csv"])
    if up is None:
        st.info("Upload a CSV to continue, or pick another source.")
        st.stop()
    read_ok, last_err = False, None
    for enc in [None, "utf-8", "utf-8-sig", "latin-1"]:
        try:
            df = pd.read_csv(up, encoding=enc) if enc else pd.read_csv(up)
            read_ok = True; break
        except Exception as e:
            last_err = e
    if not read_ok:
        st.error(f"Couldn't read CSV. Last error: {last_err}")
        st.stop()

elif src == "Resume Folder (PDF/DOCX/TXT)":
    files = st.file_uploader("Upload multiple resumes", type=["pdf", "docx", "txt"], accept_multiple_files=True)
    if not files:
        st.info("Upload at least one resume file.")
        st.stop()
    rows = []
    for f in files:
        text = extract_text_generic(f)
        name_guess = f.name.rsplit(".",1)[0]
        rows.append({"name": name_guess, "email": None, "location": None, "resume_text": text, "graduation_year": None, "experience": None})
    df = pd.DataFrame(rows)

else:  # Online ATS/API
    ats = st.selectbox("ATS", ["Greenhouse", "Lever", "Workable", "Zoho Recruit"])
    if ats == "Greenhouse":
        key = st.text_input("Greenhouse Harvest API Key", type="password")
        c1, c2 = st.columns(2)
        with c1: created_after = st.date_input("Created after (optional)")
        with c2: created_before = st.date_input("Created before (optional)")
        if st.button("Fetch from Greenhouse"):
            if not key:
                st.error("Enter API key"); st.stop()
            ca = created_after.isoformat() if created_after else None
            cb = created_before.isoformat() if created_before else None
            df = greenhouse_fetch_candidates(key, ca, cb)
            if df.empty:
                st.warning("No candidates returned."); st.stop()
    elif ats == "Lever":
        key = st.text_input("Lever API Key", type="password")
        upd = st.number_input("Updated after (epoch ms, optional)", min_value=0, value=0, step=1000)
        if st.button("Fetch from Lever"):
            if not key:
                st.error("Enter API key"); st.stop()
            ua = int(upd) if upd and upd > 0 else None
            df = lever_fetch_candidates(key, ua)
            if df.empty:
                st.warning("No candidates returned."); st.stop()
    elif ats == "Workable":
        sub = st.text_input("Workable subdomain (e.g., acme)")
        token = st.text_input("Workable Access Token", type="password")
        upd = st.text_input("Updated after (ISO, optional)", value="")
        if st.button("Fetch from Workable"):
            if not sub or not token:
                st.error("Enter subdomain & token"); st.stop()
            ua = upd.strip() or None
            df = workable_fetch_candidates(sub, token, ua)
            if df.empty:
                st.warning("No candidates returned."); st.stop()
    else:  # Zoho
        token = st.text_input("Zoho Recruit Access Token", type="password")
        domain = st.text_input("Zoho domain", value="https://recruit.zoho.com")
        per_page = st.number_input("Per page", min_value=1, max_value=200, value=100, step=1)
        max_pages = st.number_input("Max pages", min_value=1, max_value=100, value=10, step=1)
        if st.button("Fetch from Zoho Recruit"):
            if not token:
                st.error("Enter access token"); st.stop()
            df = zoho_fetch_candidates(token, per_page=int(per_page), max_pages=int(max_pages), domain=domain.strip())
            if df.empty:
                st.warning("No candidates returned."); st.stop()

    if df is None:
        st.stop()

# ---------------------- Preview ----------------------
st.subheader("Preview")
st.dataframe(df.head(20), use_container_width=True)

# ---------------------- Column Mapping ----------------------
st.subheader("Map Columns")
cols = list(df.columns)

def guess_col(cands):
    for c in cols:
        lc = str(c).strip().lower()
        for cand in cands:
            if cand in lc:
                return c
    return None

name_col = st.selectbox("Name column *", options=[None]+cols, index=( [None]+cols ).index(guess_col(["name","candidate","full name"])) if guess_col(["name","candidate","full name"]) in ([None]+cols) else 0)
exp_col  = st.selectbox("Experience (numeric) column", options=[None]+cols, index=( [None]+cols ).index(guess_col(["experience","exp","yoe","years of experience"])) if guess_col(["experience","exp","yoe","years of experience"]) in ([None]+cols) else 0)
text_col = st.selectbox("Experience (free text) column", options=[None]+cols, index=( [None]+cols ).index(guess_col(["resume","summary","about","description","headline","profile","resume_text"])) if guess_col(["resume","summary","about","description","headline","profile","resume_text"]) in ([None]+cols) else 0)
skills_col = st.selectbox("Skills column (optional)", options=[None]+cols, index=( [None]+cols ).index(guess_col(["skills","technology","tech stack"])) if guess_col(["skills","technology","tech stack"]) in ([None]+cols) else 0)
location_col = st.selectbox("Location column (optional)", options=[None]+cols, index=( [None]+cols ).index(guess_col(["location","city","place","state"])) if guess_col(["location","city","place","state"]) in ([None]+cols) else 0)
grad_col = st.selectbox("Graduation Year column (optional)", options=[None]+cols, index=( [None]+cols ).index(guess_col(["graduation","passout","pass-out","year of passing","yop","graduation_year"])) if guess_col(["graduation","passout","pass-out","year of passing","yop","graduation_year"]) in ([None]+cols) else 0)

if not name_col:
    st.error("Please map the Name column to proceed."); st.stop()

if not exp_col and not text_col and not grad_col:
    st.error("Map at least one of: Experience numeric, Experience text, or Graduation Year."); st.stop()

# ---------------------- Experience Compute ----------------------
work = df.copy()
exp_vals = []
for _, row in work.iterrows():
    exp_vals.append(coalesce_experience(row, exp_col, text_col, grad_col))
work["experience_years"] = exp_vals
work.loc[work["experience_years"].notna() & (work["experience_years"] < 0), "experience_years"] = None

# ---------------------- Skills Normalize ----------------------
if skills_col:
    work["_skills_list"] = work[skills_col].apply(normalize_skills)
else:
    work["_skills_list"] = [[] for _ in range(len(work))]

# ---------------------- Filters ----------------------
st.subheader("Filter & Search")
max_exp = float(np.nanmax(work["experience_years"])) if work["experience_years"].notna().any() else 10.0
exp_range = st.slider("Experience range (years)", 0.0, max(2.0, round(max_exp + 0.5, 1)), (0.0, 2.0), 0.5)
skill_query = st.text_input("Skill query (e.g., python AND (django OR flask))", value="")
location_query = st.text_input("Location contains", value="")

def match_skill_expr(skills, expr):
    if not expr.strip(): return True
    tokens = re.findall(r'\(|\)|AND|OR|NOT|[^()\s]+', expr, flags=re.IGNORECASE)
    def term(t): return t.lower() in skills
    out = []
    for t in tokens:
        tu = t.upper()
        if tu == "AND": out.append(" and ")
        elif tu == "OR": out.append(" or ")
        elif tu == "NOT": out.append(" not ")
        elif tu in ("(",")"): out.append(tu)
        else: out.append(str(term(t)))
    try:
        return bool(eval("".join(out)))
    except Exception:
        flat = " ".join(skills)
        return any(tok.lower() in flat for tok in re.findall(r'[^()\s]+', expr))

mask = work["experience_years"].between(exp_range[0], exp_range[1], inclusive="both")
if location_query.strip() and location_col:
    mask &= work[location_col].astype(str).str.contains(location_query, case=False, na=False)
if skill_query.strip():
    mask &= work["_skills_list"].apply(lambda s: match_skill_expr(s, skill_query))

result = work[mask].copy()

# ---------------------- Display & Export ----------------------
st.subheader(f"Results — {len(result)} candidate(s)")
display_cols = [c for c in [name_col, "experience_years", skills_col, location_col, grad_col] if c or c == "experience_years"]
keep_cols, seen = [], set()
for c in display_cols:
    cc = "experience_years" if c == "experience_years" else c
    if cc and cc in result.columns and cc not in seen:
        keep_cols.append(cc); seen.add(cc)
view = result[keep_cols] if keep_cols else result
st.dataframe(view.reset_index(drop=True), use_container_width=True)

out_csv = result.to_csv(index=False).encode("utf-8")
st.download_button("⬇️ Download freshers (CSV)", data=out_csv, file_name="freshers_0to2yrs_v3.csv", mime="text/csv")

with st.sidebar:
    st.header("Summary")
    st.metric("Rows Loaded", len(df))
    st.metric("Freshers (current filter)", len(result))
    st.caption("Tip: In Resume mode, include skills/education in the file text for better parsing.")

st.success("Agent ready. Choose source, map columns, set filters, and export.")