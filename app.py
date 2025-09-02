import os
import io
import time
import pandas as pd
import numpy as np
import streamlit as st
import matplotlib.pyplot as plt
from reportlab.lib.pagesizes import A4
from reportlab.pdfgen import canvas
from reportlab.lib.utils import ImageReader
from openai import OpenAI




OPENAI_API_KEY = st.secrets.get("OPENAI_API_KEY") or os.getenv("OPENAI_API_KEY")

if not OPENAI_API_KEY:
    st.warning("AI summary is ON but OPENAI_API_KEY is not set. Set it in Streamlit secrets (cloud) or .env (local).")


# ---------- UI ----------
st.set_page_config(page_title="AI SaaS Insights Dashboard", page_icon="📈", layout="wide")
st.title("📈 AI SaaS Insights Dashboard")
st.caption("Upload a CSV of your KPIs → Charts → AI Summary → Export PDF")

with st.sidebar:
    st.header("Upload Data")
    csv_file = st.file_uploader("CSV file", type=["csv"])
    date_col_name = st.text_input("Date column name (optional)", value="")
    freq = st.selectbox("Resample frequency", ["Auto", "D (daily)", "W (weekly)", "M (monthly)"], index=2)
    ai_on = st.checkbox("Generate AI summary (uses OpenAI credits)", value=True)
    metric_hint = st.text_input("Metrics to chart (comma-separated, optional)", value="")

# ---------- OpenAI client ----------
API_KEY = os.getenv("OPENAI_API_KEY")
client = None
if ai_on:
    if not API_KEY:
        st.warning("AI summary is ON but OPENAI_API_KEY is not set. Turn AI off or set the key in env/secrets.")
    else:
        client = OpenAI(api_key=API_KEY)

# ---------- Helpers ----------
def parse_dates(df: pd.DataFrame, date_col_name: str | None):
    """Try to set a datetime index."""
    if date_col_name and date_col_name in df.columns:
        df[date_col_name] = pd.to_datetime(df[date_col_name], errors="coerce")
        df = df.dropna(subset=[date_col_name]).set_index(date_col_name).sort_index()
        return df
    # auto-detect first datetime-like column
    for c in df.columns:
        try:
            cand = pd.to_datetime(df[c], errors="raise")
            df[c] = cand
            df = df.set_index(c).sort_index()
            return df
        except Exception:
            continue
    # if none, create a synthetic date index
    df = df.copy()
    df.index = pd.date_range(start="2000-01-01", periods=len(df), freq="D")
    return df

def resample_df(df: pd.DataFrame, choice: str):
    if choice.startswith("D"):
        return df.asfreq("D")
    if choice.startswith("W"):
        return df.resample("W").mean(numeric_only=True)
    if choice.startswith("M"):
        return df.resample("M").mean(numeric_only=True)
    # Auto: infer frequency
    try:
        inferred = pd.infer_freq(df.index)
        if inferred is None:
            return df.resample("W").mean(numeric_only=True)
        return df.asfreq(inferred)
    except Exception:
        return df.resample("W").mean(numeric_only=True)

def compute_kpi_snapshot(df_num: pd.DataFrame):
    """Basic KPIs with MoM/WoW growth and simple anomaly flags."""
    last = df_num.tail(1).T
    last.columns = ["latest"]
    prev = df_num.iloc[:-1].tail(1).T if len(df_num) >= 2 else last*0
    prev.columns = ["previous"]
    snap = last.join(prev, how="left")
    snap["change"] = snap["latest"] - snap["previous"]
    snap["pct_change"] = np.where(snap["previous"].abs() > 1e-9,
                                  (snap["change"] / snap["previous"]) * 100.0,
                                  np.nan)
    # anomaly flag via z-score on last 12 points
    zs = []
    for col in df_num.columns:
        series = df_num[col].dropna().tail(12)
        if len(series) >= 6:
            z = (series.iloc[-1] - series.mean()) / (series.std(ddof=0) + 1e-9)
            zs.append(z)
        else:
            zs.append(np.nan)
    snap["z_score"] = zs
    snap["anomaly"] = snap["z_score"].abs() >= 2.0
    return snap.sort_index()

def plot_metric(df_num: pd.DataFrame, col: str):
    fig, ax = plt.subplots(figsize=(6, 3))
    ax.plot(df_num.index, df_num[col])
    ax.set_title(col)
    ax.set_xlabel("Date")
    ax.set_ylabel(col)
    ax.grid(True, alpha=0.3)
    st.pyplot(fig, use_container_width=True)
    # Save to bytes for PDF
    buf = io.BytesIO()
    fig.savefig(buf, format="png", bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    return buf

def ai_summary_from_kpis(snap_df: pd.DataFrame, notes: str = ""):
    if client is None:
        return "AI summary disabled or missing API key."
    # Build a compact table-like text
    lines = []
    for idx, row in snap_df.iterrows():
        line = f"{idx}: latest={row['latest']:.3g}, change={row['change']:.3g}, pct_change={row['pct_change']:.2f}%"
        if row.get("anomaly", False):
            line += " (anomaly)"
        lines.append(line)
    kpi_text = "\n".join(lines)
    prompt = f"""You are a helpful analytics copilot.
We have SaaS KPIs with their latest values and changes. Write an executive summary (5–8 bullets),
plain English, no jargon. Call out growth/decline, likely causes, and one concise next action per metric.

Optional context/notes: {notes}

KPIs (name: latest, change, pct_change, anomaly?):
{kpi_text}
"""
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            temperature=0.2,
            messages=[
                {"role": "system", "content": "Analyze metrics and produce crisp executive insights."},
                {"role": "user", "content": prompt},
            ],
        )
        return resp.choices[0].message.content.strip()
    except Exception as e:
        return f"(AI summary error) {e}"

def export_pdf(title: str, summary_text: str, chart_images: list[io.BytesIO]):
    buffer = io.BytesIO()
    c = canvas.Canvas(buffer, pagesize=A4)
    width, height = A4
    margin = 40

    # Title
    c.setFont("Helvetica-Bold", 16)
    c.drawString(margin, height - margin - 10, title)
    c.setFont("Helvetica", 9)
    c.drawString(margin, height - margin - 28, time.strftime("Generated on %Y-%m-%d %H:%M"))

    # Summary text (wrap manual)
    y = height - margin - 50
    c.setFont("Helvetica", 11)
    for line in summary_text.split("\n"):
        wrapped = []
        while len(line) > 100:
            wrapped.append(line[:100])
            line = line[100:]
        wrapped.append(line)
        for w in wrapped:
            if y < 120:
                c.showPage(); y = height - margin
                c.setFont("Helvetica", 11)
            c.drawString(margin, y, w)
            y -= 14

    # Charts
    for img in chart_images:
        if y < 260:
            c.showPage(); y = height - margin
        reader = ImageReader(img)
        # fit width
        img_w = width - 2*margin
        img_h = img_w * 0.45
        c.drawImage(reader, margin, y - img_h, width=img_w, height=img_h, preserveAspectRatio=True, mask='auto')
        y -= (img_h + 18)

    c.showPage()
    c.save()
    buffer.seek(0)
    return buffer

# ---------- Main flow ----------
if csv_file is None:
    st.info("Upload a CSV to begin. Include a date column and numeric KPI columns.")
    st.stop()

df_raw = pd.read_csv(csv_file)
st.subheader("Preview")
st.dataframe(df_raw.head(20), use_container_width=True)

df = parse_dates(df_raw, date_col_name.strip() or None)
df = resample_df(df, freq)

# keep numeric columns only (KPIs)
num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
if metric_hint.strip():
    wanted = [c.strip() for c in metric_hint.split(",") if c.strip() in num_cols]
    if wanted:
        num_cols = wanted

if not num_cols:
    st.error("No numeric KPI columns found. Add numeric columns (e.g., revenue, mrr, signups, churn_rate).")
    st.stop()

df_num = df[num_cols].copy()

st.subheader("Charts")
chart_images = []
cols = st.columns(2)
for i, col in enumerate(num_cols):
    with (cols[i % 2]):
        buf = plot_metric(df_num, col)
        chart_images.append(buf)

st.subheader("KPI Snapshot")
snap = compute_kpi_snapshot(df_num)
st.dataframe(snap, use_container_width=True)

st.subheader("AI Executive Summary")
notes = st.text_area("Optional context/notes for the AI (e.g., campaigns, launches, pricing changes):", "")
summary = ai_summary_from_kpis(snap, notes) if ai_on else "AI summary disabled."
st.write(summary)

pdf = export_pdf("AI SaaS Insights — KPI Report", summary, chart_images)
st.download_button("📄 Download PDF Report", data=pdf, file_name="saas_insights_report.pdf", mime="application/pdf")
