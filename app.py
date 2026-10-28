"""
Multi-Agent Research Assistant
================================
A Streamlit web application that orchestrates four specialized AI agents
powered by Google Gemini to generate structured, fact-checked research
reports on any topic.

Pipeline: Researcher → Analyst → Writer → Fact-Checker
"""

import os
import sys
import time
import json
from pathlib import Path

import streamlit as st
from dotenv import load_dotenv

# ── Bootstrap ────────────────────────────────────────────────────────────────
load_dotenv()
sys.path.insert(0, str(Path(__file__).parent))

from utils.pipeline import ResearchPipeline, load_config
from utils.output_formatter import OutputFormatter

# ── Page Config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="Multi-Agent Research Assistant",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── CSS Styling ───────────────────────────────────────────────────────────────
st.markdown("""
<style>
  /* ── Fonts & Base ─────────────────────────── */
  @import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

  html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
  }

  /* ── Background ───────────────────────────── */
  .stApp {
    background: linear-gradient(135deg, #0d0d1a 0%, #0f1629 50%, #0d1a2b 100%);
    min-height: 100vh;
  }

  /* ── Hero Header ──────────────────────────── */
  .hero-header {
    text-align: center;
    padding: 2.5rem 0 1.5rem;
  }
  .hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #7c3aed, #3b82f6, #06b6d4);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    letter-spacing: -0.02em;
    margin-bottom: 0.5rem;
  }
  .hero-subtitle {
    font-size: 1.05rem;
    color: #94a3b8;
    font-weight: 400;
  }

  /* ── Pipeline Stages ──────────────────────── */
  .pipeline-container {
    display: flex;
    align-items: center;
    justify-content: center;
    gap: 0;
    padding: 1.2rem 0;
    margin: 0.5rem 0 1.5rem;
  }
  .pipeline-stage {
    display: flex;
    flex-direction: column;
    align-items: center;
    padding: 0.8rem 1.2rem;
    border-radius: 12px;
    border: 1px solid rgba(255,255,255,0.08);
    background: rgba(255,255,255,0.03);
    min-width: 130px;
    transition: all 0.3s ease;
  }
  .pipeline-stage.active {
    border-color: rgba(124, 58, 237, 0.6);
    background: rgba(124, 58, 237, 0.1);
    box-shadow: 0 0 20px rgba(124, 58, 237, 0.2);
    transform: scale(1.05);
  }
  .pipeline-stage.done {
    border-color: rgba(34, 197, 94, 0.4);
    background: rgba(34, 197, 94, 0.05);
  }
  .stage-icon { font-size: 1.6rem; margin-bottom: 0.3rem; }
  .stage-name {
    font-size: 0.75rem;
    font-weight: 600;
    color: #94a3b8;
    text-transform: uppercase;
    letter-spacing: 0.08em;
  }
  .stage-name.active { color: #a78bfa; }
  .stage-name.done { color: #4ade80; }
  .pipeline-arrow {
    font-size: 1.2rem;
    color: #334155;
    padding: 0 0.4rem;
  }

  /* ── Cards ────────────────────────────────── */
  .glass-card {
    background: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.08);
    border-radius: 16px;
    padding: 1.5rem;
    margin-bottom: 1rem;
    backdrop-filter: blur(10px);
  }
  .agent-card-header {
    display: flex;
    align-items: center;
    gap: 0.8rem;
    margin-bottom: 1rem;
    padding-bottom: 0.75rem;
    border-bottom: 1px solid rgba(255,255,255,0.07);
  }
  .agent-icon { font-size: 1.5rem; }
  .agent-title {
    font-size: 1rem;
    font-weight: 600;
    color: #e2e8f0;
  }
  .agent-subtitle { font-size: 0.8rem; color: #64748b; }

  /* ── Metric Chips ─────────────────────────── */
  .metric-row {
    display: flex;
    gap: 0.75rem;
    flex-wrap: wrap;
    margin: 0.75rem 0;
  }
  .metric-chip {
    background: rgba(255,255,255,0.06);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 0.3rem 0.8rem;
    font-size: 0.8rem;
    color: #cbd5e1;
    font-weight: 500;
  }
  .metric-chip.purple { border-color: rgba(124,58,237,0.4); color: #a78bfa; }
  .metric-chip.blue   { border-color: rgba(59,130,246,0.4); color: #60a5fa; }
  .metric-chip.green  { border-color: rgba(34,197,94,0.4);  color: #4ade80; }
  .metric-chip.yellow { border-color: rgba(234,179,8,0.4);  color: #facc15; }
  .metric-chip.red    { border-color: rgba(239,68,68,0.4);  color: #f87171; }

  /* ── Fact-Check Claims ────────────────────── */
  .claim-card {
    border-radius: 10px;
    padding: 0.8rem 1rem;
    margin: 0.5rem 0;
    border-left: 3px solid;
  }
  .claim-supported {
    background: rgba(34,197,94,0.07);
    border-left-color: #22c55e;
  }
  .claim-uncertain {
    background: rgba(234,179,8,0.07);
    border-left-color: #eab308;
  }
  .claim-unsupported {
    background: rgba(239,68,68,0.07);
    border-left-color: #ef4444;
  }
  .claim-text { font-size: 0.88rem; color: #cbd5e1; margin-bottom: 0.3rem; }
  .claim-meta { font-size: 0.78rem; color: #64748b; }

  /* ── Score Ring ───────────────────────────── */
  .score-display {
    text-align: center;
    padding: 1.5rem;
  }
  .score-grade {
    font-size: 3.5rem;
    font-weight: 700;
    line-height: 1;
  }
  .grade-A { color: #4ade80; }
  .grade-B { color: #a3e635; }
  .grade-C { color: #facc15; }
  .grade-D { color: #f87171; }
  .score-label { font-size: 0.85rem; color: #64748b; margin-top: 0.3rem; }

  /* ── Input & Buttons ──────────────────────── */
  .stTextInput > div > div > input {
    background: rgba(255,255,255,0.05) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    border-radius: 10px !important;
    color: #e2e8f0 !important;
    font-size: 1rem !important;
    padding: 0.75rem 1rem !important;
  }
  .stTextInput > div > div > input:focus {
    border-color: rgba(124,58,237,0.6) !important;
    box-shadow: 0 0 0 3px rgba(124,58,237,0.15) !important;
  }
  .stButton > button {
    background: linear-gradient(135deg, #7c3aed, #3b82f6) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 1rem !important;
    padding: 0.7rem 2rem !important;
    width: 100% !important;
    transition: all 0.2s ease !important;
    box-shadow: 0 4px 15px rgba(124,58,237,0.3) !important;
  }
  .stButton > button:hover {
    transform: translateY(-1px) !important;
    box-shadow: 0 6px 20px rgba(124,58,237,0.4) !important;
  }

  /* ── Sidebar ──────────────────────────────── */
  [data-testid="stSidebar"] {
    background: rgba(255,255,255,0.02) !important;
    border-right: 1px solid rgba(255,255,255,0.06) !important;
  }

  /* ── Expanders ────────────────────────────── */
  .streamlit-expanderHeader {
    background: rgba(255,255,255,0.03) !important;
    border-radius: 8px !important;
    color: #94a3b8 !important;
  }

  /* ── Progress text ────────────────────────── */
  .progress-text {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.82rem;
    color: #64748b;
    padding: 0.5rem;
    background: rgba(0,0,0,0.2);
    border-radius: 6px;
    margin: 0.5rem 0;
  }

  /* ── Tabs ─────────────────────────────────── */
  .stTabs [data-baseweb="tab-list"] {
    gap: 4px;
    background: rgba(255,255,255,0.02);
    border-radius: 10px;
    padding: 4px;
  }
  .stTabs [data-baseweb="tab"] {
    border-radius: 8px !important;
    color: #94a3b8 !important;
    font-weight: 500 !important;
  }
  .stTabs [aria-selected="true"] {
    background: rgba(124,58,237,0.3) !important;
    color: #a78bfa !important;
  }

  /* ── Download buttons ─────────────────────── */
  .stDownloadButton > button {
    background: rgba(255,255,255,0.06) !important;
    border: 1px solid rgba(255,255,255,0.12) !important;
    color: #cbd5e1 !important;
    border-radius: 8px !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1rem !important;
    width: auto !important;
    box-shadow: none !important;
  }
  .stDownloadButton > button:hover {
    background: rgba(124,58,237,0.15) !important;
    border-color: rgba(124,58,237,0.4) !important;
    color: #a78bfa !important;
    transform: none !important;
  }

  /* Scrollbar */
  ::-webkit-scrollbar { width: 6px; }
  ::-webkit-scrollbar-track { background: transparent; }
  ::-webkit-scrollbar-thumb { background: rgba(255,255,255,0.1); border-radius: 3px; }
</style>
""", unsafe_allow_html=True)


# ── Helpers ───────────────────────────────────────────────────────────────────

def render_pipeline_stages(active: str = "", done: list = None):
    """Render the animated pipeline stage tracker."""
    done = done or []
    stages = [
        ("🔍", "Researcher"),
        ("🧠", "Analyst"),
        ("✍️", "Writer"),
        ("🔎", "Fact-Checker"),
    ]
    keys = ["researcher", "analyst", "writer", "fact_checker"]

    parts = []
    for i, ((icon, name), key) in enumerate(zip(stages, keys)):
        if key in done:
            cls = "done"
            name_cls = "done"
        elif key == active:
            cls = "active"
            name_cls = "active"
        else:
            cls = ""
            name_cls = ""

        parts.append(
            f'<div class="pipeline-stage {cls}">'
            f'  <span class="stage-icon">{icon}</span>'
            f'  <span class="stage-name {name_cls}">{name}</span>'
            f'</div>'
        )
        if i < len(stages) - 1:
            parts.append('<span class="pipeline-arrow">→</span>')

    html = f'<div class="pipeline-container">{"".join(parts)}</div>'
    return html


def confidence_bar(score: float, width: int = 100) -> str:
    """Render a small confidence score bar."""
    pct = int(score * 100)
    if score >= 0.8:
        color = "#4ade80"
    elif score >= 0.6:
        color = "#facc15"
    else:
        color = "#f87171"
    return (
        f'<div style="background:rgba(255,255,255,0.08);border-radius:4px;height:5px;width:{width}px;margin-top:4px;">'
        f'<div style="background:{color};border-radius:4px;height:5px;width:{int(width*score)}px;"></div>'
        f'</div>'
    )


def render_researcher_output(data: dict):
    """Render the researcher findings in a structured card layout."""
    st.markdown(f"""
    <div class="glass-card">
      <div class="agent-card-header">
        <span class="agent-icon">🔍</span>
        <div>
          <div class="agent-title">Research Findings</div>
          <div class="agent-subtitle">{data.get('topic', '')}</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    overview = data.get("overview", "")
    if overview:
        st.info(f"**Overview:** {overview}")

    sub_questions = data.get("sub_questions", [])
    for q in sub_questions:
        with st.expander(f"**Q{q.get('id', '')}:** {q.get('question', '')}", expanded=False):
            st.markdown(q.get("findings", ""))

            concepts = q.get("key_concepts", [])
            if concepts:
                chips = "".join(
                    f'<span class="metric-chip blue">{c}</span>' for c in concepts
                )
                st.markdown(f'<div class="metric-row">{chips}</div>', unsafe_allow_html=True)

            conf = q.get("confidence", 0.8)
            st.markdown(
                f'<div class="claim-meta">Confidence: {int(conf*100)}%'
                f'{confidence_bar(conf, 120)}</div>',
                unsafe_allow_html=True,
            )


def render_analyst_output(data: dict):
    """Render the analyst's critical analysis."""
    st.markdown("""
    <div class="glass-card">
      <div class="agent-card-header">
        <span class="agent-icon">🧠</span>
        <div>
          <div class="agent-title">Critical Analysis</div>
          <div class="agent-subtitle">Themes · Contradictions · Gaps</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Key insight callout
    key_insight = data.get("key_insight", "")
    if key_insight:
        st.markdown(
            f'<div class="glass-card" style="border-color:rgba(124,58,237,0.3);">'
            f'<div style="font-size:0.75rem;color:#a78bfa;font-weight:600;text-transform:uppercase;'
            f'letter-spacing:0.1em;margin-bottom:0.5rem;">💡 KEY INSIGHT</div>'
            f'<div style="color:#e2e8f0;font-size:0.95rem;line-height:1.6;">{key_insight}</div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("**📌 Major Themes**")
        for theme in data.get("themes", []):
            with st.expander(theme.get("title", "Theme")):
                st.markdown(theme.get("description", ""))
                st.markdown(f"*Significance:* {theme.get('significance', '')}")

    with col2:
        st.markdown("**⚡ Contradictions & Tensions**")
        contradictions = data.get("contradictions", [])
        if contradictions:
            for c in contradictions:
                st.markdown(
                    f'<div class="claim-card claim-uncertain">'
                    f'<div class="claim-text">{c.get("description", "")}</div>'
                    f'<div class="claim-meta">Between: {c.get("between", "")} | '
                    f'{c.get("resolution", "")}</div>'
                    f'</div>',
                    unsafe_allow_html=True,
                )
        else:
            st.markdown('<div class="claim-meta">No major contradictions found.</div>', unsafe_allow_html=True)

    # Evidence gaps
    gaps = data.get("evidence_gaps", [])
    if gaps:
        st.markdown("**🕳️ Evidence Gaps**")
        for g in gaps:
            st.markdown(f"- {g}")

    # Evidence quality
    eq = data.get("evidence_quality", {})
    if eq:
        score = eq.get("overall_score", 0.75)
        st.markdown(
            f'<div class="metric-row">'
            f'<span class="metric-chip green">Evidence Quality: {int(score*100)}%</span>'
            f'<span class="metric-chip yellow">Weakest: {eq.get("weakest_area", "N/A")}</span>'
            f'</div>'
            f'<div class="claim-meta" style="margin-top:0.4rem;">{eq.get("assessment","")}</div>',
            unsafe_allow_html=True,
        )

    # Verdict
    verdict = data.get("analyst_verdict", "")
    if verdict:
        st.markdown("---")
        st.markdown(f'<div style="color:#94a3b8;font-style:italic;font-size:0.9rem;">📋 Verdict: {verdict}</div>', unsafe_allow_html=True)


def render_writer_output(report_markdown: str, formatter: OutputFormatter, topic: str):
    """Render the written report with download buttons."""
    st.markdown("""
    <div class="glass-card">
      <div class="agent-card-header">
        <span class="agent-icon">✍️</span>
        <div>
          <div class="agent-title">Research Report</div>
          <div class="agent-subtitle">Synthesized narrative from all findings</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown(report_markdown)

    st.markdown("---")
    st.markdown("**📥 Download Report**")
    col1, col2 = st.columns(2)
    with col1:
        md_bytes = formatter.to_markdown_bytes(report_markdown, topic)
        st.download_button(
            label="⬇️ Download Markdown",
            data=md_bytes,
            file_name=f"research_report_{topic[:30].replace(' ','_')}.md",
            mime="text/markdown",
        )
    with col2:
        try:
            pdf_bytes = formatter.to_pdf_bytes(report_markdown, topic)
            st.download_button(
                label="⬇️ Download PDF",
                data=pdf_bytes,
                file_name=f"research_report_{topic[:30].replace(' ','_')}.pdf",
                mime="application/pdf",
            )
        except Exception:
            st.caption("PDF generation unavailable")


def render_fact_checker_output(data: dict):
    """Render the fact-checker's assessment with visual claim cards."""
    overall = data.get("overall_credibility", {})
    grade = overall.get("grade", "B")
    score = overall.get("score", 0.75)

    st.markdown("""
    <div class="glass-card">
      <div class="agent-card-header">
        <span class="agent-icon">🔎</span>
        <div>
          <div class="agent-title">Fact-Check Report</div>
          <div class="agent-subtitle">Claim-by-claim credibility assessment</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)

    # Score display
    col1, col2, col3 = st.columns([1, 1, 2])
    with col1:
        st.markdown(
            f'<div class="score-display">'
            f'<div class="score-grade grade-{grade}">{grade}</div>'
            f'<div class="score-label">Credibility Grade</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col2:
        st.markdown(
            f'<div class="score-display">'
            f'<div class="score-grade grade-{grade}">{int(score*100)}%</div>'
            f'<div class="score-label">Overall Score</div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with col3:
        sup = overall.get("supported_count", 0)
        unc = overall.get("uncertain_count", 0)
        uns = overall.get("unsupported_count", 0)
        st.markdown(
            f'<div class="metric-row" style="margin-top:1.5rem;">'
            f'<span class="metric-chip green">✅ Supported: {sup}</span>'
            f'<span class="metric-chip yellow">⚠️ Uncertain: {unc}</span>'
            f'<span class="metric-chip red">❌ Unsupported: {uns}</span>'
            f'</div>'
            f'<div class="claim-meta" style="margin-top:0.5rem;">{overall.get("summary","")}</div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")

    # Top concern
    concern = data.get("top_concern", "")
    if concern:
        st.warning(f"⚠️ **Top Concern:** {concern}")

    # Strengths
    strengths = data.get("strengths", "")
    if strengths:
        st.success(f"✅ **Strengths:** {strengths}")

    # Claims
    st.markdown("**📋 Claim-by-Claim Review**")
    for claim in data.get("claims_review", []):
        status = claim.get("status", "UNCERTAIN")
        css_class = {
            "SUPPORTED": "claim-supported",
            "UNCERTAIN": "claim-uncertain",
            "UNSUPPORTED": "claim-unsupported",
        }.get(status, "claim-uncertain")
        badge = {"SUPPORTED": "✅", "UNCERTAIN": "⚠️", "UNSUPPORTED": "❌"}.get(status, "❓")

        conf = claim.get("confidence_score", 0.7)
        suggestion = claim.get("suggestion", "")

        st.markdown(
            f'<div class="claim-card {css_class}">'
            f'<div class="claim-text">{badge} <strong>{claim.get("claim","")}</strong></div>'
            f'<div class="claim-meta">{claim.get("reasoning","")}</div>'
            f'{confidence_bar(conf, 150)}'
            f'{"<div class=\'claim-meta\' style=\'margin-top:0.4rem;color:#a78bfa;\'>💡 " + suggestion + "</div>" if suggestion else ""}'
            f'</div>',
            unsafe_allow_html=True,
        )

    # Recommendations
    recs = data.get("recommendations", [])
    if recs:
        st.markdown("**🛠️ Recommendations**")
        for r in recs:
            st.markdown(f"- {r}")


# ── Sidebar ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("""
    <div style="text-align:center;padding:1rem 0;">
      <div style="font-size:2rem;">🔬</div>
      <div style="font-size:1.1rem;font-weight:700;color:#e2e8f0;">Research Assistant</div>
      <div style="font-size:0.75rem;color:#64748b;margin-top:0.2rem;">Multi-Agent AI Pipeline</div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("**⚙️ Configuration**")

    config_path = Path(__file__).parent / "config.yaml"
    cfg = load_config(str(config_path))

    model_choice = st.selectbox(
        "Gemini Model",
        ["gemini-1.5-flash", "gemini-1.5-pro", "gemini-2.0-flash-exp"],
        index=0,
        help="Flash is faster and free-tier friendly. Pro is more capable."
    )
    cfg["gemini"]["model"] = model_choice

    num_questions = st.slider("Sub-Questions", 4, 8, 6,
        help="How many sub-questions the Researcher generates")
    cfg["agents"]["researcher"]["num_subquestions"] = num_questions

    show_raw = st.checkbox("Show Raw JSON outputs", value=False,
        help="Display raw agent JSON for debugging")

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.78rem;color:#475569;line-height:1.6;">
    <strong style="color:#64748b;">How it works</strong><br>
    1. 🔍 <strong>Researcher</strong> breaks topic into sub-questions<br>
    2. 🧠 <strong>Analyst</strong> finds themes & contradictions<br>
    3. ✍️ <strong>Writer</strong> crafts the full report<br>
    4. 🔎 <strong>Fact-Checker</strong> reviews every claim
    </div>
    """, unsafe_allow_html=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-size:0.72rem;color:#334155;text-align:center;">
    Powered by Google Gemini API<br>
    NLP Project — 2024
    </div>
    """, unsafe_allow_html=True)


# ── Main App ──────────────────────────────────────────────────────────────────
st.markdown("""
<div class="hero-header">
  <div class="hero-title">🔬 Multi-Agent Research Assistant</div>
  <div class="hero-subtitle">
    Four specialized AI agents collaborate to deliver deep, fact-checked research on any topic
  </div>
</div>
""", unsafe_allow_html=True)

# Input section
col_input, col_btn = st.columns([4, 1])
with col_input:
    topic = st.text_input(
        "Research Topic",
        placeholder="e.g. The impact of quantum computing on cybersecurity",
        label_visibility="collapsed",
    )
with col_btn:
    run_btn = st.button("🚀 Research", use_container_width=True)

# Example topics
example_topics = [
    "The future of nuclear fusion energy",
    "CRISPR gene editing ethics",
    "Dark matter and dark energy",
    "AI consciousness and sentience",
    "Antibiotic resistance crisis",
]
st.markdown(
    '<div style="font-size:0.8rem;color:#475569;margin-top:0.3rem;">Examples: '
    + " · ".join(f'<span style="color:#7c3aed;cursor:pointer;">{t}</span>' for t in example_topics)
    + "</div>",
    unsafe_allow_html=True,
)

# ── Run Pipeline ──────────────────────────────────────────────────────────────
if run_btn and topic.strip():
    # Initialize state
    pipeline_placeholder = st.empty()
    status_placeholder = st.empty()

    done_stages = []
    active_stage = "researcher"

    pipeline_placeholder.markdown(
        render_pipeline_stages(active="researcher", done=[]),
        unsafe_allow_html=True,
    )

    formatter = OutputFormatter()

    try:
        pipeline = ResearchPipeline(cfg)
    except EnvironmentError as e:
        st.error(f"🔑 {e}")
        st.stop()

    # Stage tracking
    research_data = {}
    analysis_data = {}
    report_markdown = ""
    fact_check_data = {}
    timings = {}

    # ── Stage 1: Researcher ───────────────────────────────────────────────────
    with st.spinner(""):
        status_placeholder.markdown(
            '<div class="progress-text">🔍 Researcher Agent — Decomposing topic and gathering findings...</div>',
            unsafe_allow_html=True,
        )
        pipeline_placeholder.markdown(
            render_pipeline_stages(active="researcher", done=[]),
            unsafe_allow_html=True,
        )
        t0 = time.time()
        research_data = pipeline.researcher.run(topic)
        timings["researcher"] = time.time() - t0
        done_stages.append("researcher")

    # ── Stage 2: Analyst ──────────────────────────────────────────────────────
    pipeline_placeholder.markdown(
        render_pipeline_stages(active="analyst", done=done_stages),
        unsafe_allow_html=True,
    )
    with st.spinner(""):
        status_placeholder.markdown(
            '<div class="progress-text">🧠 Analyst Agent — Identifying themes, contradictions, and evidence gaps...</div>',
            unsafe_allow_html=True,
        )
        t0 = time.time()
        analysis_data = pipeline.analyst.run(research_data)
        timings["analyst"] = time.time() - t0
        done_stages.append("analyst")

    # ── Stage 3: Writer ───────────────────────────────────────────────────────
    pipeline_placeholder.markdown(
        render_pipeline_stages(active="writer", done=done_stages),
        unsafe_allow_html=True,
    )
    with st.spinner(""):
        status_placeholder.markdown(
            '<div class="progress-text">✍️ Writer Agent — Synthesizing findings into a structured report...</div>',
            unsafe_allow_html=True,
        )
        t0 = time.time()
        report_markdown = pipeline.writer.run(research_data, analysis_data)
        timings["writer"] = time.time() - t0
        done_stages.append("writer")

    # ── Stage 4: Fact-Checker ─────────────────────────────────────────────────
    pipeline_placeholder.markdown(
        render_pipeline_stages(active="fact_checker", done=done_stages),
        unsafe_allow_html=True,
    )
    with st.spinner(""):
        status_placeholder.markdown(
            '<div class="progress-text">🔎 Fact-Checker Agent — Reviewing claims and computing credibility score...</div>',
            unsafe_allow_html=True,
        )
        t0 = time.time()
        fact_check_data = pipeline.fact_checker.run(report_markdown)
        timings["fact_checker"] = time.time() - t0
        done_stages.append("fact_checker")

    # All done
    pipeline_placeholder.markdown(
        render_pipeline_stages(active="", done=done_stages),
        unsafe_allow_html=True,
    )
    total = sum(timings.values())
    status_placeholder.markdown(
        f'<div class="progress-text">✅ Pipeline complete in {total:.1f}s — '
        f'Researcher: {timings["researcher"]:.1f}s | '
        f'Analyst: {timings["analyst"]:.1f}s | '
        f'Writer: {timings["writer"]:.1f}s | '
        f'Fact-Checker: {timings["fact_checker"]:.1f}s</div>',
        unsafe_allow_html=True,
    )

    st.markdown("---")

    # ── Tabbed Results ────────────────────────────────────────────────────────
    tab1, tab2, tab3, tab4 = st.tabs([
        "🔍 Research", "🧠 Analysis", "✍️ Report", "🔎 Fact-Check"
    ])

    with tab1:
        render_researcher_output(research_data)
        if show_raw:
            with st.expander("📄 Raw JSON"):
                st.json(research_data)

    with tab2:
        render_analyst_output(analysis_data)
        if show_raw:
            with st.expander("📄 Raw JSON"):
                st.json(analysis_data)

    with tab3:
        render_writer_output(report_markdown, formatter, topic)

    with tab4:
        render_fact_checker_output(fact_check_data)
        if show_raw:
            with st.expander("📄 Raw JSON"):
                st.json(fact_check_data)

elif run_btn and not topic.strip():
    st.warning("⚠️ Please enter a research topic before clicking Research.")

else:
    # Landing state — show pipeline diagram
    st.markdown(
        render_pipeline_stages(active="", done=[]),
        unsafe_allow_html=True,
    )
    st.markdown("""
    <div style="text-align:center;padding:3rem 2rem;color:#475569;">
      <div style="font-size:3rem;margin-bottom:1rem;">🧪</div>
      <div style="font-size:1.1rem;font-weight:500;color:#64748b;">Enter a topic above to begin your research</div>
      <div style="font-size:0.85rem;margin-top:0.5rem;">
        The AI pipeline will automatically research, analyze, write, and fact-check your topic
      </div>
    </div>
    """, unsafe_allow_html=True)
