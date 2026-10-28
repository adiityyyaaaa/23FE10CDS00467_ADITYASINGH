# 🔬 Multi-Agent Research Assistant

> An advanced NLP project that orchestrates **four specialized AI agents** powered by the **Google Gemini API** to produce deep, structured, and fact-checked research reports on any topic.

---

## 🧠 Architecture

The project implements a sequential **multi-agent pipeline** where each agent's output feeds as input to the next:

```
User Query
    │
    ▼
┌─────────────────────┐
│  🔍 RESEARCHER      │  Decomposes the topic into 6 sub-questions
│                     │  and gathers comprehensive findings (JSON)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  🧠 ANALYST         │  Identifies themes, contradictions, evidence
│                     │  gaps, and the key insight (JSON)
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  ✍️  WRITER         │  Synthesizes all findings into a polished
│                     │  Markdown research report
└──────────┬──────────┘
           │
           ▼
┌─────────────────────┐
│  🔎 FACT-CHECKER    │  Reviews each claim, assigns confidence
│                     │  scores, and grades the overall report
└──────────┬──────────┘
           │
           ▼
    Final Graded Report
    (downloadable .md / .pdf)
```

---

## ✨ Features

- **Multi-agent orchestration** — 4 agents with distinct roles and prompts
- **Structured JSON outputs** from Researcher, Analyst, and Fact-Checker agents
- **Beautiful dark-themed Streamlit UI** with animated pipeline stages
- **Real-time progress tracking** during generation
- **Tabbed results view** — explore each agent's output separately
- **Downloadable reports** in Markdown and PDF formats
- **Claim-by-claim fact-checking** with ✅ / ⚠️ / ❌ badges and confidence scores
- **Config-driven** — all agent parameters in `config.yaml`

---

## 📁 Project Structure

```
multi-agent-research/
│
├── app.py                   # Main Streamlit application
├── config.yaml              # All agent and model configuration
├── requirements.txt         # Python dependencies
├── .env                     # API key (not committed to Git)
├── .env.example             # Template for environment variables
│
├── agents/                  # One class per agent
│   ├── __init__.py
│   ├── researcher.py        # ResearcherAgent
│   ├── analyst.py           # AnalystAgent
│   ├── writer.py            # WriterAgent
│   └── fact_checker.py      # FactCheckerAgent
│
├── prompts/                 # System prompts for each agent
│   ├── researcher_prompt.txt
│   ├── analyst_prompt.txt
│   ├── writer_prompt.txt
│   └── fact_checker_prompt.txt
│
└── utils/
    ├── __init__.py
    ├── pipeline.py          # ResearchPipeline orchestrator
    └── output_formatter.py  # Markdown + PDF export
```

---

## 🚀 Setup & Installation

### Prerequisites
- Python 3.10 or higher
- A Google Gemini API key (free tier works)

### 1. Clone the Repository

```bash
git clone <your-repo-url>
cd multi-agent-research
```

### 2. Create a Virtual Environment

```bash
python -m venv venv
source venv/bin/activate      # macOS/Linux
venv\Scripts\activate         # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure Environment

`.env` is **not included in the repo** (it's gitignored to keep your API key private).
Copy the example file and add your key:

```bash
cp .env.example .env
```

Then open `.env` and fill in your key:
```
GEMINI_API_KEY=your_actual_gemini_api_key_here
```

> Get a free API key at [aistudio.google.com](https://aistudio.google.com/apikey)

### 5. Run the App

```bash
streamlit run app.py
```

The app will open at `http://localhost:8501` in your browser.

---

## ⚙️ Configuration

All agent behavior is controlled via [`config.yaml`](config.yaml):

| Parameter | Description | Default |
|-----------|-------------|---------|
| `gemini.model` | Gemini model to use | `gemini-1.5-flash` |
| `gemini.temperature` | Creativity level (0.0–1.0) | `0.75` |
| `agents.researcher.num_subquestions` | Number of sub-questions | `6` |
| `agents.writer.style` | Report writing style | `academic` |
| `agents.fact_checker.strictness` | Fact-checking rigor | `high` |

You can also change the model and sub-question count directly in the app sidebar.

---

## 📝 Prompt Files

Each agent is driven by a dedicated system prompt in the `prompts/` directory:

| File | Agent | Role |
|------|-------|------|
| `researcher_prompt.txt` | Researcher | Encyclopedic research librarian |
| `analyst_prompt.txt` | Analyst | Critical-thinking research analyst |
| `writer_prompt.txt` | Writer | Senior science communicator |
| `fact_checker_prompt.txt` | Fact-Checker | Rigorous journal editor |

---

## 🧪 Example Topics

- *"The future of nuclear fusion energy"*
- *"CRISPR gene editing: promise and ethics"*
- *"The societal impact of large language models"*
- *"Dark matter theories in modern cosmology"*
- *"Antibiotic resistance and the post-antibiotic era"*

---

## 📋 Evaluation Criteria

| Criterion | Implementation |
|-----------|---------------|
| Code Quality | Modular OOP agents, type hints, docstrings, config-driven |
| LLM API Usage | Gemini invoked 4× per query with distinct prompts & structured outputs |
| Prompt File | 4 dedicated prompt files with persona, output format, chain-of-thought |
| Overall Quality | Multi-agent pipeline, beautiful UI, downloadable reports, fact-checking |

---

## 🛠️ Tech Stack

- **LLM**: Google Gemini 1.5 Flash via `google-generativeai`
- **UI**: Streamlit with custom CSS (dark glassmorphism theme)
- **Config**: YAML
- **PDF Export**: fpdf2
- **Environment**: python-dotenv

---

*NLP Project — 2024 | Built with Google Gemini API*
