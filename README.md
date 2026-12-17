# GenAI Evaluation & Assessment System

A Python research project for automated short-answer grading using classical NLP, machine learning, and GenAI models.

## Retrieval Relevance Definition
A chunk is relevant if it contains information needed to answer the question correctly.

## Project Structure
```text
├── data/
│   ├── raw/
│   └── processed/
├── notebooks/
├── src/
│   └── __init__.py
├── results/
├── prompts/
├── .env
├── .gitignore
├── README.md
└── requirements.txt
```

## Virtual Environment Setup

### 1. Create Virtual Environment
Using `venv` in standard Python:

**Windows (PowerShell / Command Prompt):**
```powershell
python -m venv venv
```

**macOS / Linux:**
```bash
python3 -m venv venv
```

### 2. Activate Virtual Environment

**Windows (PowerShell):**
```powershell
.\venv\Scripts\Activate.ps1
```

**Windows (Command Prompt):**
```cmd
.\venv\Scripts\activate.bat
```

**macOS / Linux:**
```bash
source venv/bin/activate
```

### 3. Install Dependencies
```bash
pip install -r requirements.txt
```

## Presentation Demo (Viva / RQ1 Comparison)

To view the 7-model comparative matrix and individual demo outputs from the viva presentation:

```bash
# Terminal CLI presentation demo
python scripts/demo_presentation.py

# Or via standard demo script
python scripts/demo.py --presentation

# Inspect a specific case (1, 2, or 3)
python scripts/demo_presentation.py --case 2
```

An interactive browser dashboard is also generated at [`results/presentation_demo.html`](results/presentation_demo.html) and detailed in [`docs/DEMO_EXPERIMENT_OUTPUTS.md`](docs/DEMO_EXPERIMENT_OUTPUTS.md).
