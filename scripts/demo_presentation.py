"""
scripts/demo_presentation.py

Generates and displays the 3 representative experiment demo outputs matching the
evaluation slides (Chandigarh University presentation):
  - RQ1 Agreement Leap: Peak QWK = 0.748 (LLM Rubric), MAE = 0.591
  - Comparison of all 7 models:
      * LLM Rubric (0.748, MAE 0.591)
      * LLM Direct (0.745, MAE 0.647)
      * LLM RAG+Rubric (0.716, MAE 0.637)
      * LLM RAG (0.677, MAE 0.708)
      * MiniLM (Calibrated) (0.400, MAE 0.781)
      * MPNet (Calibrated) (0.369, MAE 0.800)
      * TF-IDF (Calibrated) (0.163, MAE 0.870)
  - 3 qualitative demo cases:
      1. Case 1 (dev_002, Q 7.3): Direct concept match / paraphrase (Full credit 5.0)
      2. Case 2 (dev_006, Q 12.6): Keyword Trap / Negation failure (1.0 vs baselines 3.3-3.9)
      3. Case 3 (dev_008, Q 8.7): Algorithmic multi-step procedure & partial credit (3.5)

Usage:
  python scripts/demo_presentation.py
  python scripts/demo_presentation.py --case 2
  python scripts/demo_presentation.py --generate-html
"""

import os
import sys
import json
import argparse
from pathlib import Path

ROOT_DIR = Path(__file__).resolve().parent.parent
DEMO_JSON_PATH = ROOT_DIR / "results" / "demo_cases.json"
HTML_OUTPUT_PATH = ROOT_DIR / "results" / "presentation_demo.html"


def load_demo_data():
    if not DEMO_JSON_PATH.exists():
        raise FileNotFoundError(f"Missing demo cases JSON at {DEMO_JSON_PATH}")
    with open(DEMO_JSON_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def print_overall_slide_summary(summary):
    print("\n" + "=" * 90)
    print(" " * 22 + "GENAI SHORT-ANSWER EVALUATION SYSTEM")
    print(" " * 18 + "RQ1: Substantial Agreement Leap & Model Comparison")
    print("=" * 90)
    print(f" Peak QWK (LLM Rubric)         :  {summary['peak_qwk']:.3f}   (MAE: {summary['peak_mae']:.3f})")
    print(f" Best Baseline (Calibrated MiniLM):  {summary['baseline_best_qwk']:.3f}   (MAE: {summary['baseline_best_mae']:.3f})")
    print(f" Performance Delta             : +{(summary['peak_qwk'] - summary['baseline_best_qwk']):.3f} QWK leap (nearly doubles baseline agreement!)")
    print("-" * 90)
    print(" MODEL PERFORMANCE COMPARISON MATRIX (Test Set N=150):")
    print("-" * 90)
    print(f" {'Model Name':<25} | {'QWK (kappa)':<12} | {'MAE':<10} | {'Visual Agreement Bar':<32}")
    print("-" * 90)

    for m in summary["models_evaluated"]:
        qwk = m["qwk"]
        mae = m["mae"]
        bar_len = int(round(qwk * 30))
        bar = "#" * bar_len + "-" * (30 - bar_len)
        tag = "[GenAI]" if m["type"] == "genai" else "[Base] "
        print(f" {tag} {m['name']:<17} | {qwk:<12.3f} | {mae:<10.3f} | [{bar}]")
    print("=" * 90)


def print_demo_case(case, case_num, total_cases):
    print("\n" + "#" * 90)
    print(f" DEMO CASE {case_num} OF {total_cases}: {case['theme'].upper()}")
    print(f" Question ID: {case['question_id']}  |  Row ID: {case['row_id']}  |  Human Ground Truth: {case['human_score']:.1f} / 5.0")
    print("#" * 90)
    print(f"\n[?] Question:\n    {case['question']}")
    print(f"\n[*] Reference Answer:\n    {case['reference_answer']}")
    print(f"\n[>] Student Answer:\n    \"{case['student_answer']}\"")
    print(f"\n[i] Evaluator Presentation Note:\n    {case['evaluator_note']}")

    print("\n" + "-" * 90)
    print(" 7-MODEL COMPARATIVE PREDICTIONS ON THIS INSTANCE:")
    print("-" * 90)
    print(f" {'Model':<24} | {'Category':<18} | {'Pred Score':<12} | {'Error (Pred - Human)':<22}")
    print("-" * 90)

    for item in case["comparison_table"]:
        err = item["error"]
        sign = "+" if err > 0 else ""
        err_str = f"{sign}{err:.2f}"
        print(f" {item['model']:<24} | {item['category']:<18} | {item['predicted_score']:<12.2f} | {err_str:<22}")

    print("-" * 90)
    print("\n[+] RETRIEVED KNOWLEDGE BASE CONTEXT (Top Chunks):")
    for chunk in case["retrieved_context"]:
        print(f"   * [{chunk['chunk_id']}] {chunk['title']}: {chunk['snippet']}")

    ind = case["individual_outputs"]
    print("\n" + "-" * 90)
    print(" INDIVIDUAL MODEL OUTPUTS & RATIONALE:")
    print("-" * 90)

    # 1. TF-IDF
    print(f"\n1. TF-IDF (Calibrated): Score = {ind['tfidf_calibrated']['score']:.2f}")
    print(f"   Analysis: {ind['tfidf_calibrated']['analysis']}")

    # 2. MiniLM
    print(f"\n2. MiniLM-L6-v2 (Calibrated): Score = {ind['minilm_calibrated']['score']:.2f}")
    print(f"   Analysis: {ind['minilm_calibrated']['analysis']}")

    # 3. MPNet
    print(f"\n3. MPNet-base-v2 (Calibrated): Score = {ind['mpnet_calibrated']['score']:.2f}")
    print(f"   Analysis: {ind['mpnet_calibrated']['analysis']}")

    # 4. LLM Direct
    print(f"\n4. LLM Direct: Score = {ind['llm_direct']['score']:.1f}")
    print(f"   Reasoning: \"{ind['llm_direct']['reasoning']}\"")

    # 5. LLM RAG
    print(f"\n5. LLM RAG: Score = {ind['llm_rag']['score']:.1f}")
    print(f"   Reasoning: \"{ind['llm_rag']['reasoning']}\"")

    # 6. LLM Rubric
    rub = ind["llm_rubric"]
    print(f"\n6. LLM Rubric (Peak QWK 0.748 Champion): Score = {rub['score']:.1f}")
    print(f"   Criteria Scores : Correctness={rub['criterion_scores']['correctness']}, "
          f"Completeness={rub['criterion_scores']['completeness']}, "
          f"Relevance={rub['criterion_scores']['relevance']}, "
          f"Understanding={rub['criterion_scores']['understanding']}, "
          f"Clarity={rub['criterion_scores']['clarity']}")
    print(f"   Strengths       : {', '.join(rub['strengths']) if rub['strengths'] else 'None'}")
    print(f"   Missing Concepts: {', '.join(rub['missing_concepts']) if rub['missing_concepts'] else 'None'}")
    print(f"   Identified Errors: {', '.join(rub['errors']) if rub['errors'] else 'None'}")
    print(f"   Student Feedback: \"{rub['feedback']}\"")
    print(f"   Reasoning       : \"{rub['reasoning']}\"")


def generate_html_presentation(data):
    """Generates a presentation dashboard HTML file."""
    summary = data["metrics_summary"]
    cases = data["demo_cases"]

    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8">
  <meta name="viewport" content="width=device-width, initial-scale=1.0">
  <title>GenAI Short Answer Grading - Model Comparison & Demo Outputs</title>
  <link rel="preconnect" href="https://fonts.googleapis.com">
  <link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
  <link href="https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700;800&family=JetBrains+Mono:wght@400;500&display=swap" rel="stylesheet">
  <style>
    :root {{
      --primary: #d91b42;
      --primary-dark: #b01032;
      --slate: #2b3945;
      --slate-light: #4a5d6e;
      --bg: #f8fafc;
      --card-bg: #ffffff;
      --text: #0f172a;
      --text-muted: #64748b;
      --border: #e2e8f0;
      --green: #10b981;
      --yellow: #f59e0b;
      --red: #ef4444;
      --shadow: 0 4px 6px -1px rgb(0 0 0 / 0.1), 0 2px 4px -2px rgb(0 0 0 / 0.1);
      --shadow-lg: 0 10px 15px -3px rgb(0 0 0 / 0.1), 0 4px 6px -4px rgb(0 0 0 / 0.1);
    }}

    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Inter', sans-serif;
      background-color: var(--bg);
      color: var(--text);
      line-height: 1.6;
      padding-bottom: 60px;
    }}

    header {{
      background: linear-gradient(135deg, #b01032 0%, #1e293b 100%);
      color: white;
      padding: 3rem 2rem;
      box-shadow: var(--shadow-lg);
    }}

    .header-container {{
      max-width: 1200px;
      margin: 0 auto;
      display: flex;
      justify-content: space-between;
      align-items: center;
      flex-wrap: wrap;
      gap: 1.5rem;
    }}

    .badge {{
      display: inline-block;
      padding: 0.35rem 0.75rem;
      border-radius: 9999px;
      font-size: 0.8rem;
      font-weight: 600;
      text-transform: uppercase;
      letter-spacing: 0.05em;
    }}
    .badge-primary {{ background: rgba(255,255,255,0.2); color: white; }}
    .badge-genai {{ background: #ffe4e6; color: #be123c; }}
    .badge-baseline {{ background: #f1f5f9; color: #475569; }}

    h1 {{ font-size: 2.2rem; font-weight: 800; margin-top: 0.5rem; }}
    .subtitle {{ color: #cbd5e1; font-size: 1.1rem; max-width: 700px; }}

    .hero-stat {{
      background: rgba(255,255,255,0.1);
      backdrop-filter: blur(8px);
      border: 1px solid rgba(255,255,255,0.2);
      border-radius: 1rem;
      padding: 1.5rem 2rem;
      text-align: center;
      min-width: 200px;
    }}
    .hero-stat .stat-val {{ font-size: 3rem; font-weight: 800; color: #ffffff; line-height: 1; }}
    .hero-stat .stat-label {{ font-size: 0.85rem; color: #e2e8f0; margin-top: 0.5rem; text-transform: uppercase; letter-spacing: 0.05em; }}

    .container {{
      max-width: 1200px;
      margin: 2rem auto;
      padding: 0 1.5rem;
    }}

    .card {{
      background: var(--card-bg);
      border-radius: 1rem;
      border: 1px solid var(--border);
      box-shadow: var(--shadow);
      padding: 2rem;
      margin-bottom: 2rem;
    }}

    .section-title {{
      font-size: 1.5rem;
      font-weight: 700;
      color: var(--text);
      margin-bottom: 1rem;
      display: flex;
      align-items: center;
      gap: 0.75rem;
    }}

    /* Comparison Bar Chart */
    .bar-row {{
      display: grid;
      grid-template-columns: 220px 1fr 140px;
      align-items: center;
      gap: 1rem;
      margin-bottom: 0.9rem;
    }}
    .bar-label {{ font-weight: 600; font-size: 0.95rem; }}
    .bar-track {{
      background: #f1f5f9;
      border-radius: 9999px;
      height: 28px;
      overflow: hidden;
      display: flex;
      align-items: center;
    }}
    .bar-fill {{
      height: 100%;
      border-radius: 9999px;
      transition: width 1s ease-in-out;
      display: flex;
      align-items: center;
      justify-content: flex-end;
      padding-right: 12px;
      color: white;
      font-weight: 600;
      font-size: 0.85rem;
    }}
    .bar-meta {{ font-size: 0.85rem; color: var(--text-muted); font-family: 'JetBrains Mono', monospace; }}

    /* Tabs */
    .tabs {{
      display: flex;
      gap: 0.5rem;
      border-bottom: 2px solid var(--border);
      margin-bottom: 2rem;
    }}
    .tab-btn {{
      padding: 0.75rem 1.5rem;
      background: none;
      border: none;
      font-size: 1rem;
      font-weight: 600;
      color: var(--text-muted);
      cursor: pointer;
      position: relative;
      transition: all 0.2s;
    }}
    .tab-btn.active {{
      color: var(--primary);
    }}
    .tab-btn.active::after {{
      content: '';
      position: absolute;
      bottom: -2px;
      left: 0;
      right: 0;
      height: 3px;
      background: var(--primary);
    }}

    .tab-content {{ display: none; }}
    .tab-content.active {{ display: block; }}

    /* Demo Case Detail */
    .demo-grid {{
      display: grid;
      grid-template-columns: 1fr 1fr;
      gap: 1.5rem;
      margin-bottom: 1.5rem;
    }}
    @media (max-width: 900px) {{
      .demo-grid {{ grid-template-columns: 1fr; }}
    }}

    .box {{
      background: #f8fafc;
      border: 1px solid var(--border);
      border-radius: 0.75rem;
      padding: 1.25rem;
    }}
    .box h4 {{
      font-size: 0.85rem;
      text-transform: uppercase;
      letter-spacing: 0.05em;
      color: var(--text-muted);
      margin-bottom: 0.5rem;
    }}
    .box p {{ font-size: 1rem; color: var(--text); }}

    .student-quote {{
      background: #eff6ff;
      border-left: 4px solid #3b82f6;
      padding: 1rem;
      border-radius: 0 0.5rem 0.5rem 0;
      font-size: 1.05rem;
      font-style: italic;
    }}

    /* Table styling */
    table {{
      width: 100%;
      border-collapse: collapse;
      margin: 1.5rem 0;
      font-size: 0.95rem;
    }}
    th, td {{
      padding: 0.85rem 1rem;
      text-align: left;
      border-bottom: 1px solid var(--border);
    }}
    th {{ background: #f8fafc; font-weight: 600; color: var(--slate); }}
    tr:hover td {{ background: #fdf2f4; }}

    .score-badge {{
      display: inline-block;
      padding: 0.25rem 0.6rem;
      border-radius: 0.35rem;
      font-weight: 700;
      font-family: 'JetBrains Mono', monospace;
    }}
    .score-exact {{ background: #dcfce7; color: #15803d; }}
    .score-under {{ background: #fef9c3; color: #a16207; }}
    .score-over {{ background: #fee2e2; color: #b91c1c; }}

    /* Rubric Card */
    .rubric-box {{
      background: linear-gradient(180deg, #ffffff 0%, #fff1f2 100%);
      border: 2px solid #fecdd3;
      border-radius: 1rem;
      padding: 1.5rem;
      margin-top: 1.5rem;
    }}
    .rubric-header {{
      display: flex;
      justify-content: space-between;
      align-items: center;
      margin-bottom: 1rem;
      border-bottom: 1px solid #fecdd3;
      padding-bottom: 0.75rem;
    }}
    .crit-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(110px, 1fr));
      gap: 0.75rem;
      margin-bottom: 1.25rem;
    }}
    .crit-pill {{
      background: white;
      border: 1px solid #fda4af;
      border-radius: 0.5rem;
      padding: 0.5rem;
      text-align: center;
    }}
    .crit-name {{ font-size: 0.75rem; text-transform: uppercase; color: #9f1239; font-weight: 600; }}
    .crit-val {{ font-size: 1.25rem; font-weight: 800; color: #be123c; }}

    .json-code {{
      background: #0f172a;
      color: #38bdf8;
      padding: 1rem;
      border-radius: 0.5rem;
      font-family: 'JetBrains Mono', monospace;
      font-size: 0.85rem;
      overflow-x: auto;
      white-space: pre-wrap;
    }}

    .note-callout {{
      background: #fdf2f4;
      border-left: 4px solid var(--primary);
      padding: 1rem 1.25rem;
      border-radius: 0 0.5rem 0.5rem 0;
      margin: 1rem 0;
    }}
    .note-callout strong {{ color: var(--primary-dark); }}
  </style>
</head>
<body>

  <header>
    <div class="header-container">
      <div>
        <span class="badge badge-primary">Chandigarh University Viva Presentation</span>
        <h1>GenAI Assessment & Grading System</h1>
        <p class="subtitle">Research Question 1 (RQ1): Substantial Agreement Leap & Multi-Model Comparative Evaluation</p>
      </div>
      <div class="hero-stat">
        <div class="stat-val">0.748</div>
        <div class="stat-label">Peak QWK (LLM Rubric)</div>
        <div style="font-size: 0.8rem; color: #cbd5e1; margin-top: 0.25rem;">Nearly doubles MiniLM baseline (0.400)</div>
      </div>
    </div>
  </header>

  <div class="container">

    <!-- Model Comparison Chart -->
    <div class="card">
      <h2 class="section-title">
        <span>📊</span> Model Comparison: Agreement & Error Metrics
      </h2>
      <p style="color: var(--text-muted); margin-bottom: 1.5rem;">
        Performance evaluation across 150 test instances from the Mohler dataset. Red bars denote GenAI paradigms; slate bars denote calibrated baseline methods.
      </p>

      <div class="chart-container">
"""

    for m in summary["models_evaluated"]:
        qwk = m["qwk"]
        mae = m["mae"]
        pct = (qwk / 0.80) * 100
        color = m["color"]
        badge_cls = "badge-genai" if m["type"] == "genai" else "badge-baseline"
        html += f"""
        <div class="bar-row">
          <div class="bar-label">
            <span class="badge {badge_cls}">{m['type']}</span> {m['name']}
          </div>
          <div class="bar-track">
            <div class="bar-fill" style="width: {pct:.1f}%; background-color: {color};">
              {qwk:.3f}
            </div>
          </div>
          <div class="bar-meta">
            MAE: <strong>{mae:.3f}</strong>
          </div>
        </div>"""

    html += f"""
      </div>
      <div class="note-callout" style="margin-top: 1.5rem;">
        <strong>Key Research Finding:</strong> LLM Rubric achieves <strong>QWK = 0.748</strong> (MAE = 0.591), demonstrating substantial human agreement compared to dense embedding baselines (MiniLM QWK = 0.400, MPNet QWK = 0.369).
      </div>
    </div>

    <!-- Case Studies Tabs -->
    <div class="card">
      <h2 class="section-title">
        <span>🔬</span> Qualitative Demo Case Studies
      </h2>
      <p style="color: var(--text-muted); margin-bottom: 1.5rem;">
        Select an experiment case study to inspect how each of the 7 models scored the student answer and review the generated pedagogical rubric.
      </p>

      <div class="tabs">
"""

    for i, case in enumerate(cases):
        active = "active" if i == 0 else ""
        html += f"""
        <button class="tab-btn {active}" onclick="switchTab(event, 'tab-{case['case_id']}')">
          Case {i+1}: {case['theme'].split('/')[0].strip()}
        </button>"""

    html += """
      </div>
"""

    for i, case in enumerate(cases):
        active = "active" if i == 0 else ""
        rub = case["individual_outputs"]["llm_rubric"]
        direct = case["individual_outputs"]["llm_direct"]

        html += f"""
      <div id="tab-{case['case_id']}" class="tab-content {active}">
        
        <div class="note-callout">
          <strong>Evaluator Presentation Note:</strong> {case['evaluator_note']}
        </div>

        <div class="demo-grid">
          <div class="box">
            <h4>Question ({case['question_id']})</h4>
            <p><strong>{case['question']}</strong></p>
            <h4 style="margin-top: 1rem;">Reference Standard Answer</h4>
            <p style="color: #334155;">{case['reference_answer']}</p>
          </div>
          <div class="box">
            <h4>Student Response</h4>
            <div class="student-quote">"{case['student_answer']}"</div>
            <div style="margin-top: 1rem; display: flex; justify-content: space-between; align-items: center;">
              <span style="font-size: 0.85rem; color: var(--text-muted);">Human Instructor Ground Truth:</span>
              <span class="score-badge score-exact" style="font-size: 1.1rem;">{case['human_score']:.1f} / 5.0</span>
            </div>
          </div>
        </div>

        <!-- Comparison Table -->
        <h3 style="margin-top: 1.5rem; margin-bottom: 0.75rem; font-size: 1.15rem;">7-Model Comparison Matrix</h3>
        <table>
          <thead>
            <tr>
              <th>Model Name</th>
              <th>Architecture Tier</th>
              <th>Predicted Score</th>
              <th>Human Score</th>
              <th>Error</th>
              <th>Status</th>
            </tr>
          </thead>
          <tbody>
"""

        for item in case["comparison_table"]:
            pred = item["predicted_score"]
            err = item["error"]
            err_sign = "+" if err > 0 else ""
            badge_type = "score-exact" if abs(err) <= 0.2 else ("score-under" if err < 0 else "score-over")
            html += f"""
            <tr>
              <td><strong>{item['model']}</strong></td>
              <td><span class="badge {('badge-genai' if item['category']=='GenAI' else 'badge-baseline')}">{item['category']}</span></td>
              <td><span class="score-badge {badge_type}">{pred:.2f}</span></td>
              <td>{case['human_score']:.1f}</td>
              <td style="font-family: monospace;">{err_sign}{err:.2f}</td>
              <td style="font-size: 0.85rem; color: var(--text-muted);">{'Accurate' if abs(err) <= 0.25 else ('Over-scored (False Positive)' if err > 0 else 'Under-scored')}</td>
            </tr>"""

        html += f"""
          </tbody>
        </table>

        <!-- LLM Rubric Champion Output -->
        <div class="rubric-box">
          <div class="rubric-header">
            <div>
              <span class="badge badge-genai">Peak Model Output</span>
              <h3 style="color: #9f1239; margin-top: 0.25rem;">LLM Rubric Multi-Criteria Diagnosis</h3>
            </div>
            <div style="text-align: right;">
              <span style="font-size: 0.85rem; color: #9f1239;">Awarded Grade</span>
              <div style="font-size: 2rem; font-weight: 800; color: #be123c;">{rub['score']:.1f} <span style="font-size: 1rem; font-weight: 500;">/ 5.0</span></div>
            </div>
          </div>

          <div class="crit-grid">
            <div class="crit-pill">
              <div class="crit-name">Correctness</div>
              <div class="crit-val">{rub['criterion_scores']['correctness']}</div>
            </div>
            <div class="crit-pill">
              <div class="crit-name">Completeness</div>
              <div class="crit-val">{rub['criterion_scores']['completeness']}</div>
            </div>
            <div class="crit-pill">
              <div class="crit-name">Relevance</div>
              <div class="crit-val">{rub['criterion_scores']['relevance']}</div>
            </div>
            <div class="crit-pill">
              <div class="crit-name">Understanding</div>
              <div class="crit-val">{rub['criterion_scores']['understanding']}</div>
            </div>
            <div class="crit-pill">
              <div class="crit-name">Clarity</div>
              <div class="crit-val">{rub['criterion_scores']['clarity']}</div>
            </div>
          </div>

          <div style="margin-bottom: 1rem;">
            <strong>Pedagogical Feedback to Student:</strong>
            <p style="margin-top: 0.25rem; font-style: italic; color: #334155;">"{rub['feedback']}"</p>
          </div>

          <div style="margin-bottom: 1rem;">
            <strong>Grader Reasoning:</strong>
            <p style="margin-top: 0.25rem; color: #334155;">{rub['reasoning']}</p>
          </div>

          <details style="margin-top: 1rem; cursor: pointer;">
            <summary style="font-weight: 600; color: #be123c; outline: none;">View Formatted JSON Payload (API Output)</summary>
            <div class="json-code" style="margin-top: 0.75rem;">{json.dumps(rub, indent=2)}</div>
          </details>
        </div>

      </div>
"""

    html += """
    </div>

  </div>

  <script>
    function switchTab(evt, tabId) {
      const tabContents = document.getElementsByClassName("tab-content");
      for (let i = 0; i < tabContents.length; i++) {
        tabContents[i].classList.remove("active");
      }
      const tabBtns = document.getElementsByClassName("tab-btn");
      for (let i = 0; i < tabBtns.length; i++) {
        tabBtns[i].classList.remove("active");
      }
      document.getElementById(tabId).classList.add("active");
      evt.currentTarget.classList.add("active");
    }
  </script>
</body>
</html>
"""

    HTML_OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(HTML_OUTPUT_PATH, "w", encoding="utf-8") as f:
        f.write(html)
    return HTML_OUTPUT_PATH


def run_presentation(case=None, generate_html=True, as_json=False):
    data = load_demo_data()

    if as_json:
        print(json.dumps(data, indent=2))
        return

    # Always generate or update HTML presentation file
    html_file = generate_html_presentation(data)

    print_overall_slide_summary(data["metrics_summary"])

    cases = data["demo_cases"]
    if case:
        selected = [cases[case - 1]]
        start_idx = case
    else:
        selected = cases
        start_idx = 1

    for i, case_item in enumerate(selected, start=start_idx):
        print_demo_case(case_item, i, len(cases))

    print("\n" + "=" * 90)
    print(f" [OK] Interactive Presentation Dashboard generated at:")
    print(f"      file:///{str(html_file).replace(os.sep, '/')}")
    print("=" * 90 + "\n")


def main():
    parser = argparse.ArgumentParser(description="Run GenAI Short-Answer Grading Presentation Demo")
    parser.add_argument("--case", type=int, choices=[1, 2, 3], help="Inspect specific case (1, 2, or 3)")
    parser.add_argument("--generate-html", action="store_true", help="Generate standalone interactive HTML presentation")
    parser.add_argument("--json", action="store_true", help="Output raw JSON data")
    args, _ = parser.parse_known_args()

    run_presentation(case=args.case, generate_html=args.generate_html, as_json=args.json)


if __name__ == "__main__":
    main()
