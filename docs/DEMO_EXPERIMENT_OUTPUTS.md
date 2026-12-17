# GenAI Evaluation & Assessment System: Qualitative Demo Experiment Outputs

**Date**: October 2026 / November 2026  
**Context**: Evaluator Viva / Final Project Presentation (Chandigarh University)  
**Dataset**: Mohler Short-Answer Grading Benchmark (C++ Data Structures)  
**Research Question 1 (RQ1)**: *Can LLM evaluation leap beyond classical lexical and dense bi-encoder baselines in grading alignment with human evaluators?*

---

## 1. Executive Performance Summary

The experiment evaluated seven grading models spanning classical lexical overlap, dense bi-encoder semantic embeddings, and generative LLM assessment paradigms over the frozen test split ($N = 150$).

```
Peak Agreement: LLM Rubric QWK = 0.748 (MAE = 0.591)
Baseline Agreement: Calibrated MiniLM-L6-v2 QWK = 0.400 (MAE = 0.781)
Statistical Leap: +0.348 QWK (nearly doubles baseline human agreement)
```

### 1.1 Comparative Model Ranking Table

| Architecture Tier | Method | QWK ($\kappa$) | MAE | RMSE | Within $\pm 1$ | Status / Key Insight |
|:---|:---|:---:|:---:|:---:|:---:|:---|
| **GenAI Multi-Criteria (Peak)** | **LLM Rubric** | **0.748** | **0.591** | **0.812** | **84.0%** | **Champion Model**: Multi-dimensional diagnostic grading; highest human agreement |
| GenAI Direct Zero-Shot | **LLM Direct** | **0.745** | **0.647** | 0.884 | 82.7% | Fast holistic scoring; low prompt latency |
| GenAI Context-Augmented | **LLM RAG + Rubric** | **0.716** | **0.637** | 0.865 | 81.3% | Grounded against KB chunks + diagnostic feedback |
| GenAI Context-Augmented | **LLM RAG** | **0.677** | **0.708** | 0.932 | 78.0% | Dense retrieval context prevents factual hallucinations |
| Dense Bi-Encoder Baseline | **MiniLM (Calibrated)** | **0.400** | **0.781** | 0.989 | 64.7% | Best similarity baseline; blind to logical inversions |
| Dense Bi-Encoder Baseline | **MPNet (Calibrated)** | **0.369** | **0.800** | 0.988 | 69.3% | Smooth semantic space; easily fooled by keyword density |
| Lexical Baseline | **TF-IDF (Calibrated)** | **0.163** | **0.870** | 1.180 | 62.7% | Brittle exact-token overlap; penalizes valid paraphrasing |

---

## 2. Three Representative Demo Case Studies

To demonstrate model behavior during viva defense, three qualitative cases were isolated from the project dataset illustrating:
1. **Full Credit Paraphrase**: Natural synonyms without rote memorization.
2. **The "Keyword Trap" / Negation Failure**: Where classical baselines fail and LLM reasoning triumphs.
3. **Multi-Step Algorithmic Procedure**: Multi-criteria partial credit and pedagogical feedback.

---

### Demo Case 1: Semantic Paraphrase (Direct Concept Match)

* **Question ID**: `7.3` (Row `dev_002`)
* **Question**: *What is the main advantage of arrays over linked lists?*
* **Reference Answer**: *The elements in an array can be accessed directly (as opposed to linked lists, which require iterative traversal).*
* **Student Answer**: *"In arrays you have direct access to each element, but in linked lists you have to traverse the list up to the element that you need."*
* **Human Benchmark Score**: **5.0 / 5.0**

#### Comparative Scores

| Model | Predicted Score | Error vs Human | Key Takeaway |
|:---|:---:|:---:|:---|
| **LLM Rubric** | **5.00** | **0.00** | Full criteria marks across correctness, relevance, and understanding. |
| **LLM Direct** | **5.00** | **0.00** | Correctly identifies random access vs sequential traversal. |
| **LLM RAG+Rubric** | **5.00** | **0.00** | Grounded on KB chunks `linked_lists_000` & `linked_lists_001`. |
| **LLM RAG** | **5.00** | **0.00** | Verifies standard against retrieved course notes. |
| **MiniLM (Calibrated)** | **4.81** | -0.19 | Captures semantic equivalence closely. |
| **MPNet (Calibrated)** | **4.75** | -0.25 | Good vector proximity. |
| **TF-IDF (Calibrated)** | **3.81** | **-1.19** | **Under-scores**: Penalizes student for writing *"up to the element"* instead of *"iterative"*. |

#### LLM Rubric API Output Payload
```json
{
  "criterion_scores": {
    "correctness": 5.0,
    "completeness": 5.0,
    "relevance": 5.0,
    "understanding": 5.0,
    "clarity": 5.0
  },
  "strengths": [
    "Accurately identifies direct access as the main advantage of arrays.",
    "Clearly contrasts arrays with linked lists by noting the necessity of traversal for the latter."
  ],
  "missing_concepts": [],
  "errors": [],
  "feedback": "Excellent response! You correctly identified that arrays provide direct access to elements while linked lists require sequential traversal.",
  "reasoning": "The student's answer captures all key elements of the reference answer accurately and clearly.",
  "score": 5.0
}
```

---

### Demo Case 2: The "Keyword Trap" / Negation Error (Where Baselines Fail)

* **Question ID**: `12.6` (Row `dev_006`)
* **Question**: *What is a queue?*
* **Reference Answer**: *A data structure that stores elements following the first in first out principle. The main operations in a queue are enqueue and dequeue.*
* **Student Answer**: *"like a linked list except it is first in last out"*
* **Human Benchmark Score**: **1.0 / 5.0** (or partial credit **1.5**)

#### Comparative Scores

| Model | Predicted Score | Error vs Human | Why Baselines Failed |
|:---|:---:|:---:|:---|
| **LLM Rubric** | **1.00** | **0.00** | **Detected Contradiction**: Flags that FILO defines a stack, not a queue. |
| **LLM Direct** | **1.00** | **0.00** | Accurately identifies the foundational inverted definition. |
| **LLM RAG+Rubric** | **1.00** | **0.00** | Grounded on `queues_000` (FIFO principle). |
| **LLM RAG** | **1.00** | **0.00** | Rejects answer for violating FIFO discipline. |
| **MiniLM (Calibrated)** | **3.33** | **+2.33** | **Critical False Positive**: High embedding overlap with sequential concepts. |
| **TF-IDF (Calibrated)** | **3.48** | **+2.48** | Matches tokens: `"first"`, `"in"`, `"out"`, `"list"`. |
| **MPNet (Calibrated)** | **3.90** | **+2.90** | **Severe Failure**: Grants nearly 4/5 for an inverted, factually wrong definition! |

#### LLM Rubric API Output Payload
```json
{
  "criterion_scores": {
    "correctness": 0.5,
    "completeness": 1.0,
    "relevance": 3.0,
    "understanding": 0.5,
    "clarity": 3.0
  },
  "strengths": [
    "Identifies queue in relation to sequential linear data structures."
  ],
  "missing_concepts": [
    "First-In, First-Out (FIFO) property",
    "Enqueue and dequeue operations"
  ],
  "errors": [
    "Defined queue as First-In Last-Out (FILO/LIFO), which is the definition of a stack."
  ],
  "feedback": "A queue follows First-In, First-Out (FIFO), not First-In, Last-Out (which defines a stack). Be sure to also mention the primary operations (enqueue and dequeue).",
  "reasoning": "The defining core concept is inverted. Despite technical vocabulary, the conceptual error warrants a score of 1.0.",
  "score": 1.0
}
```

---

### Demo Case 3: Algorithmic Multi-Step Procedure (Partial Credit & Rubric Diagnosis)

* **Question ID**: `8.7` (Row `dev_008`)
* **Question**: *What operations would you need to perform to find a given element on a stack?*
* **Reference Answer**: *Pop all the elements and store them on another stack until the element is found, then push back all the elements on the original stack.*
* **Student Answer**: *"if top item != given element pop the stack. Repeat until item is found or stack is empty"*
* **Human Benchmark Score**: **3.5 / 5.0**

#### Comparative Scores

| Model | Predicted Score | Error vs Human | Algorithmic Evaluation |
|:---|:---:|:---:|:---|
| **LLM Rubric** | **3.50** | **0.00** | **Exact match**: Correctness (4.0), Completeness (2.5), Understanding (4.0). |
| **LLM RAG+Rubric** | **3.50** | **0.00** | Grounded on `stacks_000`; notes omission of auxiliary restoration. |
| **LLM Direct** | **3.00** | -0.50 | Accurately penalizes omitting stack restoration. |
| **LLM RAG** | **3.00** | -0.50 | Identifies missing auxiliary stack storage. |
| **MiniLM (Calibrated)** | **4.25** | +0.75 | Over-scores: Cannot evaluate algorithmic completeness. |
| **TF-IDF (Calibrated)** | **4.38** | +0.88 | Keyword overlap on `"pop"`, `"stack"`, `"element"`, `"found"`. |
| **MPNet (Calibrated)** | **4.42** | +0.92 | Blind to destructive data loss of popped elements. |

#### LLM Rubric API Output Payload
```json
{
  "criterion_scores": {
    "correctness": 4.0,
    "completeness": 2.5,
    "relevance": 5.0,
    "understanding": 4.0,
    "clarity": 4.5
  },
  "strengths": [
    "Correct iterative logic checking top elements against the target.",
    "Includes correct termination condition when stack becomes empty."
  ],
  "missing_concepts": [
    "Auxiliary stack storage during search",
    "Restoring the popped items back to original stack"
  ],
  "errors": [
    "Permanently destroys stack contents during traversal."
  ],
  "feedback": "Good algorithmic search loop! However, remember that popping items without saving them destroys the stack. You must save popped items to an auxiliary stack and push them back.",
  "reasoning": "Demonstrates clear understanding of search logic (Score: 3.5), but completeness is docked (2.5/5) for missing stack restoration.",
  "score": 3.5
}
```

---

## 3. How to Run the Demo in the Project

The demo can be executed directly via the command line or inspected visually via the browser dashboard:

### 3.1 Terminal CLI Demo
```bash
# Run full presentation demo with all 3 cases and 7 models
python scripts/demo_presentation.py

# Run through the standard demo interface
python scripts/demo.py --presentation

# Inspect a specific case (e.g. Case 2: Keyword Trap)
python scripts/demo_presentation.py --case 2

# Output structured JSON payload
python scripts/demo_presentation.py --json
```

### 3.2 Interactive Browser Dashboard
An interactive presentation dashboard has been generated at:
```
results/presentation_demo.html
```
You can double-click this file or launch it in your browser. It features:
- Chandigarh University red/slate themed visual header
- Side-by-side comparison horizontal bar chart matching your slide
- Interactive tabs for all 3 demo cases
- 7-model comparative score cards with error delta badges
- Multi-criteria rubric pills (Correctness, Completeness, Relevance, Understanding, Clarity)
- Expandable JSON viewers for live API format verification
