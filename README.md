# Repository for the paper **"Transcription errors become student errors in LLM scoring of handwritten essays from low-resource classrooms"**.

**Authors:** Millena Sartori de Oliveira¹, Maria Eduarda Silva Mafra¹, Guilherme Pança Franco¹, Rafael Gomes Mantovani¹, Luiz Antonio Lima Rodrigues¹, Moésio Wenceslau², Rafael Ferreira Mello²,³  
*¹ Federal University of Technology – Paraná (UTFPR) | ² Federal Rural University of Pernambuco (UFRPE) | ³ CESAR School*

---

## Repository Structure

```text
├── README.md                  # Project overview, methodology, and reproduction guide
├── requirements.txt           # Python dependencies
│
├── prompts/                   # Exact prompts used in RQ1 and RQ2
│   ├── rq1_transcription_p1.txt
│   ├── rq1_transcription_p2.txt
│   ├── rq1_transcription_p3.txt
│   ├── rq2_scoring_enem.json
│   └── rq2_scoring_noise_aware.json
│
└── src/
    ├── preprocessing/         # OpenCV batch classification, contour detection, and template matching
    ├── topic_matching/        # TF-IDF & cosine similarity script for matching the 9 ENEM prompts
    ├── inference/             # Model execution wrappers (temperature=0, structured JSON output)
    └── evaluation/            # WER, CER, Exact Match, P/R/F1, MAE, RMSE, QWK, Bias, Wilcoxon tests
```

---

## Pipeline & Reproduction Steps

### Step 1: Rule-Based Image Preprocessing (`src/preprocessing/`)
Images in the RQ1 dataset ($n = 516$) are automatically classified into four sheet layouts and cropped using OpenCV without annotated training data:
* **Batch 3 (Marker-based sheets, $n = 276$):** Detected via QR code or corner triangular/square markers (`cv2.matchTemplate` thresholds: `0.60` for squares, `0.50` for triangles), keeping the largest quadrilateral covering $\ge 70\%$ of the image.
* **Batch 2 (Close-range ruled sheets, $n = 56$):** Largest external contour covering $> 80\%$ of the image or touching borders.
* **Batch 1 (Standard ruled sheets, $n = 85$):** Largest external contour covering $\ge 10\%$ of the image (crops $< 20\%$ rejected). Printed line numbers are removed via left-side vertical line detection ($> 50\%$ image height) or a `4.5%` safety margin.
* **Batch 4 (Digital baseline, $n = 99$):** Identified via low local pixel variance; no cropping applied.

### Step 2: Transcription Experiments — RQ1 (`src/inference/`)
Evaluates five LLMs (`gemini-3.1-flash-lite`, `claude-sonnet-5`, `llama-4-maverick-17b-128e-instruct`, `gemma-4-26b-a4b-it`, and `claude-opus-5`) with `temperature=0` across three prompt variations (`P1`, `P2`, `P3`).

### Step 3: Automated Essay Scoring — RQ2 (`src/inference/`)
Scores $n = 648$ essays across the five ENEM competencies (C1–C5, 0–200 points each, total 0–1000) using structured JSON output across three input representations (`gemini-3.1-flash-lite` at `temperature=0`; `claude-sonnet-5` via Vertex AI default sampling):

### Step 4: Statistical Evaluation (`src/evaluation/`)
Computes Exact Match, WER, CER, character-level Precision/Recall/F1, MAE, RMSE, Quadratic Weighted Kappa (QWK), signed Bias, ENEM Divergence Rate ($>80$ pts in a single competency or $>100$ pts total), topic-level bias breakdown, and paired Wilcoxon signed-rank tests with Bonferroni correction ($\alpha = 0.05$).

---

## Data Availability & Ethics

The essay images and human annotations originate from a corpus collected in Brazilian public high schools under a national initiative protocol (Mello et al., 2025). To protect student and teacher privacy, raw essay photographs are not publicly hosted in this repository.

---
