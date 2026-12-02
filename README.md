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
│   └── rq2_scoring_enem.txt
│
└── src/
    ├── assets/                # Templates used in preprocessing
    │   ├── template_quadrado.png
    │   ├── template_quadradoF.png
    │   └── template_triangulo.png
    │
    ├── evaluation/            # WER, CER, Exact Match, Precision, Recall, F1, MAE, RMSE, QWK, Bias, Wilcoxon tests
    │   ├── rq1_evaluation.py
    │   └── rq2_evaluation.py
    │
    ├── inference/             # Model execution wrappers (temperature=0, structured JSON output)
    │   ├── claude_transcription.py
    │   ├── gemini_transcription.py
    │   ├── llama_gemma_transcription.py
    │   └── rq2_grading.py
    │
    ├── preprocessing/         # OpenCV batch classification, contour detection, and template matching
    └── topic_matching/        # TF-IDF and similarity script for matching the 9 ENEM prompts
```

---

## Pipeline & Reproduction Steps

### Step 1: Image Preprocessing
Images in the RQ1 dataset are automatically classified into four sheet layouts and cropped using OpenCV without annotated training data

### Step 2: Transcription Experiments — RQ1
Evaluates five LLMs (gemini-3.1-flash-lite, claude-sonnet-5, llama-4-maverick-17b-128e-instruct, gemma-4-26b-a4b-it, and claude-opus-5) with temperature=0 across three prompt variations (P1, P2, P3).

### Step 3: Automated Essay Scoring — RQ2
Scores essays across the five ENEM competencies (C1–C5, 0–200 points each, total 0–1000) using structured JSON output across three input representations (gemini-3.1-flash-lite at temperature=0; claude-sonnet-5 via Vertex AI default sampling):

### Step 4: Metrics Evaluation
Computes Exact Match, WER, CER, character-level Precision/Recall/F1, MAE, RMSE, Quadratic Weighted Kappa (QWK), signed Bias, ENEM Divergence Rate ($>80$ pts in a single competency or $>100$ pts total), topic-level bias breakdown, and paired Wilcoxon signed-rank tests with Bonferroni correction ($\alpha = 0.05$).

---

## Data Availability & Ethics

The essay images and human annotations originate from a corpus collected in Brazilian public high schools under a national initiative protocol (Mello et al., 2025). To protect student and teacher privacy, raw essay photographs are not publicly hosted in this repository.

---

## Python Dependencies

To run this project, you need the following external Python libraries:

* `pandas` & `pyarrow`
* `numpy >= 1.24.0`
* `jiwer`
* `scikit-learn` (imported as `sklearn`)
* `google-genai` (imported as `google.genai`)
* `opencv-python >= 4.8.0` (imported as `cv2`)
* `anthropic[vertex]`
* `Pillow` (imported as `PIL`)
* `gcsfs`

### Installation

If you are running the code locally, install all dependencies at once using:

```bash
pip install -r requirements.txt
```

If you are running the notebooks in Google Colab, install the additional packages manually via:

```python
!pip install -U jiwer anthropic[vertex]
```
*(The remaining packages are pre-installed in the Colab environment).*
