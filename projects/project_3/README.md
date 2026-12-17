<div align="center">

# 📊 DataPilot AI

**Your conversational companion for data exploration, machine learning, and statistical evaluation.**

*Ask a question. Run the analysis. Understand the results.*

![Python](https://img.shields.io/badge/Python-3.12-3776AB?logo=python&logoColor=white)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-FF4B4B?logo=streamlit&logoColor=white)
![FastAPI](https://img.shields.io/badge/FastAPI-Backend-009688?logo=fastapi&logoColor=white)
![Claude](https://img.shields.io/badge/Claude-Haiku-D97757)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-F7931E?logo=scikitlearn&logoColor=white)
![Tests](https://img.shields.io/badge/Tests-140%20passed-2EA44F)
![Compute](https://img.shields.io/badge/Compute-CPU%20only-64748B)

[![Open in Streamlit](https://static.streamlit.io/badges/streamlit_badge_black_white.svg)](https://datapilot-ai-kelden.streamlit.app/)

[Live application](#live-application) · [Features](#-what-can-datapilot-do) · [Architecture](#-under-the-hood) · [Quick start](#-quick-start) · [Results](#-experimental-results) · [Reflection](#-what-i-learned)

</div>

---

## ✨ Meet DataPilot AI

Machine learning can be intimidating. Which algorithm should you use? Which metric matters? Can you trust an AI-generated explanation?

DataPilot AI brings **conversational AI, reproducible machine learning and statistical review** together in a web application available both locally and on Streamlit Community Cloud.

> **Research question:** How reliably can an agentic AI system select, execute, evaluate, and explain appropriate machine learning workflows across two structured datasets?

The idea is simple: let Claude coordinate the analysis, let Python calculate the numbers, and let a review layer check the explanation.

## Live Application

**[Launch DataPilot AI](https://datapilot-ai-kelden.streamlit.app/)**

Open the link in a web browser, select a dataset, and ask a question or explore the analytical results. Visitors do not need to install Python, run terminal commands, supply an API key, or sign in.

The public deployment uses Streamlit Community Cloud and automatically initializes the two benchmark datasets. The original local application remains available for reproducible development and API testing.

## 🏆 Results at a glance

| 🏠 Housing regression | 📱 Customer churn | 🧪 Software verification |
| :---: | :---: | :---: |
| **0.8152 R²** | **0.8408 ROC-AUC** | **140/140 tests** |
| 57.0% lower test RMSE vs. baseline | 75.67% recall | CPU-only implementation |

*Model metrics are from held-out benchmark test sets; the test count refers to automated software tests, not AI answer accuracy.*

## 🚀 What can DataPilot do?

| Feature | What you get |
| --- | --- |
| 💬 AI Assistant | Natural-language questions, clarification and follow-up conversations |
| 🔎 Dataset Explorer | Data quality, descriptive statistics and saved EDA plots |
| ⚙️ ML Engine | Model comparison, live training and saved benchmark results |
| 📈 Model Performance | Test metrics, baseline comparisons and feature interpretation |
| 🛡️ AI Judge | Evidence validation, review scores and suggested corrections |

### Try asking...

> Which model was selected for customer churn, and why?

> Train Ridge regression on California Housing using its default configuration.

> What does its recall mean?

The assistant supports two predefined datasets. It is not a general-purpose CSV upload or prediction service.

## 📚 Two datasets, two learning tasks

| Dataset | Observations | Task | Target |
| --- | ---: | --- | --- |
| [California Housing](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_california_housing.html) | 20,640 | Regression | `MedHouseVal` |
| [IBM Telco Customer Churn](https://github.com/IBM/telco-customer-churn-on-icp4d) | 7,043 | Binary classification | `Churn` |

California Housing contains eight predictors and historical median house values in units of $100,000. Telco contains numerical and categorical customer attributes; 26.54% of customers churned.

| Task | Candidate algorithms | Baseline | Selection metric |
| --- | --- | --- | --- |
| Regression | Linear Regression, Ridge Regression, Random Forest Regressor | Mean prediction | RMSE (minimize) |
| Classification | Logistic Regression, Decision Tree, Random Forest Classifier | Majority class | F1 (maximize) |

## 🧩 Under the hood

```mermaid
flowchart TD
    U[User] <--> S[Streamlit frontend]
    S <-->|HTTP / JSON| A[FastAPI backend]
    A <--> L[Claude Haiku AI Agent]
    L <-->|Native tool calls| T[Python analytical tools]
    T --> P[Profiling and EDA]
    T --> M[Preprocessing and ML pipelines]
    T --> R[Saved experiment reports]
    A --> J[Evidence validator and AI Judge]
    J --> A
```

| Layer | Responsibility |
| --- | --- |
| Streamlit | Chat, dataset exploration and model results |
| FastAPI | HTTP endpoints, temporary sessions and orchestration |
| Claude Haiku | Intent recognition, tool selection and explanations |
| Python tools | Actual statistical and ML computations |
| Evidence validator + AI Judge | Deterministic checks and a separate Claude review |

The diagram shows the logical architecture. Two execution modes share the same analytical modules and FastAPI endpoint logic:

| Mode | Entry point | Backend communication |
| --- | --- | --- |
| Local | `app.py` | HTTP/JSON to a separately running FastAPI server |
| Streamlit Cloud | `app_cloud.py` | In-process requests to the integrated FastAPI application |

The cloud deployment uses Python 3.12, automatic dataset initialization, and Streamlit Secrets for Anthropic credentials. It does not require a separately hosted FastAPI service.

Saved reports and live training are distinguished. A judge verdict is advisory, not proof of correctness.

## 🔬 How the analysis works

1. **Data acquisition and EDA:** Validate dataset schemas, profile missing values and duplicates, examine distributions and correlations, and generate visualizations.
2. **Preprocessing:** Remove the Telco customer identifier, encode the binary target, and convert numeric strings. Eleven blank `TotalCharges` values associated with zero tenure are treated as zero, an explicit modeling assumption. Numerical median imputation, categorical mode imputation, one-hot encoding, and scaling where appropriate are implemented in scikit-learn pipelines.
3. **Data splitting:** Use an 80/20 train/test split with random seed 42 and stratification for classification. Fit learned preprocessing transformations within training folds.
4. **Model selection:** Compare candidates using five-fold cross-validation. Apply targeted grid and randomized hyperparameter searches on training data (90 configurations across both datasets).
5. **Threshold optimization:** Compare classification candidates using out-of-fold training probabilities and select a decision threshold that maximizes F1. Select the final classifier using optimized pooled out-of-fold F1.
6. **Final evaluation:** Fit the selected configuration on the training set and evaluate it on the held-out test set. Compare against dummy baselines and examine residuals or model interpretation.
7. **AI review:** Validate metric ranges, confusion-matrix consistency, and evaluation metadata deterministically. A separate language-model call reviews numerical accuracy, statistical interpretation, methodological correctness, evidence grounding, and relevance/completeness (0–2 points each).

## 🛠️ Technology stack

| Component | Technology |
| --- | --- |
| Environment | Python 3.12, uv |
| Data processing | pandas, NumPy |
| Machine learning | scikit-learn |
| Visualization | Matplotlib, Seaborn |
| Conversational AI | Anthropic Claude Haiku (`claude-haiku-4-5-20251001`) |
| Backend | FastAPI, Uvicorn, HTTPX |
| Frontend | Streamlit |
| Configuration and testing | python-dotenv, unittest, Git |

## ⚡ Quick start

For browser-only access, use the [live application](https://datapilot-ai-kelden.streamlit.app/). The following instructions are for local installation and reproduction.

Prerequisites: Git, [uv](https://docs.astral.sh/uv/), internet access for dataset acquisition, and an Anthropic API key for conversational features. No GPU is required.

### 1. Set up the environment

```bash
git clone https://github.com/kel-den/cs676-kelden.git
cd cs676-kelden/projects/project_3
uv python install 3.12
uv sync --locked
```

Create a private environment file:

```bash
cp .env.example .env
```

Edit `.env` and supply your own API key:

```dotenv
ANTHROPIC_API_KEY=your_api_key_here
ANTHROPIC_MODEL=claude-haiku-4-5-20251001
```

Never commit `.env` or share API keys. Claude requests require API access and may incur charges.

### 2. Acquire data

```bash
uv run python scripts/load_dataset.py --dataset all
```

### 3. Reproduce analytical outputs

<details>
<summary>Optional: regenerate all benchmark reports and plots</summary>

Saved benchmark reports can be reused for the demonstration. To regenerate the analytical results from the raw data, run these commands in order:

```bash
uv run python -m src.data_profiler --dataset all
uv run python -m src.eda_engine --dataset all
uv run python -m src.visualizations --dataset all
uv run python -m src.preprocessing --dataset all
uv run python -m src.ml_engine --dataset all
uv run python -m src.model_optimizer --dataset all
uv run python -m src.model_evaluator --dataset all
```

Model optimization can take several minutes on a laptop. Fixed random seeds and the dependency lock file support reproducibility; exact timings and LLM responses may vary.

</details>

### 4. Launch the application

In terminal 1, from the project directory:

```bash
uv run uvicorn src.api:app --host 127.0.0.1 --port 8000
```

In terminal 2, from the same directory:

```bash
uv run streamlit run app.py --server.address 127.0.0.1 --server.port 8501
```

- Application: http://127.0.0.1:8501
- Interactive API documentation: http://127.0.0.1:8000/docs
- Health check: http://127.0.0.1:8000/health

Keep both servers running. Select a dataset, load its profile or model results, or ask a question such as “Which model was selected for customer churn, and how did it perform on the held-out test set?”

### 5. Run automated tests

```bash
uv run python -m unittest discover -s tests -v
```

## 🔌 API reference

<details>
<summary>Explore endpoints and an example request</summary>

| Method | Endpoint | Purpose |
| --- | --- | --- |
| GET | `/health` | Backend status |
| GET | `/datasets` | Supported datasets |
| GET | `/profile/{dataset}` | Live dataset profiling |
| GET | `/eda/{dataset}` | Live exploratory analysis |
| GET | `/results/{dataset}` | Saved final model evaluation |
| POST | `/chat` | AI Agent and AI Judge interaction |

Dataset identifiers are `california` and `telco`. Example request:

```bash
curl -X POST http://127.0.0.1:8000/chat \
  -H 'Content-Type: application/json' \
  -d '{"message":"Explain the final California Housing model results."}'
```

The chat response includes the answer, session identifier, tools used, judge verdict and score, token usage, and execution time. Supply the returned `session_id` in subsequent requests to continue the conversation.

</details>

## 📊 Experimental results

### 🏠 California Housing — Regression

Training observations: 16,512; test observations: 4,128.

<details>
<summary>View cross-validation and model selection results</summary>

| Model | Initial CV RMSE | Selected configuration CV RMSE |
| --- | ---: | ---: |
| Dummy Regressor | 1.1562 | 1.1562 |
| Linear Regression | 0.7205 | 0.7205 |
| Ridge Regression | 0.7205 | 0.7205 |
| Random Forest Regressor | 0.5110 | 0.4982 |

</details>

**Final selected model: Random Forest Regressor.**

| Held-out metric | Dummy baseline | Selected model |
| --- | ---: | ---: |
| RMSE | 1.1449 | 0.4921 |
| MAE | 0.9061 | 0.3196 |
| R² | -0.0002 | 0.8152 |

The selected model reduced test RMSE by approximately 57.0% relative to the dummy baseline. Its MAE corresponds to approximately $31,960 in historical dollars. All three initial regression performance targets were achieved (RMSE ≤ 0.50, MAE ≤ 0.35, R² ≥ 0.80).

Median income was the strongest feature by impurity-based importance. This is a model-specific association, not evidence of causality.

### 📱 IBM Telco — Classification

Training observations: 5,634; test observations: 1,409.

<details>
<summary>View cross-validation and model selection results</summary>

| Model | Initial mean CV F1 | Selected configuration mean CV F1 | Optimized pooled OOF F1 |
| --- | ---: | ---: | ---: |
| Dummy Classifier | 0.0000 | 0.0000 | — |
| Logistic Regression | 0.5924 | 0.6288 | 0.6374 |
| Decision Tree | 0.4961 | 0.6194 | 0.6188 |
| Random Forest Classifier | 0.5404 | 0.6336 | 0.6349 |

</details>

**Final selected model: Logistic Regression**, with `C=0.1`, balanced class weights, and a decision threshold of 0.54. It achieved the highest optimized pooled out-of-fold F1 among the evaluated candidates. Mean fold scores and pooled out-of-fold scores are distinct quantities.

| Held-out metric | Dummy baseline | Selected model |
| --- | ---: | ---: |
| Accuracy | 0.7346 | 0.7544 |
| Precision | 0.0000 | 0.5260 |
| Recall | 0.0000 | 0.7567 |
| F1 | 0.0000 | 0.6206 |
| ROC-AUC | 0.5000 | 0.8408 |

| Confusion matrix | Predicted No | Predicted Yes |
| --- | ---: | ---: |
| Actual No | 780 | 255 |
| Actual Yes | 91 | 283 |

The model identified 283 of 374 actual churners. It exceeded the recall target of 0.70 but did not reach the aspirational accuracy (0.80), F1 (0.65), or ROC-AUC (0.85) targets. No additional tuning was performed using the held-out test results.

### 🧠 Did the AI actually get it right?

| Observed behavior | Finding |
| --- | --- |
| Tool routing and live Ridge training | Demonstrated successfully |
| Incompatible algorithm request | Clarification demonstrated |
| Multi-turn conversation | Context retained |
| Statistical explanations | Some errors in RMSE, residual signs and OOF/test labels |
| Corrupted computational evidence | Deterministic checks detected deliberately introduced errors |

| Controlled judge case | Outcome |
| --- | --- |
| Incorrect regression explanation | Flagged, 5/10 |
| Incorrect classification explanation | Flagged, 3/10 after prompt refinement |
| Valid clarification | 10/10 |
| Correct classification explanation | Initial review failure; 10/10 on retry |

**Live API integration:** 3 successful requests, 5.42–19.16 seconds per request, 35,137 combined tokens. All received 10/10 judge scores, yet manual inspection found remaining interpretive or methodological issues.

> **Key takeaway:** An AI Judge is a useful second check, not an independent guarantee of correctness.

### 🧪 Software verification

<details>
<summary>View all 140 automated tests by module</summary>



| Test module | Tests passed |
| --- | ---: |
| Data profiling | 17 |
| EDA | 15 |
| Visualizations | 9 |
| Preprocessing | 8 |
| ML engine | 18 |
| AI Agent | 22 |
| AI Judge | 31 |
| FastAPI | 20 |
| **Total** | **140** |

</details>

The full automated suite passed in 6.696 seconds before a minor Streamlit width-parameter compatibility update. Manual frontend checks confirmed application launch, backend connectivity, regression and classification results, California EDA plots, AI responses, judge display, conversation continuity, and conversation reset.

## 📁 Repository structure

<details>
<summary>Explore the project files</summary>

```text
project_3/
├── app.py                 # Local Streamlit frontend
├── app_cloud.py           # Standalone cloud entry point with integrated backend
├── src/                   # Profiling, EDA, ML, agent, judge and API
├── scripts/               # Dataset acquisition
├── tests/                 # Automated tests
├── data/raw/              # Downloaded datasets (git-ignored)
├── outputs/
│   ├── eda/               # EDA reports and plots
│   ├── models/            # Baseline, optimization and final reports
│   └── judge/             # Controlled review experiments
├── docs/                  # Supporting documentation
├── .env.example           # Public configuration template
├── pyproject.toml         # Project dependencies
├── requirements.txt       # Exported dependencies
├── uv.lock                # Locked environment
└── README.md
```

The project retains experimental reports rather than serialized fitted models. Models can be reconstructed and trained using the supplied pipelines and configurations.

</details>

## ⚠️ Limitations

- The application supports only two predefined datasets and does not provide general-purpose CSV upload or arbitrary model training.
- Random housing splits may not capture geographic dependence; historical housing results should not be interpreted as current market predictions.
- Hyperparameter and threshold selection reuse training cross-validation data, which can introduce selection optimism. No external validation or nested cross-validation was performed.
- Feature importances and coefficients do not establish causality or statistical significance.
- The AI Agent and Judge use the same underlying language model in separate calls. Shared reasoning errors, hallucinations, and intermittent review failures remain possible.
- Conversation history and repeated evidence can increase latency and token consumption. One frontend follow-up consumed 26,819 tokens.
- The public cloud deployment depends on hosting resources and external API availability.
- The evaluation uses a limited set of live and controlled experiments, not a comprehensive repeated reliability benchmark. The application requires internet access for Claude and does not persist conversations across backend restarts.

## 💡 What I learned

**Can an AI agent coordinate a reliable ML workflow?** Within these two benchmarks, the results support its feasibility. Both selected models improved on their dummy baselines, and live experiments demonstrated tool execution and conversational context. Universal reliability has not been established.

The most valuable lessons from building DataPilot AI were:

- **Keep computation separate from conversation.** Python calculates; the language model explains.
- **Protect the test set.** Fit preprocessing within training folds and select models using training evidence.
- **Choose metrics that match the problem.** RMSE for regression and F1 for imbalanced classification.
- **Question confident explanations.** Even a perfect judge score can miss statistical errors.
- **Keep the scope achievable.** Two datasets and CPU-friendly models made a complete working application possible without GPU infrastructure.

Class imbalance, threshold selection, intermittent judge failures and growing token usage were important challenges. They reinforced that predictive performance and explanation reliability are separate problems.

---

<div align="center">

**DataPilot AI** · Built with Python, curiosity and a commitment to reproducible results.

</div>
