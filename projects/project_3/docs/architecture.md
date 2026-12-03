
# DataPilot AI — System Architecture

## 1. Architecture Overview

DataPilot AI is designed as a modular, agentic machine
learning application that separates conversational
intelligence from computational and analytical operations.

The proposed architecture consists of a user interface,
backend API, AI orchestration layer, machine learning
engine, and evaluation layer.

## 2. Proposed System Architecture

```mermaid
flowchart TD
    A[User] --> B[Streamlit Frontend]
    B <--> C[FastAPI Backend]
    C <--> D[Claude Haiku Agent]
    C --> E[Data Profiling Engine]
    C --> F[Preprocessing Engine]
    C --> G[Machine Learning Engine]
    G --> H[Model Evaluation]
    H --> I[AI Judge and Validation]
    I --> C
    C --> J[Results and Visualizations]
    J --> B
```

## 3. System Components

| Component | Technology | Responsibility |
|---|---|---|
| Frontend | Streamlit | Dataset upload, conversation, and visualization |
| Backend | FastAPI | API endpoints and workflow coordination |
| AI Agent | Claude Haiku | Intent interpretation and tool selection |
| Data Profiler | pandas | Dataset structure and quality assessment |
| Preprocessing | scikit-learn | Data transformation and preparation |
| ML Engine | scikit-learn | Model training and selection |
| Evaluation Engine | scikit-learn | Performance metrics and validation |
| AI Judge | Claude Haiku and rule-based checks | Review analytical interpretations |
| Visualization | Matplotlib and Seaborn | Statistical and model performance plots |

## 4. Proposed Workflow

1. The user uploads a structured CSV dataset.
2. The profiling engine generates a dataset summary.
3. The user describes an analytical objective.
4. The AI agent interprets the request and identifies
   an appropriate analytical workflow.
5. The preprocessing engine prepares the dataset.
6. The machine learning engine trains candidate models.
7. The evaluation engine calculates performance metrics.
8. The AI judge reviews the generated interpretations.
9. Results and visualizations are presented to the user.

## 5. Design Principles

- Modular and reusable analytical components.
- Separation of AI reasoning and numerical computation.
- Reproducible machine learning experiments.
- Prevention of data leakage.
- Evidence-based statistical interpretations.
- CPU-compatible model training.
- Secure management of API credentials.
- Minimal computational and infrastructure requirements.

## 6. Computational Strategy

Traditional machine learning computations will be
performed locally using Python and scikit-learn.

Claude Haiku will be accessed through an external API
for language understanding, workflow orchestration,
and interpretation review.

The system does not require local LLM training,
GPU infrastructure, or distributed computing.

## 7. Architecture Status

This document describes the proposed target architecture.
The complete architecture will be implemented and
evaluated during subsequent development.
