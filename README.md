# AI-Powered Furniture Search

An AI-powered furniture search and recommendation engine using **CLIP** and **SigLIP** models.

## 📁 Repository Structure

```text
AI-powered-furniture-search/
├── config/             # Configuration files
├── data/               # Raw, processed data & embeddings
├── docker/             # Docker deployment files
├── docs/               # Project documentation
├── logs/               # Execution logs
├── models/             # Pretrained models & checkpoints
├── notebooks/          # Jupyter notebooks for experiments & EDA
├── outputs/            # Predictions, reports & visualizations
├── scripts/            # Automation & setup scripts
├── src/                # Source code (preprocessing, models, retrieval, api, etc.)
├── tests/              # Unit tests
├── .gitignore          # Git ignore rules
├── environment.yml     # Conda environment
├── README.md           # Project documentation
└── requirements.txt    # Python dependencies
```

## 🚀 Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Data Preprocessing & Embedding Generation**:
   ```bash
   python scripts/build_embeddings.py
   ```

3. **Start the API Server**:
   ```bash
   uvicorn src.api.app:app --reload
   ```
