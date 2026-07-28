# AI-Powered Furniture Search

A project for processing furniture image datasets and generating visual vector embeddings using **CLIP** and **SigLIP** models.

##  Repository Structure

```text
AI-powered-furniture-search/
├── config/             # Configuration files
├── data/               # Raw, processed data & embeddings
├── docker/             # Docker deployment configs
├── docs/               # Documentation
├── logs/               # Application execution logs
├── models/             # Pretrained model weights & checkpoints
├── notebooks/          # Jupyter notebooks for experiments & EDA
├── outputs/            # Generated predictions, reports & figures
├── scripts/            # Setup and utility scripts
├── src/                # Source code modules
├── tests/              # Unit tests
├── .gitignore          # Git ignore rules
├── data_preprocessing.ipynb  # Data cleaning & embedding benchmark notebook
├── README.md           # Project documentation
└── requirements.txt    # Python dependencies
```

## Quick Start

1. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```

2. **Run Notebook**:
   Open and run [`data_preprocessing.ipynb`](data_preprocessing.ipynb) to preprocess furniture image data and test CLIP vs SigLIP embeddings.
