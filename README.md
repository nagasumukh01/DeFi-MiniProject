# ETGT-FRD: Explainable Temporal Graph Transformer for Fraud Ring Detection

> **Research-Grade Implementation** | Elliptic Bitcoin Dataset | PyTorch Geometric | XAI

---

## 📌 Project Overview

**ETGT-FRD** (Explainable Temporal Graph Transformer for Fraud Ring Detection) is a comprehensive research-grade + production-ready system for fraud detection in decentralized finance. The framework combines:

- 🌊 **Wavelet-enhanced temporal encoding** for multi-scale time-step feature extraction
- 🔀 **Multi-head Temporal Graph Transformer** layers with edge features
- 🔍 **Hybrid XGBoost + GNN fusion model** with attention-based modality weighting
- 🔍 **Integrated XAI pipeline** including attention maps, Captum attributions, GNNExplainer, and a novel **Fraud Ring Explainer** using Louvain community detection with natural language generation
- 📊 **Full baseline comparison** (XGBoost, GraphSAGE, GAT, TGAT)
- ⚙️ **Production-ready FastAPI backend** with real-time prediction endpoints
- ⚙️ **Model management system** with versioning and deployment capabilities
- 📈 **Advanced visualization tools** for fraud graph analysis and research papers
- ⚙️ **Optuna hyperparameter optimization** and ablation studies
- 🖥️ **Modern Streamlit UI** with multiple analysis modes and professional design
- 📊 **Historical analysis features** with dataset upload and comprehensive visualizations
- 🔍 **Transaction ID lookup** with fraud activity checking
- 📋 **Batch processing capabilities** for bulk transaction analysis

### Key Features

#### Research-Grade Components
- Novel temporal graph transformer architecture
- Attention-based edge feature integration
- Comprehensive explainability framework
- Statistical significance testing
- Cross-validation and temporal validation

#### Production-Ready Components
- RESTful API with FastAPI
- Real-time fraud prediction
- Batch processing capabilities
- Model versioning and management
- Health monitoring and metrics
- **Multi-mode analysis**: Historical, Single Transaction, Batch Upload
- **Historical dataset analysis**: Upload, preview, and comprehensive visualizations
- **Transaction ID lookup**: Search within datasets with fraud activity checking
- **Professional design**: Modern fintech theme with responsive layout
- **XAI integration**: Feature importance, explanations, and network visualizations
- **Real-time feedback**: Loading spinners, success notifications, error handling

#### Visualization & Analysis
- Interactive fraud graph visualization
- Temporal evolution animations
- Attention heatmap visualization
- Research paper figure generation
- Fraud ring detection visualization
- **Historical analysis charts**: Fraud trends, transaction patterns, risk distribution
- **Network analysis graphs**: Interactive visualizations with fraud detection
- **Comprehensive dashboards**: Multi-panel layouts with professional styling

---

## 🗂️ Project Structure

```
Mini project/
data/
    raw/                        # Original Elliptic CSV files
        elliptic_txs_features.csv
        elliptic_txs_classes.csv
        elliptic_txs_edgelist.csv
    processed/                  # Preprocessed graph objects
models/
    checkpoints/                # Model checkpoints and versions
    metadata/                   # Model metadata and registry
    production/                 # Production-ready models
src/
    __init__.py
    data_loader.py              # CSV -> Temporal graph + wavelet encoding
    model.py                    # ETGT_FRD model class
    hybrid_model.py             # Hybrid XGBoost + GNN model
    preprocess.py               # Feature engineering and preprocessing
    graph_builder.py            # Graph construction utilities
    predict.py                  # Prediction pipeline for inference
    explain.py                  # Full XAI pipeline + Fraud Ring Explainer
    train.py                    # Training + Optuna + ablation
    evaluate.py                 # Model evaluation and comparison
    model_manager.py            # Model versioning and management
    baselines.py                # XGBoost, GraphSAGE, GAT, TGAT
    utils.py                    # Metrics, plotting, helpers
api/
    main.py                     # FastAPI application
    requirements.txt            # API dependencies
    schemas.py                  # Pydantic data models
    routers/
        predict.py              # Prediction endpoints
visualization/
    graph_visualizer.py         # Advanced graph visualization
research_paper/
    research_contribution.md    # Detailed research contribution
notebooks/
    01_eda.ipynb                # Exploratory Data Analysis
    02_model_comparison.ipynb  # Model comparison analysis
outputs/
    checkpoints/                # Saved model weights
    figures/                    # Plots and visualizations
    results/                    # Metrics JSON files
    explanations/               # Per-transaction explanations
    logs/                           # Training logs
app.py                          # Original Streamlit dashboard
app_fixed.py                    # **Modern Streamlit UI** with historical analysis and multi-mode support
app_xai.py                      # **XAI-Enhanced Streamlit UI** with advanced explainability features
config.yaml                     # Central configuration
requirements.txt
README.md
```

---

## ⚙️ Installation

### 1. Clone the repository
```bash
git clone <repo_url>
cd "Mini project"
```

### 2. Create a virtual environment
```bash
python -m venv venv
# Windows
venv\Scripts\activate
# Linux/Mac
source venv/bin/activate
```

### 3. Install PyTorch (with CUDA 11.8 — adjust for your CUDA version)
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

### 4. Install PyTorch Geometric
```bash
pip install torch-geometric
pip install torch-scatter torch-sparse torch-cluster torch-spline-conv -f https://data.pyg.org/whl/torch-2.1.0+cu118.html
```

### 5. Install all other dependencies
```bash
pip install -r requirements.txt
```

---

## 🚀 Running the Project

### Step 1: Data Preprocessing
```bash
python -m src.data_loader
```
Loads the 3 CSV files, builds the temporal heterogeneous graph, applies wavelet encoding, and saves processed Data objects.

### Step 2: Train ETGT-FRD (main model)
```bash
python -m src.train --mode train
```

### Step 3: Train with Optuna hyperparameter tuning
```bash
python -m src.train --mode tune --trials 50
```

### Step 4: Run ablation studies
```bash
python -m src.train --mode ablation
```

### Step 5: Train all baselines
```bash
python -m src.baselines
```

### Step 6: Run XAI analysis on a transaction
```bash
python -m src.explain --tx_id <transaction_id>
```

### Step 7: Launch Streamlit Dashboard
```bash
# Modern UI with historical analysis and multi-mode support
streamlit run app_fixed.py

# XAI-Enhanced UI with advanced explainability features
streamlit run app_xai.py

# Original dashboard (legacy)
streamlit run app.py
```

### Troubleshooting Session State Issues

If you encounter `StreamlitAPIException` errors related to session state, the app has been fixed with proper callback-based state management:

- **All direct session state modifications removed**
- **Proper callback functions implemented**
- **Flag-based state management**
- **Clean widget lifecycle handling**

The app should run without session state conflicts. If issues persist, try:
1. Clear browser cache and restart
2. Use a different port: `streamlit run app_fixed.py --server.port 8503`
3. Check for any remaining direct session state modifications

### Step 8: Start FastAPI Server
```bash
cd api
uvicorn main:app --host 0.0.0.0 --port 8000 --reload
```

### Step 9: API Usage Examples

#### Single Transaction Prediction
```bash
curl -X POST "http://localhost:8000/predict/" \
  -H "Content-Type: application/json" \
  -d '{
    "transaction_id": "tx_12345",
    "amount": 1000.0,
    "time_step": 25,
    "additional_features": {
      "feature0": 0.5,
      "feature1": -0.3
    }
  }'
```

#### Batch Prediction
```bash
curl -X POST "http://localhost:8000/predict/batch" \
  -H "Content-Type: application/json" \
  -d '{
    "transactions": [
      {"transaction_id": "tx_001", "amount": 1000.0, "time_step": 25},
      {"transaction_id": "tx_002", "amount": 2500.0, "time_step": 26}
    ],
    "include_explanations": true
  }'
```

#### Model Information
```bash
curl -X GET "http://localhost:8000/predict/models"
```

#### Health Check
```bash
curl -X GET "http://localhost:8000/predict/health"
```

---

## 📊 Key Results (Expected)

| Model | Precision | Recall | F1 (Illicit) | AUC-ROC |
|-------|-----------|--------|--------------|---------|
| XGBoost | ~0.85 | ~0.72 | ~0.78 | ~0.96 |
| GraphSAGE | ~0.87 | ~0.74 | ~0.80 | ~0.97 |
| GAT | ~0.88 | ~0.76 | ~0.82 | ~0.97 |
| TGAT | ~0.90 | ~0.78 | ~0.84 | ~0.98 |
| **ETGT-FRD** | **~0.93** | **~0.85** | **~0.89** | **~0.99** |

---

## 📁 Dataset

**Elliptic Bitcoin Dataset** — Available on [Kaggle](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
- 203,769 transactions, 49 time-steps
- 234,355 directed payment edges
- Labels: 2% illicit, 21% licit, 77% unknown

---

## 🧪 Research Novelties

See [`research_contribution.md`](research_contribution.md) for detailed novelty analysis.

---

## 📜 Citation

If you use this work, please cite:
```bibtex
@inproceedings{etgtfrd2025,
  title={ETGT-FRD: Explainable Temporal Graph Transformer for Fraud Ring Detection in Decentralized Finance},
  author={Aneesh et al.},
  booktitle={Proceedings of ...},
  year={2025}
}
```
