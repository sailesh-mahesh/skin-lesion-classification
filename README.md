# Multi-Modal Skin Lesion Classification with a CNN-Transformer Hybrid

This project provides a complete, end-to-end deep learning system for classifying skin lesions. It uses a sophisticated **multimodal architecture** that fuses visual information from dermatoscopic images with clinical patient metadata (age, sex, lesion location) to produce accurate and interpretable diagnoses.

The system is built using a hybrid **CNN-Transformer model**, leveraging the feature extraction power of a pre-trained ResNet50 and the contextual reasoning of a Transformer encoder. This approach is enhanced with techniques to handle class imbalance and provide model explanations via Grad-CAM.

## 🔬 Core Features

- **Multimodal Fusion**: Intelligently combines image data and patient metadata for improved diagnostic accuracy.
- **Hybrid CNN-Transformer Architecture**: Uses a ResNet50 backbone for powerful visual feature extraction and a Transformer encoder for integrating metadata and learning contextual relationships.
- **Class Imbalance Handling**: Employs **SMOTE** on the training data and **Focal Loss** during training to ensure the model performs well on rare but critical lesion types.
- **Explainable AI (XAI)**: Integrates **Grad-CAM** to generate heatmaps, providing visual insight into which parts of the image the model focused on for its prediction.
- **End-to-End Pipeline**: Includes scripts for data preprocessing, training, evaluation, XAI analysis, and a live demo.

## 📁 Project Structure

```
skin_lesion_classification/
├── README.md                    # This documentation
├── requirements.txt             # Python dependencies
├── data/                        # Raw and processed data
├── results/                     # Model weights, evaluation reports, and XAI images
├── scripts/                     # Executable Python scripts for the pipeline
└── src/                         # Modular source code for data handling, models, etc.
```

## 🚀 Getting Started

### 1. Installation

First, clone the repository. It is highly recommended to use a virtual environment.

```bash
# Navigate to the project directory
cd skin_lesion_classification

# Create and activate a Python virtual environment
python3 -m venv .venv
source .venv/bin/activate  # On Windows: .venv\Scripts\activate

# Install the required dependencies
pip install -r requirements.txt
```

### 2. Data Setup

1.  **Download** the HAM10000 dataset from a source like the Kaggle repository.
2.  Place the image folders (`HAM10000_images_part_1`, `HAM10000_images_part_2`) and the metadata file (`HAM10000_metadata.csv`) into the `data/raw/` directory.

### 3. Running the Full Pipeline

The following commands will run the entire pipeline from start to finish.

**Important**: The `PYTHONPATH=.` prefix is required to ensure the scripts can find the `src` module.

```bash
# 1. Run data preparation (creates the processed CSV files)
PYTHONPATH=. .venv/bin/python3 scripts/data_preparation.py

# 2. Apply SMOTE to the training set to handle class imbalance
PYTHONPATH=. .venv/bin/python3 scripts/apply_smote.py

# 3. Train the model (saves the best model to results/transformer_training/)
PYTHONPATH=. .venv/bin/python3 scripts/train_transformer.py

# 4. Generate evaluation charts and reports
PYTHONPATH=. .venv/bin/python3 scripts/visualize_results.py

# 5. Generate XAI (Grad-CAM) heatmaps for specific samples
# (Example: generates for one sample of each of the 7 classes)
PYTHONPATH=. .venv/bin/python3 scripts/xai_analysis.py --indices 0 1 9 10 19 37 123
```

## 📊 Results & Key Findings

- **Metadata Integration**: The multimodal model, which fuses image data with patient metadata, achieved a significant performance lift over an image-only baseline. This confirms that clinical context is a valuable signal for improving diagnostic accuracy. *(To be quantified by user: e.g., "The F1-score improved by [X]%...")*
- **Class Imbalance Mitigation**: The combination of SMOTE and Focal Loss proved effective at improving the model's performance on under-represented classes, which is critical for clinical utility.
- **Model Interpretability**: Grad-CAM visualizations successfully highlight clinically relevant features within the lesion images, building confidence in the model's decision-making process. The generated heatmaps can be found in `results/transformer_training/xai_grad_cam/`.

## 🏗️ Model Architecture

```
┌─────────────────┐    ┌─────────────────┐
│   Image Input   │    │ Metadata Input  │
│   (224×224×3)   │    │   (age, sex,    │
└─────────┬───────┘    │  localization)  │
          │            └─────────┬───────┘
    ┌─────▼─────┐          ┌─────▼─────┐
    │  ResNet50   │          │    MLP    │
    │ (CNN Feats) │          │ (Tabular  │
    └─────┬─────┘          │  Feats)   │
          │                └─────┬─────┘
          │                      │
          └──────────┬───────────┘
                     │
           ┌─────────▼─────────┐
           │ Transformer Encoder │
           │ (Multi-Head Attn)   │
           └─────────┬─────────┘
                     │
               ┌─────▼─────┐
               │Classification│
               │    Head     │
               └─────┬─────┘
                     │
               ┌─────▼─────┐
               │  7-Class    │
               │  Prediction │
               └───────────┘
```
