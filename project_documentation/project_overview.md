# Project Overview: Multimodal Skin Lesion Classification with CNN-Hybrid Transformer

## 1. Project Goal and Problem Statement

**Goal:** To develop an accurate and interpretable deep learning system for the classification of skin lesions, leveraging both visual (dermatoscopic images) and clinical (patient metadata) information.

**Problem Statement:**
Accurate and early diagnosis of skin lesions, particularly distinguishing malignant from benign conditions, is crucial for effective treatment and patient outcomes. Traditional methods often rely solely on visual inspection or image analysis. However, dermatologists typically integrate clinical patient information (e.g., age, sex, lesion location) alongside visual cues for diagnosis. This project addresses the following challenges:
1.  **Multimodal Data Integration:** Effectively combining diverse data types (high-dimensional images and structured tabular metadata) into a unified model.
2.  **Class Imbalance:** Medical datasets frequently exhibit severe class imbalance, where rare but critical conditions (e.g., melanoma) have significantly fewer samples, leading to biased models.
3.  **Complex Feature Learning:** Developing an architecture capable of learning both fine-grained local visual features and global contextual relationships from images, while also incorporating the predictive power of clinical metadata.
4.  **Model Interpretability:** Providing insights into *why* a model makes a particular prediction, which is essential for building trust and facilitating clinical adoption in high-stakes medical applications.

## 2. Dataset Details

The project utilizes the **HAM10000 (Human Against Machine with 10000 training images) dataset**, a publicly available collection of dermatoscopic images of common pigmented skin lesions.

### 2.1 Raw Data (`data/raw/`)

*   **`HAM10000_metadata.csv`**: Contains clinical metadata for each image, including:
    *   `lesion_id`: Unique identifier for the lesion.
    *   `image_id`: Unique identifier for the image.
    *   `dx`: Diagnosis (e.g., 'mel' for melanoma, 'nv' for melanocytic nevi).
    *   `dx_type`: Histopathological or clinical diagnosis.
    *   `age`: Patient's age.
    *   `sex`: Patient's sex.
    *   `localization`: Location of the lesion on the body.
*   **`HAM10000_images_part_1/` & `HAM10000_images_part_2/`**: Directories containing the dermatoscopic images in JPG format.
*   **`skin-cancer-mnist-ham10000.zip`**: The original compressed dataset.

### 2.2 Processed Data (`data/processed/`)

The raw data undergoes a series of preprocessing steps to prepare it for model training:

*   **Image Path Resolution:** Image IDs are mapped to their absolute file paths.
*   **Metadata Preprocessing:**
    *   **One-Hot Encoding:** Categorical features (`sex`, `localization`) are converted into numerical one-hot encoded vectors.
    *   **Normalization:** Numerical features (`age`) are normalized (e.g., min-max scaling) to a range between 0 and 1.
    *   **Missing Value Imputation:** Missing values (if any) are handled (e.g., mean imputation for age).
*   **Dataset Splitting:** The combined dataset (images + processed metadata) is split into training, validation, and test sets (e.g., 70% train, 15% validation, 15% test).
*   **Class Encoding:** The `dx` (diagnosis) labels are encoded into numerical integers (`dx_encoded`).
*   **SMOTE Application:** The **training dataset** (`train_data.csv`) is oversampled using **SMOTE (Synthetic Minority Over-sampling Technique)** to address class imbalance. This generates synthetic samples for minority classes by interpolating between existing minority class samples in the feature space. The resulting balanced training data is saved as `train_data_smote.csv`.
    *   **Note on SMOTE for Multimodal Data:** When SMOTE is applied to the tabular DataFrame (which includes image paths and metadata), it generates synthetic metadata entries. For the image component of these synthetic entries, the `path` column is typically assigned the path of one of the original minority class images from which the synthetic sample was derived. This means multiple synthetic tabular entries can point to the same original image file, but with interpolated metadata.
*   **Saved Objects:** `preprocessing_objects.pkl` stores objects like the `LabelEncoder` and `MinMaxScaler` used during preprocessing, ensuring consistency.

## 3. Model Architecture: Multimodal CNN-Hybrid Transformer

The core of the project is a sophisticated deep learning model designed to process both image and tabular metadata inputs.

*   **Overall Architecture:** A hybrid model combining a Convolutional Neural Network (CNN) for visual feature extraction and a Transformer Encoder for integrating these features with metadata and learning contextual relationships.
*   **Inputs:**
    *   `image_input`: Dermatoscopic image (e.g., `(224, 224, 3)`).
    *   `metadata_input`: Processed clinical metadata (e.g., `(18,)` for 18 features).
*   **Image Branch (CNN):**
    *   **Backbone:** **ResNet50** (from `tf.keras.applications`), pre-trained on ImageNet.
    *   **Fine-tuning:** The `base_cnn` is initially frozen, but its later layers are made trainable during training to fine-tune it for dermatoscopic images.
    *   **Feature Extraction:** Extracts a feature map from a specific convolutional layer (e.g., `conv5_block3_out`) of the ResNet50.
*   **Metadata Branch (MLP):**
    *   A simple Dense layer (MLP) embeds the `metadata_input` into a higher-dimensional space (`project_dim`).
*   **Transformer Fusion:**
    *   **Image Tokenization:** The CNN feature map is reshaped into a sequence of "image tokens" (e.g., `(h*w, c)`). These are then projected to `project_dim`.
    *   **Metadata Token (CLS Token):** The embedded metadata is reshaped into a single token and prepended to the sequence of image tokens. This metadata token acts similarly to the `[CLS]` token in standard Transformers, intended to aggregate information from the entire sequence for classification.
    *   **Transformer Encoder Layers:** Multiple layers (e.g., 2 layers) consisting of:
        *   `LayerNormalization`
        *   `MultiHeadAttention`: Learns relationships between all tokens (metadata and image patches).
        *   `Add` (Skip Connection)
        *   `Feed-Forward Network` (Dense layers with Dropout)
        *   `Add` (Skip Connection)
*   **Classification Head:**
    *   The output corresponding to the metadata token (`cls_token_output`) from the Transformer is passed through a Dropout layer and two Dense layers with ReLU activation.
    *   The final layer is a Dense layer with `softmax` activation, outputting probabilities for each of the `num_classes` lesion types.

## 4. Training Details

*   **Optimizer:** `tf.keras.optimizers.Adam` with a learning rate of `0.0001`.
*   **Loss Function:** Custom `focal_loss_fixed` implementation. Focal Loss is used to address class imbalance by down-weighting easy examples and focusing training on hard, misclassified examples.
*   **Metrics:** `sparse_categorical_accuracy`.
*   **Batch Size:** `32`.
*   **Epochs:** `10` (with early stopping).
*   **Callbacks:**
    *   `ModelCheckpoint`: Saves the best model based on `val_sparse_categorical_accuracy` to `results/transformer_training/best_transformer_model.keras`.
    *   `EarlyStopping`: Monitors `val_loss` with a patience of `5` epochs, restoring best weights.
    *   `ReduceLROnPlateau`: Reduces learning rate if `val_loss` plateaus.
*   **Data Generators:** `MultiModalDataGenerator` is used for efficient loading and on-the-fly image augmentation (flips, rotations) during training.

## 5. Evaluation and Results

*   **Evaluation Metrics:**
    *   `Test Loss`
    *   `Test Accuracy`
    *   `AUC (OvR)`: Area Under the Receiver Operating Characteristic curve (One-vs-Rest for multi-class).
    *   `Cohen's Kappa`: Measures inter-rater agreement for categorical items.
    *   `Matthews Correlation Coefficient (MCC)`: A balanced measure for binary and multiclass classification, even with imbalanced classes.
    *   `Classification Report`: Provides precision, recall, and F1-score for each class.
    *   `Confusion Matrix`: Visualizes true vs. predicted labels.
*   **Output Report:** A comprehensive `evaluation_report.txt` is saved in `results/transformer_training/`.
*   **Visualizations (Generated by `scripts/visualize_results.py`):**
    *   `confusion_matrix.png`: Heatmap of the confusion matrix.
    *   `precision_per_class.png`, `recall_per_class.png`, `f1-score_per_class.png`: Bar charts showing classification report metrics per class.
    *   `roc_curves.png`: One-vs-Rest ROC curves for each class.
    *   All visualizations are saved in `results/transformer_training/`.

## 6. Explainable AI (XAI) Implementation

The project integrates XAI techniques to provide insights into the model's decision-making process.

### 6.1 Implemented XAI

*   **Grad-CAM (Gradient-weighted Class Activation Mapping):**
    *   **Purpose:** Visualizes the regions in the input image that are most important for the model's prediction.
    *   **Mechanism:** Computes gradients of the target class score with respect to the feature maps of the last convolutional layer (ResNet50's `conv5_block3_out`), then combines these gradients with the feature maps to create a heatmap.
    *   **Output:** Heatmaps overlaid on original images, saved in `results/transformer_training/xai_grad_cam/`.

### 6.2 Planned/Future XAI Implementations

*   **Attention Map Visualization:**
    *   **Purpose:** To understand which image patches and/or metadata tokens the Transformer layers are focusing on when making a prediction.
    *   **Challenge:** Requires modifying the `build_cnn_hybrid_transformer` function to expose attention weights from `MultiHeadAttention` layers, which would necessitate rebuilding the model architecture.
*   **LIME (Local Interpretable Model-agnostic Explanations) / SHAP (SHapley Additive exPlanations):**
    *   **Purpose:** To provide model-agnostic explanations for individual predictions, highlighting the contribution of both image features (e.g., superpixels) and specific metadata values.
    *   **Mechanism:** Perturbs the input (image + metadata) and observes changes in the model's output to build a local, interpretable surrogate model.

## 7. Future Novel Ideas for Research

To elevate this project to a strong research paper, the following novel ideas could be implemented:

*   **Advanced Multimodal Fusion Strategies:**
    *   **Cross-Attention Mechanisms:** Design specific cross-attention layers where image features attend to metadata features (and vice-versa) within the Transformer, allowing for deeper, context-aware interaction.
    *   **Gated Fusion Networks:** Implement adaptive mechanisms that dynamically weigh the importance of image vs. metadata features based on the input, allowing the model to prioritize the most relevant modality for each case.
*   **Uncertainty Quantification:**
    *   Integrate Bayesian Neural Networks (BNNs) or Deep Ensembles to provide reliable predictive uncertainty estimates alongside predictions, crucial for medical applications.
*   **Domain-Specific Transformer Enhancements:**
    *   Customize Transformer components (e.g., patch embedding, attention mechanisms) to better capture features unique to dermatoscopic images.
*   **Fairness and Bias Mitigation:**
    *   Analyze and mitigate potential biases in predictions across different demographic groups (e.g., skin tone, age, sex) using fairness-aware training techniques.

## 8. Project File Structure

The project is organized into logical directories:

*   **`.venv/`**: Python virtual environment, containing project dependencies.
*   **`config/`**: Configuration-related files, including `setup.py`.
*   **`data/`**:
    *   `raw/`: Original HAM10000 dataset files.
    *   `processed/`: Preprocessed data files (e.g., `train_data_smote.csv`, `preprocessing_objects.pkl`).
*   **`project_documentation/`**: Contains project overview and other documentation.
*   **`results/`**: Stores model outputs, logs, and evaluation results.
    *   `transformer_training/`: Specific results for the CNN-Hybrid Transformer, including `best_transformer_model.keras`, `evaluation_report.txt`, and XAI outputs (`xai_grad_cam/`, `xai_attention_maps/`).
*   **`scripts/`**: Various Python scripts for different stages of the pipeline.
    *   `apply_smote.py`: Script for applying SMOTE.
    *   `data_preparation.py`: Script for initial data preprocessing.
    *   `train.py`: General training script (not used for transformer).
    *   `train_transformer.py`: Script for training the CNN-Hybrid Transformer model.
    *   `visualize_results.py`: Script for generating evaluation visualizations.
    *   `xai_analysis.py`: Script for generating XAI explanations (Grad-CAM, Attention Maps).
*   **`src/`**: Source code for modular components.
    *   `analysis/`: Scripts for advanced analysis (e.g., OOD detection, uncertainty analysis).
    *   `data/`: Data-related utilities (e.g., `data_generators.py`, `preprocess.py`).
    *   `models/`: Model definitions (e.g., `hybrid_model.py`, `multimodal_model.py`).
    *   `utils/`: General utility functions (e.g., `train_models.py`).
*   **`tools/`**: Utility scripts like `fix_paths.py`.
*   **`.DS_Store`**: macOS specific metadata files (ignored by Git).
*   **`.gitignore`**: Specifies files and directories to be ignored by Git.
*   **`README.md`**: Project README file.
*   **`requirements.txt`**: Lists all Python dependencies.

---

## Prompt to Make This Entire Project Fresh

This prompt provides a sequence of commands to clean the project directory, set up a fresh Python environment, install dependencies, and then run the entire pipeline from data preparation to XAI analysis.

**WARNING:** This will delete all generated data, results, and your virtual environment. Ensure you have backed up any important files before proceeding.

```bash
# 1. Navigate to the project root directory
# cd /Users/saileshmahesh/Documents/skin_lesion_classification

# 2. Clean up generated files and directories
echo "Cleaning up generated files and directories..."
rm -rf .venv
rm -rf data/processed/*
rm -rf results/*
find . -name "__pycache__" -exec rm -rf {} +
find . -name ".DS_Store" -exec rm -f {} +
echo "Cleanup complete."

# 3. Create and activate a new Python virtual environment
echo "Setting up new Python virtual environment..."
python3 -m venv .venv
source .venv/bin/activate
echo "Virtual environment created and activated."

# 4. Install project dependencies
echo "Installing project dependencies from requirements.txt..."
pip install --upgrade pip
pip install -r requirements.txt
echo "Dependencies installed."

# 5. Run data preparation (assuming raw data is present in data/raw/)
echo "Running data preparation script..."
PYTHONPATH=. .venv/bin/python3 scripts/data_preparation.py
echo "Data preparation complete."

# 6. Apply SMOTE to balance the training dataset
echo "Applying SMOTE to training data..."
PYTHONPATH=. .venv/bin/python3 scripts/apply_smote.py
echo "SMOTE application complete."

# 7. Train the CNN-Hybrid Transformer model
echo "Training the CNN-Hybrid Transformer model..."
PYTHONPATH=. .venv/bin/python3 scripts/train_transformer.py
echo "Model training complete."

# 8. Generate evaluation visualizations
echo "Generating evaluation visualizations..."
PYTHONPATH=. .venv/bin/python3 scripts/visualize_results.py
echo "Visualizations generated."

# 9. Generate XAI (Grad-CAM) explanations
echo "Generating XAI (Grad-CAM) explanations..."
PYTHONPATH=. .venv/bin/python3 scripts/xai_analysis.py
echo "XAI analysis complete."

echo "Project fresh build complete. All steps executed."
```
