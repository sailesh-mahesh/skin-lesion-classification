import os
import pandas as pd
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
from sklearn.metrics import confusion_matrix, classification_report, roc_curve, auc
from sklearn.preprocessing import label_binarize
from src.data.data_generators import MultiModalDataGenerator

# --- Configuration ---
IMG_SIZE = 224
BATCH_SIZE = 32

# --- Paths ---
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
processed_data_dir = os.path.join(base_dir, 'data', 'processed')
results_dir = os.path.join(base_dir, 'results', 'transformer_training')
os.makedirs(results_dir, exist_ok=True)

# --- Load Data and Model ---
print("Loading test data, preprocessing objects, and best model...")
test_df = pd.read_csv(os.path.join(processed_data_dir, 'test_data.csv'))

with open(os.path.join(processed_data_dir, 'preprocessing_objects.pkl'), 'rb') as f:
    preprocessing_objects = pickle.load(f)

metadata_columns = [
    'age_normalized',
    'sex_female', 'sex_male', 'sex_unknown',
    'localization_abdomen', 'localization_acral', 'localization_back',
    'localization_chest', 'localization_ear', 'localization_face',
    'localization_foot', 'localization_genital', 'localization_hand',
    'localization_lower extremity', 'localization_neck', 'localization_scalp',
    'localization_trunk', 'localization_unknown', 'localization_upper extremity'
]

label_encoder = preprocessing_objects['label_encoder']
NUM_CLASSES = len(label_encoder.classes_)
class_names = label_encoder.classes_

# Re-create test generator
test_generator = MultiModalDataGenerator(
    dataframe=test_df,
    metadata_columns=metadata_columns,
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=False,
    augment=False
)

# Load the best model
best_model = tf.keras.models.load_model(os.path.join(results_dir, 'best_transformer_model.keras'))

# Get predictions
print("Generating predictions on test set...")
y_pred_proba = best_model.predict(test_generator)
y_pred = np.argmax(y_pred_proba, axis=1)
y_true = test_generator.labels

# --- Visualizations ---

# 1. Confusion Matrix Heatmap
print("Generating Confusion Matrix...")
cm = confusion_matrix(y_true, y_pred)
plt.figure(figsize=(10, 8))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix')
plt.ylabel('True Label')
plt.xlabel('Predicted Label')
plt.savefig(os.path.join(results_dir, 'confusion_matrix.png'))
plt.close()
print(f"Confusion Matrix saved to {os.path.join(results_dir, 'confusion_matrix.png')}")

# 2. Classification Report Bar Charts
print("Generating Classification Report Bar Charts...")
report = classification_report(y_true, y_pred, target_names=class_names, output_dict=True)
df_report = pd.DataFrame(report).transpose()

metrics = ['precision', 'recall', 'f1-score']
for metric in metrics:
    plt.figure(figsize=(12, 6))
    sns.barplot(x=df_report.index[:-3], y=df_report[metric][:-3], palette='viridis') # Exclude accuracy, macro avg, weighted avg
    plt.title(f'{metric.capitalize()} per Class')
    plt.ylabel(metric.capitalize())
    plt.xlabel('Class')
    plt.xticks(rotation=45, ha='right')
    plt.tight_layout()
    plt.savefig(os.path.join(results_dir, f'{metric}_per_class.png'))
    plt.close()
print(f"Classification Report Bar Charts saved to {results_dir}")

# 3. ROC Curves (One-vs-Rest)
print("Generating ROC Curves (One-vs-Rest)...")
y_true_binarized = label_binarize(y_true, classes=range(NUM_CLASSES))

plt.figure(figsize=(10, 8))
for i in range(NUM_CLASSES):
    fpr, tpr, _ = roc_curve(y_true_binarized[:, i], y_pred_proba[:, i])
    roc_auc = auc(fpr, tpr)
    plt.plot(fpr, tpr, label=f'ROC curve of class {class_names[i]} (area = {roc_auc:.2f})')

plt.plot([0, 1], [0, 1], 'k--', label='Random guess')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title('Receiver Operating Characteristic (ROC) Curves - One-vs-Rest')
plt.legend(loc="lower right")
plt.grid(True)
plt.savefig(os.path.join(results_dir, 'roc_curves.png'))
plt.close()
print(f"ROC Curves saved to {os.path.join(results_dir, 'roc_curves.png')}")

print("\nAll visualizations generated successfully!")