
import os
import pandas as pd
import numpy as np
import tensorflow as tf
import pickle
from sklearn.metrics import (
    classification_report, confusion_matrix, roc_auc_score, 
    cohen_kappa_score, matthews_corrcoef
)

from src.models.hybrid_model import build_cnn_hybrid_transformer
from src.data.data_generators import MultiModalDataGenerator

# --- Configuration ---
IMG_SIZE = 224
BATCH_SIZE = 32
EPOCHS = 10 # Increased epochs for a more complex model
LEARNING_RATE = 1e-4 # Lower learning rate for fine-tuning

# --- Paths ---
base_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
processed_data_dir = os.path.join(base_dir, 'data', 'processed')
results_dir = os.path.join(base_dir, 'results', 'transformer_training')
os.makedirs(results_dir, exist_ok=True)

# --- Load Data ---
print("Loading datasets...")
# Use the SMOTE-balanced training data
train_df = pd.read_csv(os.path.join(processed_data_dir, 'train_data_smote.csv'))
val_df = pd.read_csv(os.path.join(processed_data_dir, 'val_data.csv'))
test_df = pd.read_csv(os.path.join(processed_data_dir, 'test_data.csv'))

# --- Load Preprocessing Objects ---
with open(os.path.join(processed_data_dir, 'preprocessing_objects.pkl'), 'rb') as f:
    preprocessing_objects = pickle.load(f)


# Define the metadata columns that are actually in the SMOTE'd data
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

# --- Create Data Generators ---
print("Creating data generators...")
train_generator = MultiModalDataGenerator(
    dataframe=train_df,
    metadata_columns=metadata_columns,
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=True,
    augment=True
)

val_generator = MultiModalDataGenerator(
    dataframe=val_df,
    metadata_columns=metadata_columns,
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=False,
    augment=False
)

test_generator = MultiModalDataGenerator(
    dataframe=test_df,
    metadata_columns=metadata_columns,
    batch_size=BATCH_SIZE,
    image_size=(IMG_SIZE, IMG_SIZE),
    shuffle=False,
    augment=False
)

# --- Build Model ---
print("Building CNN-Hybrid Transformer model...")
model = build_cnn_hybrid_transformer(
    image_shape=(IMG_SIZE, IMG_SIZE, 3),
    num_metadata_features=len(metadata_columns),
    num_classes=NUM_CLASSES
)

# model.summary()

# --- Compile Model ---
print("Compiling model...")
model.compile(
    optimizer=tf.keras.optimizers.Adam(learning_rate=LEARNING_RATE),
    loss='sparse_categorical_crossentropy',
    metrics=['sparse_categorical_accuracy']
)

# --- Callbacks ---
checkpoint_path = os.path.join(results_dir, 'best_transformer_model.keras')

checkpoint = tf.keras.callbacks.ModelCheckpoint(
    filepath=checkpoint_path,
    save_best_only=True,
    monitor='val_sparse_categorical_accuracy',
    mode='max',
    verbose=1
)

early_stopping = tf.keras.callbacks.EarlyStopping(
    monitor='val_loss',
    patience=5, # Stop if validation loss doesn't improve for 5 epochs
    mode='min',
    restore_best_weights=True,
    verbose=1
)

reduce_lr = tf.keras.callbacks.ReduceLROnPlateau(
    monitor='val_loss',
    factor=0.2,
    patience=2,
    min_lr=1e-6,
    verbose=1
)

# --- Train Model ---
print("\nStarting model training...")
history = model.fit(
    train_generator,
    epochs=EPOCHS,
    validation_data=val_generator,
    callbacks=[checkpoint, early_stopping, reduce_lr]
)

print("\nModel training finished.")

# --- Evaluation ---
print("\nEvaluating the best model on the test set...")

# Load the best model saved by ModelCheckpoint
best_model = tf.keras.models.load_model(checkpoint_path)

# Get predictions
y_pred_proba = best_model.predict(test_generator)
y_pred = np.argmax(y_pred_proba, axis=1)

# Get true labels from the test generator
y_true = test_generator.labels

# --- Generate and Save Comprehensive Report ---
report_path = os.path.join(results_dir, 'evaluation_report.txt')

with open(report_path, 'w') as f:
    f.write("=====================================================\n")
    f.write("          CNN-Hybrid Transformer Evaluation Report         \n")
    f.write("=====================================================\n\n")

    # 1. Classification Report
    f.write("\n--- Classification Report ---\n")
    report = classification_report(y_true, y_pred, target_names=label_encoder.classes_)
    f.write(report)
    print(report)

    # 2. Confusion Matrix
    f.write("\n--- Confusion Matrix ---\n")
    conf_matrix = confusion_matrix(y_true, y_pred)
    f.write(str(conf_matrix))
    print("\nConfusion Matrix:")
    print(conf_matrix)

    # 3. Overall Metrics
    loss, accuracy = best_model.evaluate(test_generator, verbose=0)
    auc_score = roc_auc_score(y_true, y_pred_proba, multi_class='ovr')
    kappa = cohen_kappa_score(y_true, y_pred)
    mcc = matthews_corrcoef(y_true, y_pred)

    f.write("\n--- Overall Performance Metrics ---\n")
    f.write(f"Test Loss: {loss:.4f}\n")
    f.write(f"Test Accuracy: {accuracy:.4f}\n")
    f.write(f"AUC (OvR): {auc_score:.4f}\n")
    f.write(f"Cohen's Kappa: {kappa:.4f}\n")
    f.write(f"Matthews Correlation Coefficient: {mcc:.4f}\n")

    print(f"\nTest Loss: {loss:.4f}")
    print(f"Test Accuracy: {accuracy:.4f}")
    print(f"AUC (OvR): {auc_score:.4f}")
    print(f"Cohen's Kappa: {kappa:.4f}")
    print(f"Matthews Correlation Coefficient: {mcc:.4f}")

print(f"\nEvaluation report saved to {report_path}")
