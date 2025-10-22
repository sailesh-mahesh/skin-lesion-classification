import pandas as pd
import os
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler

import pickle

# Define the base directory and data paths
base_dir = os.path.dirname(os.path.realpath(__file__))
project_root = os.path.join(base_dir, '..', '..')
raw_data_dir = os.path.join(project_root, 'data', 'raw')
processed_data_dir = os.path.join(project_root, 'data', 'processed')

# Create processed data directory if it doesn't exist
os.makedirs(processed_data_dir, exist_ok=True)

# Load the dataset
data_path = os.path.join(processed_data_dir, 'full_dataset.csv')
if not os.path.exists(data_path):
    # If full_dataset.csv doesn't exist, we need to create it from raw data
    print("full_dataset.csv not found. Please ensure the dataset is properly prepared.")
    print(f"Looking for data in: {raw_data_dir}")
    
df = pd.read_csv(data_path)

print(f"Dataset loaded with {len(df)} samples")
print(f"Unique diagnoses: {df['dx'].value_counts()}")
print(f"Age statistics: mean={df['age'].mean():.1f}, std={df['age'].std():.1f}")
print(f"Sex distribution: {df['sex'].value_counts()}")
print(f"Localization distribution: {df['localization'].value_counts()}")

# --- Preprocessing ---

# 1. Handle missing values
age_mean = df['age'].mean()
df['age'].fillna(age_mean, inplace=True)
print(f"Filled {df['age'].isna().sum()} missing age values with mean: {age_mean:.1f}")

# 2. Prepare metadata features for multi-modal learning
# Normalize age to [0, 1] range for better neural network training
age_scaler = StandardScaler()
df['age_normalized'] = age_scaler.fit_transform(df[['age']])

# One-hot encode categorical variables with proper handling
categorical_features = ['dx_type', 'sex', 'localization']
df_encoded = pd.get_dummies(df, columns=categorical_features, drop_first=False)

# Label encode the target variable
label_encoder = LabelEncoder()
df_encoded['dx_encoded'] = label_encoder.fit_transform(df_encoded['dx'])

# Create a mapping of encoded labels to class names
class_mapping = dict(zip(label_encoder.transform(label_encoder.classes_), label_encoder.classes_))
print(f"\nClass mapping: {class_mapping}")

# 3. Prepare metadata feature columns for multi-modal model
# Get all metadata feature columns (excluding image path and target)
metadata_columns = [col for col in df_encoded.columns if col not in 
                   ['lesion_id', 'image_id', 'dx', 'dx_encoded', 'path', 'age']]
metadata_columns.append('age_normalized')

print(f"\nMetadata features ({len(metadata_columns)}): {metadata_columns}")

# 4. Split the data (70% train, 15% val, 15% test)
# First, split into train (70%) and temp (30%)
train_df, temp_df = train_test_split(
    df_encoded, test_size=0.3, random_state=42, stratify=df_encoded['dx_encoded']
)

# Split temp into validation (50% of 30% = 15%) and test (50% of 30% = 15%)
val_df, test_df = train_test_split(
    temp_df, test_size=0.5, random_state=42, stratify=temp_df['dx_encoded']
)



# --- Save the data and preprocessing objects ---
save_path_train = os.path.join(processed_data_dir, 'train_data.csv')
save_path_val = os.path.join(processed_data_dir, 'val_data.csv')
save_path_test = os.path.join(processed_data_dir, 'test_data.csv')

train_df.to_csv(save_path_train, index=False)
val_df.to_csv(save_path_val, index=False)
test_df.to_csv(save_path_test, index=False)

# Save preprocessing objects for consistent inference
preprocessing_objects = {
    'age_scaler': age_scaler,
    'label_encoder': label_encoder,
    'class_mapping': class_mapping,
    'metadata_columns': metadata_columns,
    'num_classes': len(label_encoder.classes_)
}

with open(os.path.join(processed_data_dir, 'preprocessing_objects.pkl'), 'wb') as f:
    pickle.dump(preprocessing_objects, f)

print(f"\nSuccessfully preprocessed and saved the data.")
print(f"Training set size: {len(train_df)}")
print(f"Validation set size: {len(val_df)}")
print(f"Test set size: {len(test_df)}")
print(f"Number of classes: {len(label_encoder.classes_)}")
print(f"Number of metadata features: {len(metadata_columns)}")
