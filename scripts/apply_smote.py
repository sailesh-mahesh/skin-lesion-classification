
import pandas as pd
from imblearn.over_sampling import SMOTENC
import numpy as np

# Load the training data
train_df = pd.read_csv("data/processed/train_data.csv")

# Define the feature columns and the target column
feature_columns = [
    'age_normalized', 
    'sex_female', 'sex_male', 'sex_unknown',
    'localization_abdomen', 'localization_acral', 'localization_back',
    'localization_chest', 'localization_ear', 'localization_face',
    'localization_foot', 'localization_genital', 'localization_hand',
    'localization_lower extremity', 'localization_neck', 'localization_scalp',
    'localization_trunk', 'localization_unknown', 'localization_upper extremity'
]

target_column = 'dx_encoded'

X = train_df[feature_columns]
y = train_df[target_column]

# Identify the indices of categorical features
# All features except for age_normalized are categorical
categorical_features_indices = list(range(1, len(feature_columns)))

# Instantiate SMOTENC
smote_nc = SMOTENC(categorical_features=categorical_features_indices, random_state=42, k_neighbors=5)

# Fit and resample the data
X_resampled, y_resampled = smote_nc.fit_resample(X, y)

# Create a new dataframe from the resampled data
resampled_df = pd.DataFrame(X_resampled, columns=feature_columns)
resampled_df[target_column] = y_resampled

# The image_id and path columns are lost during SMOTE, we need to add them back.
# We can't perfectly recreate the link for new synthetic samples, so we will
# sample from existing images for the same class.
image_path_map = train_df.groupby('dx_encoded')['path'].apply(list)
image_id_map = train_df.groupby('dx_encoded')['image_id'].apply(list)

def get_random_image_info(dx_encoded, image_path_map, image_id_map):
    paths = image_path_map[dx_encoded]
    ids = image_id_map[dx_encoded]
    idx = np.random.randint(0, len(paths))
    return paths[idx], ids[idx]

new_paths = []
new_image_ids = []
for _, row in resampled_df.iterrows():
    dx_encoded = row[target_column]
    path, image_id = get_random_image_info(dx_encoded, image_path_map, image_id_map)
    new_paths.append(path)
    new_image_ids.append(image_id)

resampled_df['path'] = new_paths
resampled_df['image_id'] = new_image_ids

# We also need to add back the original 'dx' column
dx_map = train_df[['dx_encoded', 'dx']].drop_duplicates().set_index('dx_encoded')['dx'].to_dict()
resampled_df['dx'] = resampled_df['dx_encoded'].map(dx_map)


# Save the new dataframe
resampled_df.to_csv("data/processed/train_data_smote.csv", index=False)

print("SMOTE applied successfully.")
print("New class distribution:")
print(resampled_df['dx'].value_counts())
