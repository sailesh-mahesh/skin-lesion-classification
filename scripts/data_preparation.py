
import pandas as pd
import os
from glob import glob

# Define the base directory
base_dir = os.path.dirname(os.path.realpath(__file__))

# Load the metadata
metadata_path = os.path.join(base_dir, 'HAM10000_metadata.csv')
df = pd.read_csv(metadata_path)

# Get all image paths
image_paths = glob(os.path.join(base_dir, 'HAM10000_images_part_*', '*.jpg'))

# Create a dictionary mapping image_id to the full image path
# e.g., {'ISIC_0024306': '/path/to/ISIC_0024306.jpg'}
image_path_map = {os.path.splitext(os.path.basename(p))[0]: p for p in image_paths}

# Add a new 'path' column to the dataframe
df['path'] = df['image_id'].map(image_path_map)

# Save the new dataframe to a CSV file
output_path = os.path.join(base_dir, 'full_dataset.csv')
df.to_csv(output_path, index=False)

print(f"Successfully created {output_path}")
print("New dataframe head:")
print(df.head())
