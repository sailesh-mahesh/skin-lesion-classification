#!/usr/bin/env python3
"""
Fix image paths in processed CSV files to point to correct HAM10000 directories
"""

import pandas as pd
import os

def fix_paths():
    # Define paths
    processed_dir = './data/processed'
    csv_files = ['train_data.csv', 'val_data.csv', 'test_data.csv', 'full_dataset.csv']
    
    for csv_file in csv_files:
        csv_path = os.path.join(processed_dir, csv_file)
        if not os.path.exists(csv_path):
            print(f"Skipping {csv_file} - file not found")
            continue
            
        print(f"Fixing paths in {csv_file}...")
        
        # Read the CSV
        df = pd.read_csv(csv_path)
        
        # Fix the paths - replace the old path with the correct one
        df['path'] = df['path'].str.replace(
            '/Users/saileshmahesh/Documents/skin_lesion_classification/HAM10000_images_part_1/',
            '/Users/saileshmahesh/Documents/skin_lesion_classification/data/raw/HAM10000_images_part_1/'
        )
        df['path'] = df['path'].str.replace(
            '/Users/saileshmahesh/Documents/skin_lesion_classification/HAM10000_images_part_2/',
            '/Users/saileshmahesh/Documents/skin_lesion_classification/data/raw/HAM10000_images_part_2/'
        )
        
        # Save back to CSV
        df.to_csv(csv_path, index=False)
        print(f"Updated {len(df)} records in {csv_file}")

if __name__ == "__main__":
    fix_paths()
    print("✅ All paths fixed!")