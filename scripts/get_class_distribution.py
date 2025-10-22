import pandas as pd
df = pd.read_csv('/Users/saileshmahesh/Documents/skin_lesion_classification/data/processed/full_dataset.csv')
print(df['dx'].value_counts())