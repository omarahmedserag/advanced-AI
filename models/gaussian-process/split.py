# split_heart.py
# Creates heart_train.csv and heart_test.csv with NO LEAKAGE
# Run once: python split_heart.py

import pandas as pd
from sklearn.model_selection import train_test_split

# Load your full heart dataset
df = pd.read_csv("heart.csv")  # ← Make sure this file exists

print(f"Total samples: {len(df)}")
print(f"Class distribution:\n{df['target'].value_counts()}")

# Stratified split (preserves class ratio)
train_df, test_df = train_test_split(
    df, 
    test_size=0.3, 
    stratify=df['target'], 
    random_state=42
)

# Save
train_df.to_csv("heart_train.csv", index=False)
test_df.to_csv("heart_test.csv", index=False)

print(f"\nSplit complete!")
print(f"Train: {len(train_df)} samples → heart_train.csv")
print(f"Test:  {len(test_df)} samples → heart_test.csv")
print(f"No data leakage. Ready for GPR!")