import pandas as pd
from sklearn.preprocessing import LabelEncoder

# Load your dataset
datafile_name = "data/heart_test.csv"
df = pd.read_csv(datafile_name)

# Encode all non-numeric columns
for col in df.columns:
    if df[col].dtype == 'object':
        le = LabelEncoder()
        df[col] = le.fit_transform(df[col].astype(str))

# Save the encoded dataset back
encoded_path = "data/heart_encoded_test.csv"
df.to_csv(encoded_path, index=False)
print(f"✅ Encoded categorical variables and saved to {encoded_path}")