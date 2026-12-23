import os
import pandas as pd
import pickle

# === 1. Make sure config folder exists ===
os.makedirs("config", exist_ok=True)

# === 2. Load the dataset ===
df = pd.read_csv("data/fraud.csv")  # adjust path if needed

# === 3. Identify target column ===
target = "Fraud_Label" if "Fraud_Label" in df.columns else df.columns[-1]

# === 4. Separate numerical and categorical features ===
num_cols = [c for c in df.columns if c != target and df[c].dtype.kind in "bifc"]
cat_cols = [c for c in df.columns if c != target and c not in num_cols]

# === 5. Build configuration dictionary ===
synthetic_fraud_config = {
    "dataset_name": "SyntheticFraudDetection",
    "path": "data/synthetic_fraud_dataset.csv",
    "target": target,
    "numerical_features": num_cols,
    "categorical_features": cat_cols,
    "n_samples": len(df),
    "n_features": len(df.columns) - 1,
    "description": (
        "Configuration file for the Synthetic Fraud Detection dataset "
        "used in CMP9794M Advanced Artificial Intelligence Assignment. "
        "Contains dataset metadata for Bayesian and Gaussian network modeling."
    ),
}

# === 6. Save as a .pkl file ===
with open("config/config-syntheticfraud-pdf.pkl", "wb") as f:
    pickle.dump(synthetic_fraud_config, f)

print("✅ Saved configuration as config/config-syntheticfraud-pdf.pkl")

