# File: DataReader.py  (Rename to avoid conflict)
#############################################################################
# DataReader.py
#
# Reads CSV data for Gaussian Process Regression or classification models.
# Automatically encodes non-numeric data (object or string) into numeric form
# to avoid "could not convert string to float" errors.
#
# Version: 1.3 (Final) - FOR GPR ONLY
# Date: 2 November 2025
#############################################################################

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, LabelEncoder


class CSV_DataReader:
    def __init__(self):
        self.scaler = None  # Shared scaler

    def load_data(self, filename, standardise=True):
        print(f"\nLOADING and PROCESSING data from: {filename}")
        df = pd.read_csv(filename)

        # STEP 1: Encode categorical/string columns
        for col in df.columns:
            if df[col].dtype == 'object' or df[col].dtype.name == 'category':
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                print(f"Encoded column '{col}' → {len(le.classes_)} unique labels.")

        # STEP 2: Split X and y
        data = df.values
        X = data[:, :-1].astype(float)  # Features
        y = data[:, -1]                 # Target

        # STEP 3: Standardize
        if standardise:
            print("STANDARDISE_DATA=True")
            if self.scaler is None:
                self.scaler = StandardScaler()
                X = self.scaler.fit_transform(X)
            else:
                X = self.scaler.transform(X)
        else:
            print("STANDARDISE_DATA=False")

        print(f"Data loaded: {X.shape[0]} samples, {X.shape[1]} features.")
        return X, y
        
