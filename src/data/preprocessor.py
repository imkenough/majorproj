import pandas as pd
import numpy as np
import joblib
import os
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from src.data.loader import load_config

class Preprocessor:
    def __init__(self, config=None):
        if config is None:
            self.config = load_config()
        else:
            self.config = config
            
        self.scaler_type = self.config['preprocessing']['scaler']
        self.handle_missing = self.config['preprocessing']['handle_missing']
        self.handle_inf = self.config['preprocessing']['handle_inf']
        self.drop_duplicates = self.config['preprocessing']['drop_duplicates']
        self.label_col = self.config['preprocessing']['label_column']
        self.benign_label = self.config['preprocessing']['benign_label']
        
        if self.scaler_type == 'minmax':
            self.scaler = MinMaxScaler()
        elif self.scaler_type == 'standard':
            self.scaler = StandardScaler()
        else:
            self.scaler = None

    def clean_data(self, df):
        """
        Cleans the dataframe: handles missing, infinite, and duplicates.
        """
        print("Initial shape:", df.shape)
        
        # Handle Inf values
        if self.handle_inf:
            df.replace([np.inf, -np.inf], np.nan, inplace=True)
            
        # Handle Missing values
        if self.handle_missing == "drop":
            df.dropna(inplace=True)
        elif self.handle_missing == "impute_mean":
            df.fillna(df.mean(numeric_only=True), inplace=True)
        elif self.handle_missing == "impute_median":
            df.fillna(df.median(numeric_only=True), inplace=True)
            
        # Drop duplicates
        if self.drop_duplicates:
            df.drop_duplicates(inplace=True)
            
        # Strip labels if they are strings
        if df[self.label_col].dtype == 'object':
            df[self.label_col] = df[self.label_col].str.strip()
            
        print("Cleaned shape:", df.shape)
        return df

    def fit_transform(self, df, fit=True):
        """
        Scales numeric features.
        """
        # Separate features and label
        X = df.drop(columns=[self.label_col])
        y = df[self.label_col]
        
        # Identify numeric columns
        numeric_cols = X.select_dtypes(include=[np.number]).columns.tolist()
        
        if fit:
            X_scaled = self.scaler.fit_transform(X[numeric_cols])
        else:
            X_scaled = self.scaler.transform(X[numeric_cols])
            
        X_df = pd.DataFrame(X_scaled, columns=numeric_cols, index=X.index)
        
        return pd.concat([X_df, y], axis=1)

    def binary_label(self, y):
        """
        Converts labels to binary (0 for Benign, 1 for Attack).
        """
        return (y != self.benign_label).astype(int)

    def save_scaler(self, path="saved_models/scaler.joblib"):
        """Saves the fitted scaler."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        joblib.dump(self.scaler, path)
        print(f"Scaler saved to {path}")

    def load_scaler(self, path="saved_models/scaler.joblib"):
        """Loads a fitted scaler."""
        self.scaler = joblib.load(path)
        print(f"Scaler loaded from {path}")

if __name__ == "__main__":
    # Test preprocessor
    config = load_config()
    pre = Preprocessor(config)
    print("Preprocessor initialized.")
