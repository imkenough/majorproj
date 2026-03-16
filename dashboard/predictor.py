import pandas as pd
import numpy as np
import os
import yaml
import joblib
import tensorflow as tf
from src.data.loader import load_config
from src.models.transformer.transformer_ae import TransformerAE
from src.data.preprocessor import Preprocessor

class DashboardPredictor:
    def __init__(self, config_path="config.yaml"):
        self.config = load_config(config_path)
        
        # 1. Load Scaler
        scaler_path = "saved_models/scaler.joblib"
        if os.path.exists(scaler_path):
            self.scaler = joblib.load(scaler_path)
        else:
            raise FileNotFoundError(f"Scaler not found at {scaler_path}")
            
        # 2. Load Model
        self.model = TransformerAE(self.config)
        input_dim = self.config['transformer_ae']['input_dim']
        dummy_input = np.zeros((1, input_dim), dtype='float32')
        _ = self.model(dummy_input)
        
        weights_path = os.path.join(self.config['training']['checkpoint_dir'], "transformer_ae_final.weights.h5")
        if os.path.exists(weights_path):
            self.model.load_weights(weights_path)
            
        self.threshold = self.config['transformer_ae']['reconstruction_threshold']
        self.label_col = self.config['preprocessing']['label_column']

    def preprocess_input(self, df):
        """
        Cleans and scales the input. Detects if data is already scaled.
        """
        df.columns = df.columns.str.strip()
        if self.label_col in df.columns:
            df = df.drop(columns=[self.label_col])
            
        numeric_df = df.select_dtypes(include=[np.number])
        
        # HEURISTIC: Check if data is already scaled (all values between -0.1 and 1.1)
        is_already_scaled = (numeric_df.min().min() >= -0.1) and (numeric_df.max().max() <= 1.1)
        
        if is_already_scaled:
            print("Detected pre-scaled data. Skipping scaling step.")
            X_scaled = numeric_df.values.astype('float32')
        else:
            print("Applying scaling to raw data...")
            X_scaled = self.scaler.transform(numeric_df).astype('float32')
            
        return X_scaled, numeric_df.columns.tolist()

    def predict(self, X):
        X_tf = tf.convert_to_tensor(X, dtype=tf.float32)
        reconstructions = self.model(X_tf, training=False)
        mse = np.mean(np.power(X - reconstructions.numpy(), 2), axis=1)
        
        predictions = (mse > self.threshold).astype(int)
        return predictions, mse
