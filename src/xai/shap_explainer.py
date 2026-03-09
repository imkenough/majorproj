import shap
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import os
from src.data.loader import load_config
from src.models.transformer.transformer_ae import TransformerAE
import tensorflow as tf

class SHAPExplainer:
    def __init__(self, model, config=None):
        if config is None:
            self.config = load_config()
        else:
            self.config = config
            
        self.model = model
        self.background_samples = self.config['xai']['shap_background_samples']
        self.explain_samples = self.config['xai']['shap_explain_samples']
        self.top_features = self.config['xai']['top_features']
        self.shap_dir = self.config['results']['shap_dir']
        
        os.makedirs(self.shap_dir, exist_ok=True)

    def explain(self, X_background, X_explain, feature_names):
        """
        Explains the reconstruction error (MSE) using SHAP.
        """
        # Define a wrapper function that returns MSE
        def model_mse(x):
            x_tf = tf.convert_to_tensor(x, dtype=tf.float32)
            reconstructions = self.model(x_tf, training=False)
            mse = tf.reduce_mean(tf.square(x_tf - reconstructions), axis=1)
            return mse.numpy()

        # Create Explainer
        print(f"Initializing SHAP Explainer with {len(X_background)} background samples...")
        explainer = shap.Explainer(model_mse, X_background)
        
        print(f"Calculating SHAP values for {len(X_explain)} samples...")
        shap_values = explainer(X_explain)
        
        # Summary Plot
        plt.figure(figsize=(12, 8))
        shap.summary_plot(shap_values, X_explain, feature_names=feature_names, show=False, max_display=self.top_features)
        summary_path = os.path.join(self.shap_dir, "shap_summary.png")
        plt.savefig(summary_path)
        print(f"SHAP summary plot saved to {summary_path}")
        plt.close()
        
        return shap_values

if __name__ == "__main__":
    print("SHAPExplainer initialized.")
