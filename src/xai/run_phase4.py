import pandas as pd
import numpy as np
import os
import yaml
from src.data.loader import load_config
from src.models.transformer.transformer_ae import TransformerAE
from src.xai.shap_explainer import SHAPExplainer

def run_phase4():
    print("=== Phase 4: XAI with SHAP ===")
    
    # 1. Load Config
    config = load_config()
    
    # 2. Load Model
    model = TransformerAE(config)
    # Build it
    dummy_input = np.zeros((1, config['transformer_ae']['input_dim']), dtype='float32')
    _ = model(dummy_input)
    
    weights_path = os.path.join(config['training']['checkpoint_dir'], "transformer_ae_final.weights.h5")
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    # 3. Load Test Data for explanation
    test_zeroday_path = config['data']['splits']['test_zeroday']
    train_path = config['data']['splits']['train']
    
    label_col = config['preprocessing']['label_column']
    
    print(f"Loading data for explanation...")
    df_train = pd.read_csv(train_path, nrows=1000) # just for background
    df_zeroday = pd.read_csv(test_zeroday_path)
    
    feature_names = df_train.drop(columns=[label_col]).columns.tolist()
    
    X_background = df_train.drop(columns=[label_col]).values.astype('float32')
    X_explain = df_zeroday.drop(columns=[label_col]).values.astype('float32')
    
    # Subset for speed
    X_background = X_background[:config['xai']['shap_background_samples']]
    X_explain = X_explain[:config['xai']['shap_explain_samples']]
    
    # 4. Run SHAP
    explainer = SHAPExplainer(model, config)
    shap_values = explainer.explain(X_background, X_explain, feature_names)
    
    print("Phase 4 Complete. SHAP plots saved in results/shap_plots/")

if __name__ == "__main__":
    run_phase4()
