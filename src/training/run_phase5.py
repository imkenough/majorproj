import pandas as pd
import numpy as np
import os
import yaml
import tensorflow as tf
from src.data.loader import load_config
from src.models.transformer.transformer_ae import TransformerAE
from src.training.trainer import Trainer
from src.training.adversarial import AdversarialAttacker

def run_phase5():
    print("=== Phase 5: Adversarial Robustness Evaluation ===")
    
    # 1. Load Config
    config = load_config()
    
    # 2. Load Model
    model = TransformerAE(config)
    # Build
    dummy_input = np.zeros((1, config['transformer_ae']['input_dim']), dtype='float32')
    _ = model(dummy_input)
    
    weights_path = os.path.join(config['training']['checkpoint_dir'], "transformer_ae_final.weights.h5")
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    trainer = Trainer(model, config)
    threshold = config['transformer_ae']['reconstruction_threshold']
    
    # 3. Load Zero-Day Attack Data
    test_zeroday_path = config['data']['splits']['test_zeroday']
    label_col = config['preprocessing']['label_column']
    
    df_zeroday = pd.read_csv(test_zeroday_path)
    X_clean = df_zeroday.drop(columns=[label_col]).values.astype('float32')
    
    print(f"Loaded {len(X_clean)} clean Zero-Day attack samples.")
    
    # 4. Generate Adversarial Attacks
    # We use a small epsilon from config
    attacker = AdversarialAttacker(model, config)
    
    print(f"Generating adversarial samples using FGSM (epsilon={config['adversarial']['epsilon']})...")
    X_adv = attacker.generate_fgsm_samples(X_clean)
    
    # 5. Compare Detection Rates
    errors_clean = trainer.get_reconstruction_error(X_clean)
    y_pred_clean = (errors_clean > threshold).astype(int)
    dr_clean = np.mean(y_pred_clean == 1)
    
    errors_adv = trainer.get_reconstruction_error(X_adv)
    y_pred_adv = (errors_adv > threshold).astype(int)
    dr_adv = np.mean(y_pred_adv == 1)
    
    print("\n--- Adversarial Attack Results ---")
    print(f"Clean Detection Rate (Recall):       {dr_clean:.4f}")
    print(f"Adversarial Detection Rate (Recall): {dr_adv:.4f}")
    print(f"Detection Drop (Evasion Rate):      {(dr_clean - dr_adv):.4f}")
    
    # 6. (Optional) Adversarial Retraining - Just show the code logic for the paper
    print("\nAdversarial training involves retraining with both clean and adversarial samples.")
    print("To implement: model.fit(X_combined, X_combined, ...)")
    
    # Save a small report entry
    robustness_results = pd.DataFrame([{
        "epsilon": config['adversarial']['epsilon'],
        "clean_dr": dr_clean,
        "adversarial_dr": dr_adv,
        "drop": dr_clean - dr_adv
    }])
    robustness_results.to_csv("results/adversarial_robustness.csv", index=False)
    print(f"Robustness results saved to results/adversarial_robustness.csv")

if __name__ == "__main__":
    run_phase5()
