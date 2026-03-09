import pandas as pd
import numpy as np
import os
import yaml
from src.data.loader import load_config
from src.models.transformer.transformer_ae import TransformerAE
from src.training.trainer import Trainer
from sklearn.metrics import f1_score
from src.evaluation.metrics import calculate_metrics, plot_confusion_matrix

def run_phase3():
    print("=== Phase 3: Evaluation & Zero-Day Detection Performance ===")
    
    # 1. Load Config
    config = load_config()
    
    # 2. Load Model
    model = TransformerAE(config)
    # Build it with dummy data to load weights
    dummy_input = np.zeros((1, config['transformer_ae']['input_dim']), dtype='float32')
    _ = model(dummy_input)
    
    weights_path = os.path.join(config['training']['checkpoint_dir'], "transformer_ae_final.weights.h5")
    model.load_weights(weights_path)
    print(f"Loaded weights from {weights_path}")
    
    trainer = Trainer(model, config)
    threshold = config['transformer_ae']['reconstruction_threshold']
    print(f"Using reconstruction threshold: {threshold}")
    
    # 3. Load Test Data
    test_known_path = config['data']['splits']['test_known']
    test_zeroday_path = config['data']['splits']['test_zeroday']
    
    label_col = config['preprocessing']['label_column']
    benign_label = config['preprocessing']['benign_label']
    
    print(f"Loading test data...")
    df_known = pd.read_csv(test_known_path)
    df_zeroday = pd.read_csv(test_zeroday_path)
    
    # 4. Evaluate on Known Data
    X_known = df_known.drop(columns=[label_col]).values.astype('float32')
    y_known = (df_known[label_col] != benign_label).astype(int)
    
    errors_known = trainer.get_reconstruction_error(X_known)
    y_pred_known = (errors_known > threshold).astype(int)
    
    print("\n--- Evaluation on Known Data (Mixed Benign + Known Attacks) ---")
    calculate_metrics(y_known, y_pred_known, label="Known Data")
    plot_confusion_matrix(y_known, y_pred_known, save_path="results/figures/confusion_known.png", title="Confusion Matrix (Known Data)")
    
    # 5. Evaluate on Zero-Day Data
    # For Zero-Day, all samples are attacks (label=1)
    X_zeroday = df_zeroday.drop(columns=[label_col]).values.astype('float32')
    y_zeroday = np.ones(len(X_zeroday)) # All are attacks
    
    errors_zeroday = trainer.get_reconstruction_error(X_zeroday)
    y_pred_zeroday = (errors_zeroday > threshold).astype(int)
    
    print("\n--- Evaluation on Zero-Day Data (True UNSEEN Attacks) ---")
    # Accuracy here is essentially the Detection Rate (Recall) since all are attacks
    acc_zeroday = np.mean(y_pred_zeroday == y_zeroday)
    print(f"Zero-Day Detection Rate (Accuracy on holdout families): {acc_zeroday:.4f}")
    
    # 6. Per-Family Analysis for Zero-Day
    print("\nPer-Family Zero-Day Detection Rate:")
    df_zeroday['pred'] = y_pred_zeroday
    family_results = df_zeroday.groupby(label_col)['pred'].mean()
    print(family_results)
    
    # 7. Save results to CSV
    metrics_summary = pd.DataFrame([{
        "dataset": "CICIDS 2017",
        "known_f1": f1_score(y_known, y_pred_known),
        "zeroday_detection_rate": acc_zeroday
    }])
    metrics_summary.to_csv(config['results']['metrics_csv'], index=False)
    print(f"Results saved to {config['results']['metrics_csv']}")

if __name__ == "__main__":
    run_phase3()
