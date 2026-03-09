import pandas as pd
import numpy as np
import os
import yaml
import tensorflow as tf
from src.data.loader import load_config
from src.models.transformer.transformer_ae import TransformerAE
from src.training.trainer import Trainer

def run_phase2():
    print("=== Phase 2: Transformer Autoencoder Training ===")
    
    # 1. Load Config
    config = load_config()
    
    # 2. Load Training Data
    train_path = config['data']['splits']['train']
    print(f"Loading training data from {train_path}...")
    train_df = pd.read_csv(train_path)
    
    # Drop labels for training (unsupervised)
    label_col = config['preprocessing']['label_column']
    X_train = train_df.drop(columns=[label_col]).values.astype('float32')
    
    # 3. Initialize Model
    model = TransformerAE(config)
    trainer = Trainer(model, config)
    
    # 4. Handle subset for CPU training
    if len(tf.config.list_physical_devices('GPU')) == 0:
        print("No GPU detected, using subset of 50,000 for training speed.")
        X_train = X_train[:500000] # Use more for training but fewer epochs
        trainer.epochs = 2 # Very few epochs for demo
        X_train = X_train[:50000] # Actually use less for speed
    
    # Use 10% for validation
    val_split = 0.1
    idx = int(len(X_train) * (1 - val_split))
    X_val = X_train[idx:]
    X_train_final = X_train[:idx]
    
    print(f"Final training set: {len(X_train_final)}")
    print(f"Validation set: {len(X_val)}")
    
    # 5. Train Model
    history = trainer.train(X_train_final, X_val)
    
    # 6. Determine Reconstruction Threshold (95th percentile of train error)
    print("Calculating reconstruction threshold...")
    # Use a subset of train data for threshold calculation to save time
    train_errors = trainer.get_reconstruction_error(X_train_final[:100000])
    threshold = np.percentile(train_errors, 95)
    
    # 7. Update config with threshold
    config['transformer_ae']['reconstruction_threshold'] = float(threshold)
    with open("config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)
        
    print(f"Phase 2 Complete. Reconstruction Threshold set to: {threshold}")
    
    # Save the model
    model_save_path = os.path.join(config['training']['checkpoint_dir'], "transformer_ae_final.weights.h5")
    model.save_weights(model_save_path) 
    print(f"Final weights saved to {model_save_path}")

if __name__ == "__main__":
    run_phase2()
