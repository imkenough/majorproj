from src.data.loader import load_config, load_csv_files
from src.data.preprocessor import Preprocessor
from src.data.splitter import split_zeroday
import os
import yaml

def run_phase1():
    print("=== Phase 1: Data Preprocessing & Zero-Day Split ===")
    
    # 1. Load Config
    config = load_config()
    
    # 2. Load Raw Data (CICIDS 2017)
    raw_dir = config['data']['raw']['cicids']
    df = load_csv_files(raw_dir, "cicids")
    
    # 3. Clean Data
    preprocessor = Preprocessor(config)
    df = preprocessor.clean_data(df)
    
    # 4. Fit and Transform (Scaling)
    df = preprocessor.fit_transform(df, fit=True)
    
    # 5. Save Scaler
    preprocessor.save_scaler()
    
    # 6. Split into Train, Test-Known, Test-ZeroDay
    train_df, test_known_df, test_zeroday_df = split_zeroday(df, config)
    
    # 7. Update input_dim in config.yaml
    input_dim = len(train_df.columns) - 1 # excluding label
    config['transformer_ae']['input_dim'] = input_dim
    
    with open("config.yaml", "w") as f:
        yaml.dump(config, f, default_flow_style=False)
    
    print(f"Phase 1 Complete. Updated input_dim: {input_dim}")
    print(f"Train samples: {len(train_df)}")
    print(f"Test Known samples: {len(test_known_df)}")
    print(f"Test Zero-Day samples: {len(test_zeroday_df)}")

if __name__ == "__main__":
    run_phase1()
