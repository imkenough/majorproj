import pandas as pd
from sklearn.model_selection import train_test_split
from src.data.loader import load_config
import os

def split_zeroday(df, config=None):
    """
    Splits the data into known and zero-day sets based on attack families.
    """
    if config is None:
        config = load_config()
    
    label_col = config['preprocessing']['label_column']
    benign_label = config['preprocessing']['benign_label']
    holdout_families = config['zeroday_split']['cicids_holdout_families']
    train_ratio = config['zeroday_split']['train_ratio']
    
    print(f"Splitter: Using label column '{label_col}' with benign label '{benign_label}'")
    print(f"Splitter: Zero-day holdout families: {holdout_families}")
    
    # 1. Isolate zero-day (holdout) attacks
    zeroday_mask = df[label_col].isin(holdout_families)
    df_zeroday = df[zeroday_mask]
    
    # 2. Isolate known data (Benign + Known Attacks)
    df_known = df[~zeroday_mask]
    
    print(f"Total samples: {len(df)}")
    print(f"Zero-day samples: {len(df_zeroday)}")
    print(f"Known data samples (Benign + Known Attacks): {len(df_known)}")
    
    # 3. Split known data into train and test sets
    train_df, test_known_df = train_test_split(df_known, train_size=train_ratio, random_state=42, stratify=df_known[label_col])
    
    print(f"Train size (known): {len(train_df)}")
    print(f"Test known size: {len(test_known_df)}")
    
    # Save to files
    splits_dir = os.path.dirname(config['data']['splits']['train'])
    os.makedirs(splits_dir, exist_ok=True)
    
    train_df.to_csv(config['data']['splits']['train'], index=False)
    test_known_df.to_csv(config['data']['splits']['test_known'], index=False)
    df_zeroday.to_csv(config['data']['splits']['test_zeroday'], index=False)
    
    print("Splits saved to:", splits_dir)
    return train_df, test_known_df, df_zeroday

if __name__ == "__main__":
    config = load_config()
    print("Splitter initialized.")
