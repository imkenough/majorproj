import pandas as pd
import yaml
import os
from glob import glob
from tqdm import tqdm

def load_config(config_path="config.yaml"):
    """Loads central configuration file."""
    with open(config_path, "r") as f:
        config = yaml.safe_load(f)
    return config

def load_csv_files(dir_path, dataset_name="cicids"):
    """
    Loads all CSV files from a directory and concatenates them.
    Handles column name cleaning for CICIDS.
    """
    files = glob(os.path.join(dir_path, "*.csv"))
    if not files:
        raise FileNotFoundError(f"No CSV files found in {dir_path}")
    
    df_list = []
    print(f"Loading {dataset_name} files from {dir_path}...")
    
    for f in tqdm(files):
        try:
            # CICIDS 2017 often has encoding issues with default utf-8
            df = pd.read_csv(f, encoding='latin1', low_memory=False)
            
            # Basic cleaning for CICIDS
            if dataset_name == "cicids":
                # Strip leading/trailing spaces from column names
                df.columns = df.columns.str.strip()
                # Clean labels: remove non-ASCII and collapse multiple spaces
                if 'Label' in df.columns:
                    df['Label'] = df['Label'].astype(str).str.replace(r'[^\x00-\x7F]+', ' ', regex=True)
                    df['Label'] = df['Label'].str.replace(r'\s+', ' ', regex=True).str.strip()
            
            df_list.append(df)
        except Exception as e:
            print(f"Error loading {f}: {e}")
            
    combined_df = pd.concat(df_list, axis=0, ignore_index=True)
    return combined_df

if __name__ == "__main__":
    # Test loading config
    config = load_config()
    print("Config loaded successfully.")
    
    # Test loading a few files if needed
    # cicids_df = load_csv_files(config['data']['raw']['cicids'], "cicids")
    # print(f"Loaded CICIDS with shape: {cicids_df.shape}")
