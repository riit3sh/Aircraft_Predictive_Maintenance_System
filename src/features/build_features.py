import pandas as pd
import numpy as np
import logging
from pathlib import Path
import sys

# Add project root to path for imports
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.config import (
    RAW_DATA_DIR, PROCESSED_DATA_DIR, 
    INDEX_COLS, SETTING_COLS, SENSOR_COLS, 
    WINDOW_SIZE, LAG_STEPS, TARGET_WINDOW
)

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def load_data():
    """Load raw data from TXT files."""
    try:
        train_df = pd.read_csv(RAW_DATA_DIR / "train_FD001.txt", sep=r"\s+", header=None, names=INDEX_COLS + SETTING_COLS + SENSOR_COLS)
        test_df = pd.read_csv(RAW_DATA_DIR / "test_FD001.txt", sep=r"\s+", header=None, names=INDEX_COLS + SETTING_COLS + SENSOR_COLS)
        rul_df = pd.read_csv(RAW_DATA_DIR / "RUL_FD001.txt", sep=r"\s+", header=None, names=["RUL_end"])
        return train_df, test_df, rul_df
    except FileNotFoundError as e:
        logger.error(f"Data file not found: {e}")
        raise

def process_dataframe(df, is_test=False, rul_df=None):
    """
    Process dataframe: RUL calculation, Target creation, Feature Engineering.
    """
    df = df.copy()
    
    # Sort
    df = df.sort_values(by=["unit_id", "cycle"]).reset_index(drop=True)
    
    # 1. RUL Calculation
    if not is_test:
        # Train: Run-to-failure. RUL = Max Cycle - Current Cycle
        max_cycles = df.groupby("unit_id")["cycle"].max()
        df = df.merge(max_cycles.rename("max_cycle"), on="unit_id")
        df["RUL"] = df["max_cycle"] - df["cycle"]
        df.drop("max_cycle", axis=1, inplace=True)
    else:
        # Test: Truncated. RUL = RUL_end + (Max Cycle - Current Cycle)
        # Add unit_id to rul_df (assuming it matches 1-based index)
        rul_df["unit_id"] = rul_df.index + 1
        
        max_cycles = df.groupby("unit_id")["cycle"].max()
        df = df.merge(max_cycles.rename("max_cycle"), on="unit_id")
        df = df.merge(rul_df[["unit_id", "RUL_end"]], on="unit_id")
        
        df["RUL"] = df["RUL_end"] + df["max_cycle"] - df["cycle"]
        df.drop(["max_cycle", "RUL_end"], axis=1, inplace=True)

    # 2. Target Creation
    # Binary: Failure within TARGET_WINDOW cycles
    df["target"] = (df["RUL"] <= TARGET_WINDOW).astype(int)
    
    # 3. Feature Engineering
    logger.info(f"Generating features (Window={WINDOW_SIZE}, Lags={LAG_STEPS})...")
    
    features = SENSOR_COLS + SETTING_COLS
    
    # Group by unit_id for rolling ops
    grouped = df.groupby("unit_id")
    
    for col in SENSOR_COLS:
        # Rolling Mean
        df[f"{col}_mean_{WINDOW_SIZE}"] = grouped[col].transform(lambda x: x.rolling(window=WINDOW_SIZE).mean())
        # Rolling Std
        df[f"{col}_std_{WINDOW_SIZE}"] = grouped[col].transform(lambda x: x.rolling(window=WINDOW_SIZE).std())
        
        # Lag Features
        for lag in LAG_STEPS:
            df[f"{col}_lag_{lag}"] = grouped[col].shift(lag)
            
    # Total Cycles (already in 'cycle' column)
    # df['total_cycles'] = df['cycle'] 
    
    # Drop rows with NaN (due to rolling/lag)
    # For training: drop check NaNs
    # For testing: be careful not to drop the last rows if possible, but rolling needs history.
    # Usually dropna() is fine as long as we have enough history.
    df = df.dropna()
    
    return df

def main():
    logger.info("Starting data processing...")
    
    # Load
    train_raw, test_raw, rul_raw = load_data()
    logger.info(f"Loaded raw data: Train {train_raw.shape}, Test {test_raw.shape}")
    
    # Process
    logger.info("Processing training data...")
    train_processed = process_dataframe(train_raw, is_test=False)
    
    logger.info("Processing test data...")
    test_processed = process_dataframe(test_raw, is_test=True, rul_df=rul_raw)
    
    # Save
    train_path = PROCESSED_DATA_DIR / "train.csv"
    test_path = PROCESSED_DATA_DIR / "test.csv"
    
    train_processed.to_csv(train_path, index=False)
    test_processed.to_csv(test_path, index=False)
    
    logger.info(f"Saved processed data to {PROCESSED_DATA_DIR}")
    logger.info(f"Train preview:\n{train_processed.head()}")

if __name__ == "__main__":
    main()
