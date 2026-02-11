import pandas as pd
import numpy as np
import xgboost as xgb
import joblib
import json
import logging
from pathlib import Path
import sys
from datetime import datetime
from sklearn.metrics import classification_report, roc_auc_score

# Add project root to path
BASE_DIR = Path(__file__).resolve().parent.parent.parent
sys.path.append(str(BASE_DIR))

from src.config import PROCESSED_DATA_DIR, MODELS_DIR, RANDOM_STATE, TEST_SIZE

# Logging
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)

def train_model():
    logger.info("Loading processed data...")
    train_df = pd.read_csv(PROCESSED_DATA_DIR / "train.csv")
    
    # Feature Selection: Exclude non-features
    # We want to predict 'target' (Failure in 20 cycles)
    # Exclude: unit_id, cycle, RUL, target, setting_1..3 ??
    # Usually settings are used.
    # Exclude: unit_id, cycle, RUL, target.
    # Keep others.
    
    drop_cols = ["unit_id", "cycle", "RUL", "target"]
    features = [c for c in train_df.columns if c not in drop_cols]
    target = "target"
    
    logger.info(f"Features ({len(features)}): {features[:5]}...{features[-5:]}")
    
    # Time-Aware Split (Group Split by unit_id)
    # We want to split by unit_id to avoid leakage.
    # 80% units for train, 20% for val.
    
    unit_ids = train_df["unit_id"].unique()
    np.random.seed(RANDOM_STATE)
    train_units = np.random.choice(unit_ids, size=int((1 - TEST_SIZE) * len(unit_ids)), replace=False)
    val_units = np.setdiff1d(unit_ids, train_units)
    
    logger.info(f"Split: {len(train_units)} Train Units, {len(val_units)} Validation Units")
    
    X_train = train_df[train_df["unit_id"].isin(train_units)][features]
    y_train = train_df[train_df["unit_id"].isin(train_units)][target]
    
    X_val = train_df[train_df["unit_id"].isin(val_units)][features]
    y_val = train_df[train_df["unit_id"].isin(val_units)][target]
    
    # Train XGBoost
    logger.info("Training XGBoost Classifier...")
    # Basic params
    model = xgb.XGBClassifier(
        n_estimators=100,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        use_label_encoder=False,
        eval_metric='logloss'
    )
    
    model.fit(X_train, y_train)
    
    # Validate
    y_pred = model.predict(X_val)
    y_prob = model.predict_proba(X_val)[:, 1]
    
    auc = roc_auc_score(y_val, y_prob)
    logger.info(f"Validation ROC-AUC: {auc:.4f}")
    logger.info("\n" + classification_report(y_val, y_pred))
    
    # Save Model
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    model_path = MODELS_DIR / "xgb_model.joblib"
    joblib.dump(model, model_path)
    logger.info(f"Model saved to {model_path}")
    
    # Save Feature List
    features_path = MODELS_DIR / "features.json"
    with open(features_path, "w") as f:
        json.dump(features, f)
    logger.info(f"Feature list saved to {features_path}")

    # Save Model Metadata
    metadata = {
        "timestamp": datetime.now().isoformat(),
        "algorithm": "XGBoost",
        "params": model.get_params(),
        "metrics": {
            "roc_auc": float(auc)
        },
        "classes": [int(c) for c in model.classes_],
        "feature_count": len(features)
    }
    
    metadata_path = MODELS_DIR / "metadata.json"
    with open(metadata_path, "w") as f:
        json.dump(metadata, f, indent=4)
        
    logger.info(f"Model metadata saved to {metadata_path}")

if __name__ == "__main__":
    train_model()
