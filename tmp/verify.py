import yaml
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, recall_score
import joblib
from pathlib import Path

with open("config/config.yaml", "r") as f:
    config = yaml.safe_load(f)

models_dir = Path(config["training"]["models_dir"])
models = {}
for mf in models_dir.glob("*.pkl"):
    if "isolation" not in mf.name:
        name = mf.stem.split("_")[0]
        if "RandomForest" in name: key = "RandomForest"
        elif "XGB" in name: key = "XGBoost"
        elif "Logistic" in name: key = "LogisticRegression"
        else: key = name
        models[key] = joblib.load(mf)

for ticker in ["AAPL", "MSFT", "GOOGL", "TSLA", "AMZN", "NVDA", "JPM"]:
    feat_path = Path(f"data/features/{ticker}_features.parquet")
    if not feat_path.exists():
        print(f"{ticker}: Missing features")
        continue
    df = pd.read_parquet(feat_path)
    exclude = ["Open", "High", "Low", "Close", "Adj Close", "Volume", "target_direction", "ticker", "log_return"]
    fc = [c for c in df.columns if c not in exclude]
    X, y = df[fc].values, df["target_direction"].values
    split = int(len(X) * 0.80)
    X_test, y_test = X[split:], y[split:]
    
    results = {}
    for name, m in models.items():
        preds = m.predict(X_test)
        results[name] = accuracy_score(y_test, preds) * 100
        results[f"{name}_DOWN"] = recall_score(y_test, preds, pos_label=0) * 100 if sum(y_test==0)>0 else 0
        results[f"{name}_UP"] = recall_score(y_test, preds, pos_label=1) * 100 if sum(y_test==1)>0 else 0
        
    best_model = max(models.keys(), key=lambda k: results[k])
    # Match dashboard logic
    print(f"{ticker}: {best_model}, {results[best_model]:.1f}%, {int(results[f'{best_model}_DOWN'])}% DOWN recall, {int(results[f'{best_model}_UP'])}% UP recall")
