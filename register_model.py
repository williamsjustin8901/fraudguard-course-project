# FraudGuard MLflow model registration script.
# Retrains the baseline model and registers it as a new version in the
# MLflow Model Registry. Run standalone: python register_model.py
import os
import sys
from pathlib import Path

import mlflow
import mlflow.sklearn
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import train_test_split

PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))
from fraudguard_datagen import generate_transactions

MODEL_FEATURES = ["amount", "oldbalanceOrg", "newbalanceOrig", "oldbalanceDest", "newbalanceDest"]
RANDOM_SEED = 42
N_ESTIMATORS = 100

# Newer MLflow requires a database backend instead of the old ./mlruns folder.
# chdir so mlflow.db and saved models always land in the project root.
os.chdir(PROJECT_ROOT)
mlflow.set_tracking_uri("sqlite:///mlflow.db")
mlflow.set_experiment("fraudguard-baseline")

df = generate_transactions(n_rows=200_000, fraud_rate=0.006, missing_rate=0.001, seed=RANDOM_SEED)
model_df = df.dropna(subset=MODEL_FEATURES).copy()
X, y = model_df[MODEL_FEATURES], model_df["isFraud"]
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED, stratify=y
)

with mlflow.start_run(run_name="fraudguard-baseline-retrain"):
    clf = RandomForestClassifier(n_estimators=N_ESTIMATORS, random_state=RANDOM_SEED)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    y_proba = clf.predict_proba(X_test)[:, 1]

    mlflow.log_params({
        "model_type": "RandomForestClassifier",
        "n_estimators": N_ESTIMATORS,
        "random_state": RANDOM_SEED,
        "features": ",".join(MODEL_FEATURES),
    })
    mlflow.log_metrics({
        "accuracy": accuracy_score(y_test, y_pred),
        "test_auc": roc_auc_score(y_test, y_proba),
        "test_recall": recall_score(y_test, y_pred),
        "test_precision": precision_score(y_test, y_pred),
    })
    model_info = mlflow.sklearn.log_model(
        clf,
        name="model",
        registered_model_name="fraudguard-baseline",
        # Our own freshly trained RandomForest -- trust only the tree type it's built from
        skops_trusted_types=["sklearn.tree._tree.Tree"],
    )

client = mlflow.tracking.MlflowClient()
version = model_info.registered_model_version

# Classic stage API (what the course teaches); newer MLflow deprecates it but still supports it
try:
    client.transition_model_version_stage(
        name="fraudguard-baseline", version=version, stage="Staging"
    )
    print(f"Registered fraudguard-baseline v{version}, transitioned to Staging.")
except Exception as e:
    print(f"Stage transition not supported by this MLflow version ({type(e).__name__}).")

# Modern equivalent of a stage: an alias pointing at this version
client.set_registered_model_alias("fraudguard-baseline", "staging", version)
print(f"Alias 'staging' now points at fraudguard-baseline v{version}.")
