
import json
from pathlib import Path

from src.machine_learning.prediction import SessionPredictor


# ==================================================
# 1. CONFIGURATION
# ==================================================

RESULTS_DIR = Path("results")
RESULTS_DIR.mkdir(exist_ok=True)


# ==================================================
# 2. INITIALIZE THE PREDICTOR
# ==================================================

print("\n" + "=" * 60)
print("          MACHINE LEARNING EXECUTION")
print("=" * 60)

predictor = SessionPredictor(
    n_estimators=100,
    max_depth=None,
    random_state=42
)


# ==================================================
# 3. LOAD THE DATASET
# ==================================================

print("\n[1] Loading ML dataset...")

dataset = predictor.load_data()

print("Dataset loaded successfully.")
print(f"Number of observations: {len(dataset)}")
print(f"Number of features: {len(predictor.FEATURES)}")

print("\nTarget distribution:")
print(dataset["not_recommended"].value_counts())


# ==================================================
# 4. EVALUATE THE MODEL
# ==================================================

print("\n[2] Evaluating Random Forest...")

metrics = predictor.evaluate(
    source=dataset,
    test_size=0.2
)

print("\nEvaluation Results:")
print(f"Accuracy  : {metrics['accuracy']:.4f}")
print(f"Precision : {metrics['precision']:.4f}")
print(f"Recall    : {metrics['recall']:.4f}")
print(f"F1-score  : {metrics['f1_score']:.4f}")

print("\nConfusion Matrix:")
print(metrics["confusion_matrix"])

print("\nClassification Report:")
print(metrics["classification_report"])


# ==================================================
# 5. SAVE EVALUATION METRICS
# ==================================================

metrics_path = RESULTS_DIR / "ml_metrics.json"

serializable_metrics = {
    key: value.tolist() if hasattr(value, "tolist") else value
    for key, value in metrics.items()
}

with open(metrics_path, "w", encoding="utf-8") as file:
    json.dump(serializable_metrics, file, indent=4)

print(f"\nMetrics saved to: {metrics_path}")


# ==================================================
# 6. PREDICT ALL AVAILABLE SESSIONS
# ==================================================

print("\n[3] Predicting session recommendations...")

sessions = dataset[predictor.FEATURES].copy()

predictions = predictor.predict_multiple(sessions)

print("\nPrediction Results:")
print(predictions[
    [
        "module",
        "session_type",
        "time_slot",
        "status",
        "not_recommended_probability"
    ]
].to_string(index=False))


# ==================================================
# 7. EXPORT PREDICTIONS
# ==================================================

predictions_path = RESULTS_DIR / "ml_predictions.csv"

predictions.to_csv(predictions_path, index=False)

print(f"\nPredictions saved to: {predictions_path}")


# ==================================================
# 8. FEATURE IMPORTANCE
# ==================================================

print("\n[4] Calculating feature importance...")

importance = predictor.get_feature_importance()

print("\nMost Important Features:")
print(importance.head(15).to_string(index=False))

importance_path = RESULTS_DIR / "ml_feature_importance.csv"

importance.to_csv(importance_path, index=False)

print(f"\nFeature importance saved to: {importance_path}")


# ==================================================
# 9. FINISH
# ==================================================

print("\n" + "=" * 60)
print("       MACHINE LEARNING COMPLETED")
print("=" * 60)
