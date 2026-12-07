import numpy as np
import pandas as pd
import pytest

from src.machine_learning import SessionPredictor


# ==================================================
# FIXTURES
# ==================================================

@pytest.fixture
def predictor():
    return SessionPredictor(
        n_estimators=50,
        random_state=42
    )


@pytest.fixture
def dataset(predictor):
    return predictor.load_data()


@pytest.fixture
def trained_predictor(predictor):
    predictor.train()
    return predictor


@pytest.fixture
def sample_session(dataset):
    return dataset.iloc[0][predictor_features()].to_dict()


def predictor_features():
    return SessionPredictor.FEATURES


# ==================================================
# 1. INITIALIZATION TESTS
# ==================================================

def test_predictor_initialization(predictor):
    assert predictor.is_trained is False
    assert predictor.model is None
    assert predictor.feature_importances_ is None


def test_invalid_n_estimators():
    with pytest.raises(ValueError):
        SessionPredictor(n_estimators=0)


def test_invalid_max_depth():
    with pytest.raises(ValueError):
        SessionPredictor(max_depth=-1)


def test_invalid_random_state():
    with pytest.raises(ValueError):
        SessionPredictor(random_state=-1)


# ==================================================
# 2. DATA LOADING TESTS
# ==================================================

def test_load_workbook_data(dataset):
    assert isinstance(dataset, pd.DataFrame)
    assert not dataset.empty


def test_dataset_columns(dataset):
    expected_columns = (
        SessionPredictor.FEATURES
        + [SessionPredictor.TARGET]
    )

    assert list(dataset.columns) == expected_columns


def test_dataset_contains_both_classes(dataset):
    assert set(dataset["not_recommended"].unique()) == {0, 1}


def test_dataset_labels_are_binary(dataset):
    assert dataset["not_recommended"].isin([0, 1]).all()


def test_dataset_contains_valid_session_types(dataset):
    assert set(dataset["session_type"].unique()).issubset(
        {"Cours", "TD", "TP"}
    )


def test_dataset_contains_valid_time_slots(dataset):
    assert set(dataset["time_slot"].unique()).issubset(
        {"Morning", "Midday", "Late Afternoon"}
    )


def test_dataset_has_expected_number_of_rows(dataset):
    assert len(dataset) > 0

    # Every existing module/session type generates three time slots.
    assert len(dataset) % 3 == 0


# ==================================================
# 3. DATA VALIDATION TESTS
# ==================================================

def test_missing_columns(predictor):
    data = pd.DataFrame({
        "module": ["Test"],
        "session_type": ["Cours"]
    })

    with pytest.raises(ValueError):
        predictor._validate_dataset(data)


def test_empty_dataset(predictor):
    with pytest.raises(ValueError):
        predictor._validate_dataset(pd.DataFrame())


def test_missing_values(predictor, dataset):
    data = dataset.copy()

    data.loc[0, "module"] = None

    with pytest.raises(ValueError):
        predictor._validate_dataset(data)


def test_invalid_target(predictor, dataset):
    data = dataset.copy()

    data.loc[0, "not_recommended"] = 2

    with pytest.raises(ValueError):
        predictor._validate_dataset(data)


def test_invalid_numerical_value(predictor, dataset):
    data = dataset.copy()

    data["session_count"] = data["session_count"].astype(object)
    data.loc[0, "session_count"] = "invalid"

    with pytest.raises(ValueError):
        predictor._validate_dataset(data)


def test_negative_numerical_value(predictor, dataset):
    data = dataset.copy()

    data.loc[0, "duration"] = -1

    with pytest.raises(ValueError):
        predictor._validate_dataset(data)


def test_invalid_source(predictor):
    with pytest.raises(TypeError):
        predictor.load_data(12345)


# ==================================================
# 4. MODEL TRAINING TESTS
# ==================================================

def test_model_training(predictor):
    predictor.train()

    assert predictor.is_trained is True
    assert predictor.model is not None
    assert predictor.feature_importances_ is not None


def test_training_with_dataframe(predictor, dataset):
    predictor.train(dataset)

    assert predictor.is_trained is True


def test_training_returns_predictor(predictor):
    result = predictor.train()

    assert result is predictor


def test_training_feature_importance_size(predictor):
    predictor.train()

    assert len(predictor.feature_importances_) > 0


# ==================================================
# 5. MODEL EVALUATION TESTS
# ==================================================

def test_model_evaluation(predictor):
    metrics = predictor.evaluate()

    expected_metrics = [
        "accuracy",
        "precision",
        "recall",
        "f1_score",
        "confusion_matrix",
        "classification_report"
    ]

    for metric in expected_metrics:
        assert metric in metrics


def test_evaluation_metrics_range(predictor):
    metrics = predictor.evaluate()

    for metric in [
        "accuracy",
        "precision",
        "recall",
        "f1_score"
    ]:
        assert 0 <= metrics[metric] <= 1


def test_confusion_matrix_shape(predictor):
    metrics = predictor.evaluate()

    assert metrics["confusion_matrix"].shape == (2, 2)


def test_evaluation_trains_final_model(predictor):
    predictor.evaluate()

    assert predictor.is_trained is True
    assert predictor.model is not None


def test_invalid_test_size(predictor):
    with pytest.raises(ValueError):
        predictor.evaluate(test_size=1.5)


def test_zero_test_size(predictor):
    with pytest.raises(ValueError):
        predictor.evaluate(test_size=0)


# ==================================================
# 6. SINGLE PREDICTION TESTS
# ==================================================

def test_predict_one_session(trained_predictor, sample_session):
    result = trained_predictor.predict(sample_session)

    assert result["prediction"] in [0, 1]

    assert result["status"] in [
        "Recommended",
        "Not Recommended"
    ]

    assert 0 <= result["not_recommended_probability"] <= 1


def test_prediction_status_consistency(
    trained_predictor,
    sample_session
):
    result = trained_predictor.predict(sample_session)

    expected_status = (
        "Not Recommended"
        if result["prediction"] == 1
        else "Recommended"
    )

    assert result["status"] == expected_status


def test_predict_without_training(predictor, sample_session):
    with pytest.raises(RuntimeError):
        predictor.predict(sample_session)


def test_predict_missing_feature(trained_predictor):
    session = {
        "module": "Test",
        "session_type": "Cours"
    }

    with pytest.raises(ValueError):
        trained_predictor.predict(session)


def test_predict_invalid_numerical_feature(
    trained_predictor,
    sample_session
):
    session = sample_session.copy()

    session["duration"] = "invalid"

    with pytest.raises(ValueError):
        trained_predictor.predict(session)


def test_predict_negative_feature(
    trained_predictor,
    sample_session
):
    session = sample_session.copy()

    session["duration"] = -5

    with pytest.raises(ValueError):
        trained_predictor.predict(session)


# ==================================================
# 7. MULTIPLE PREDICTION TESTS
# ==================================================

def test_predict_multiple(trained_predictor, dataset):
    sessions = dataset[
        SessionPredictor.FEATURES
    ].head(5)

    predictions = trained_predictor.predict_multiple(sessions)

    assert len(predictions) == 5

    assert "prediction" in predictions.columns
    assert "status" in predictions.columns

    assert "not_recommended_probability" in predictions.columns


def test_predict_multiple_list(trained_predictor, dataset):
    sessions = dataset[
        SessionPredictor.FEATURES
    ].head(3).to_dict("records")

    predictions = trained_predictor.predict_multiple(sessions)

    assert len(predictions) == 3


def test_predict_multiple_empty(trained_predictor):
    with pytest.raises(ValueError):
        trained_predictor.predict_multiple([])


def test_predict_multiple_invalid_type(trained_predictor):
    with pytest.raises(TypeError):
        trained_predictor.predict_multiple("invalid")


# ==================================================
# 8. FEATURE IMPORTANCE TESTS
# ==================================================

def test_feature_importance(trained_predictor):
    importance = trained_predictor.get_feature_importance()

    assert isinstance(importance, pd.DataFrame)

    assert not importance.empty

    assert "feature" in importance.columns
    assert "importance" in importance.columns


def test_feature_importance_values(trained_predictor):
    importance = trained_predictor.get_feature_importance()

    assert np.isclose(
        importance["importance"].sum(),
        1.0
    )


def test_feature_importance_sorted(trained_predictor):
    importance = trained_predictor.get_feature_importance()

    values = importance["importance"].to_numpy()

    assert np.all(values[:-1] >= values[1:])


def test_feature_importance_without_training(predictor):
    with pytest.raises(RuntimeError):
        predictor.get_feature_importance()