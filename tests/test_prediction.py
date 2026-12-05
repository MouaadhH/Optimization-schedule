import numpy as np
import pandas as pd
import pytest

from src.machine_learning import SessionPredictor


# --------------------------------------------------
# FIXTURES
# --------------------------------------------------

@pytest.fixture
def sample_data():

    rng = np.random.default_rng(42)

    session_types = ["Cours", "TD", "TP"]

    time_slots = ["Morning", "Afternoon", "Evening"]

    rows = []

    for _ in range(100):

        session_type = rng.choice(session_types)

        time_slot = rng.choice(time_slots)

        attendance = rng.uniform(0.3, 1.0)

        grade = rng.uniform(5, 18)

        # Synthetic labeling rule used only for testing.
        not_recommended = int(
            attendance < 0.55
            and grade < 11
        )

        rows.append({

            "session_type": session_type,

            "time_slot": time_slot,

            "attendance_rate": attendance,

            "average_grade": grade,

            "not_recommended": not_recommended

        })

    return pd.DataFrame(rows)


@pytest.fixture
def predictor():

    return SessionPredictor(
        n_estimators=50,
        random_state=42
    )


@pytest.fixture
def trained_predictor(predictor, sample_data):

    predictor.train(sample_data)

    return predictor


# --------------------------------------------------
# 1. INITIALIZATION TESTS
# --------------------------------------------------

def test_predictor_initialization(predictor):

    assert predictor.is_trained is False

    assert predictor.model is None


def test_invalid_n_estimators():

    with pytest.raises(ValueError):

        SessionPredictor(n_estimators=0)


def test_invalid_max_depth():

    with pytest.raises(ValueError):

        SessionPredictor(max_depth=-1)


# --------------------------------------------------
# 2. DATA VALIDATION TESTS
# --------------------------------------------------

def test_load_dataframe(predictor, sample_data):

    data = predictor.load_data(sample_data)

    assert len(data) == 100

    assert "not_recommended" in data.columns


def test_missing_columns(predictor):

    data = pd.DataFrame({
        "session_type": ["TP"],
        "time_slot": ["Morning"]
    })

    with pytest.raises(ValueError):

        predictor.load_data(data)


def test_empty_dataset(predictor):

    with pytest.raises(ValueError):

        predictor.load_data(pd.DataFrame())


def test_invalid_attendance(predictor, sample_data):

    sample_data.loc[0, "attendance_rate"] = 1.5

    with pytest.raises(ValueError):

        predictor.load_data(sample_data)


def test_invalid_grade(predictor, sample_data):

    sample_data.loc[0, "average_grade"] = 25

    with pytest.raises(ValueError):

        predictor.load_data(sample_data)


def test_invalid_target(predictor, sample_data):

    sample_data.loc[0, "not_recommended"] = 2

    with pytest.raises(ValueError):

        predictor.load_data(sample_data)


# --------------------------------------------------
# 3. TRAINING TESTS
# --------------------------------------------------

def test_model_training(predictor, sample_data):

    predictor.train(sample_data)

    assert predictor.is_trained is True

    assert predictor.model is not None

    assert predictor.feature_importances_ is not None


def test_training_from_csv(tmp_path, predictor, sample_data):

    file_path = tmp_path / "historical_data.csv"

    sample_data.to_csv(file_path, index=False)

    predictor.train(str(file_path))

    assert predictor.is_trained is True


def test_missing_csv_file(predictor):

    with pytest.raises(FileNotFoundError):

        predictor.load_data("missing_dataset.csv")


# --------------------------------------------------
# 4. EVALUATION TESTS
# --------------------------------------------------

def test_model_evaluation(predictor, sample_data):

    metrics = predictor.evaluate(sample_data)

    assert "accuracy" in metrics

    assert "precision" in metrics

    assert "recall" in metrics

    assert "f1_score" in metrics

    assert "confusion_matrix" in metrics

    assert 0 <= metrics["accuracy"] <= 1

    assert predictor.is_trained is True


def test_invalid_test_size(predictor, sample_data):

    with pytest.raises(ValueError):

        predictor.evaluate(
            sample_data,
            test_size=1.5
        )


# --------------------------------------------------
# 5. PREDICTION TESTS
# --------------------------------------------------

def test_predict_one_session(trained_predictor):

    session = {

        "session_type": "TP",

        "time_slot": "Evening",

        "attendance_rate": 0.35,

        "average_grade": 8

    }

    result = trained_predictor.predict(session)

    assert result["prediction"] in [0, 1]

    assert result["status"] in [
        "Recommended",
        "Not Recommended"
    ]

    assert 0 <= result["not_recommended_probability"] <= 1


def test_predict_without_training(predictor):

    session = {

        "session_type": "TP",

        "time_slot": "Evening",

        "attendance_rate": 0.35,

        "average_grade": 8

    }

    with pytest.raises(RuntimeError):

        predictor.predict(session)


def test_predict_missing_feature(trained_predictor):

    session = {

        "session_type": "TP",

        "time_slot": "Evening",

        "attendance_rate": 0.35

    }

    with pytest.raises(ValueError):

        trained_predictor.predict(session)


def test_predict_invalid_attendance(trained_predictor):

    session = {

        "session_type": "TP",

        "time_slot": "Evening",

        "attendance_rate": 1.5,

        "average_grade": 8

    }

    with pytest.raises(ValueError):

        trained_predictor.predict(session)


# --------------------------------------------------
# 6. MULTIPLE PREDICTIONS TESTS
# --------------------------------------------------

def test_predict_multiple(trained_predictor):

    sessions = [

        {

            "session_type": "TP",

            "time_slot": "Evening",

            "attendance_rate": 0.35,

            "average_grade": 8

        },

        {

            "session_type": "Cours",

            "time_slot": "Morning",

            "attendance_rate": 0.95,

            "average_grade": 16

        }

    ]

    predictions = trained_predictor.predict_multiple(sessions)

    assert len(predictions) == 2

    assert "prediction" in predictions.columns

    assert "status" in predictions.columns

    assert "not_recommended_probability" in predictions.columns


def test_predict_multiple_empty(trained_predictor):

    with pytest.raises(ValueError):

        trained_predictor.predict_multiple([])


# --------------------------------------------------
# 7. FEATURE IMPORTANCE TESTS
# --------------------------------------------------

def test_feature_importance(trained_predictor):

    importance = trained_predictor.get_feature_importance()

    assert not importance.empty

    assert "feature" in importance.columns

    assert "importance" in importance.columns

    assert np.isclose(
        importance["importance"].sum(),
        1.0
    )