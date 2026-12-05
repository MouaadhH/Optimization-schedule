import os

import numpy as np
import pandas as pd

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    precision_score,
    recall_score,
    f1_score
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder


class SessionPredictor:
    """
    Predict whether a session type and time slot are recommended
    using historical attendance and academic performance data.

    Target:
        not_recommended:
            0 = Recommended
            1 = Not recommended

    Features:
        session_type
        time_slot
        attendance_rate
        average_grade
    """

    CATEGORICAL_FEATURES = [
        "session_type",
        "time_slot"
    ]

    NUMERICAL_FEATURES = [
        "attendance_rate",
        "average_grade"
    ]

    TARGET = "not_recommended"

    REQUIRED_COLUMNS = (
        CATEGORICAL_FEATURES
        + NUMERICAL_FEATURES
        + [TARGET]
    )

    # --------------------------------------------------
    # 1. INITIALIZATION
    # --------------------------------------------------

    def __init__(
        self,
        n_estimators=100,
        max_depth=None,
        random_state=42
    ):

        if (
            not isinstance(n_estimators, int)
            or isinstance(n_estimators, bool)
            or n_estimators <= 0
        ):
            raise ValueError(
                "n_estimators must be a positive integer."
            )

        if (
            max_depth is not None
            and (
                not isinstance(max_depth, int)
                or isinstance(max_depth, bool)
                or max_depth <= 0
            )
        ):
            raise ValueError(
                "max_depth must be a positive integer or None."
            )

        if (
            not isinstance(random_state, int)
            or isinstance(random_state, bool)
            or random_state < 0
        ):
            raise ValueError(
                "random_state must be a non-negative integer."
            )

        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state

        self.model = None
        self.is_trained = False

        self.feature_importances_ = None

    # --------------------------------------------------
    # 2. LOAD DATA
    # --------------------------------------------------

    def load_data(self, source):
        """
        Load historical data from a CSV file or DataFrame.

        Args:
            source: CSV file path or pandas DataFrame.

        Returns:
            Validated DataFrame.
        """

        if isinstance(source, pd.DataFrame):

            data = source.copy()

        elif isinstance(source, (str, os.PathLike)):

            if not os.path.isfile(source):
                raise FileNotFoundError(
                    f"Dataset not found: {source}"
                )

            data = pd.read_csv(source)

        else:

            raise TypeError(
                "Source must be a CSV path or pandas DataFrame."
            )

        return self._validate_data(data)

    # --------------------------------------------------
    # 3. VALIDATE DATA
    # --------------------------------------------------

    def _validate_data(self, data):
        """
        Validate the structure and values of the dataset.
        """

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Data must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError(
                "Dataset cannot be empty."
            )

        missing_columns = [
            column
            for column in self.REQUIRED_COLUMNS
            if column not in data.columns
        ]

        if missing_columns:
            raise ValueError(
                f"Missing columns: {missing_columns}"
            )

        data = data[self.REQUIRED_COLUMNS].copy()

        if data.isnull().any().any():
            raise ValueError(
                "Dataset contains missing values."
            )

        # Validate categorical features.
        for column in self.CATEGORICAL_FEATURES:

            if not data[column].map(
                lambda value: isinstance(value, str)
                and bool(value.strip())
            ).all():

                raise ValueError(
                    f"Invalid categorical values in {column}."
                )

            data[column] = data[column].str.strip()

        # Validate numerical features.
        for column in self.NUMERICAL_FEATURES:

            try:

                data[column] = pd.to_numeric(
                    data[column],
                    errors="raise"
                )

            except (ValueError, TypeError):

                raise ValueError(
                    f"Column {column} must contain numeric values."
                )

            if not np.isfinite(data[column]).all():
                raise ValueError(
                    f"Column {column} contains invalid numerical values."
                )

        # Attendance must be between 0 and 1.
        if not data["attendance_rate"].between(0, 1).all():

            raise ValueError(
                "Attendance rate must be between 0 and 1."
            )

        # Grades must be between 0 and 20.
        if not data["average_grade"].between(0, 20).all():

            raise ValueError(
                "Average grade must be between 0 and 20."
            )

        # Target must contain only 0 or 1.
        if not data[self.TARGET].isin([0, 1]).all():

            raise ValueError(
                "not_recommended must contain only 0 or 1."
            )

        data[self.TARGET] = data[self.TARGET].astype(int)

        # Both classes must exist for classification.
        if data[self.TARGET].nunique() != 2:

            raise ValueError(
                "Dataset must contain both classes: 0 and 1."
            )

        return data

    # --------------------------------------------------
    # 4. BUILD MODEL
    # --------------------------------------------------

    def _build_model(self):
        """
        Construct the preprocessing and classification pipeline.
        """

        preprocessing = ColumnTransformer(

            transformers=[

                (
                    "categorical",
                    OneHotEncoder(handle_unknown="ignore"),
                    self.CATEGORICAL_FEATURES
                ),

                (
                    "numerical",
                    "passthrough",
                    self.NUMERICAL_FEATURES
                )

            ]
        )

        classifier = RandomForestClassifier(

            n_estimators=self.n_estimators,

            max_depth=self.max_depth,

            random_state=self.random_state,

            class_weight="balanced"

        )

        pipeline = Pipeline(

            steps=[

                ("preprocessing", preprocessing),

                ("classifier", classifier)

            ]
        )

        return pipeline

    # --------------------------------------------------
    # 5. PREPARE FEATURES
    # --------------------------------------------------

    def _prepare_features(self, data):
        """
        Separate input features from the target.
        """

        X = data[
            self.CATEGORICAL_FEATURES
            + self.NUMERICAL_FEATURES
        ]

        return X

    # --------------------------------------------------
    # 6. TRAIN MODEL
    # --------------------------------------------------

    def train(self, data):
        """
        Train the Random Forest classifier.

        Args:
            data: Historical DataFrame or CSV file path.

        Returns:
            self
        """

        if not isinstance(data, pd.DataFrame):

            data = self.load_data(data)

        else:

            data = self._validate_data(data)

        X = self._prepare_features(data)

        y = data[self.TARGET]

        self.model = self._build_model()

        self.model.fit(X, y)

        self.is_trained = True

        # Extract feature importance.
        classifier = self.model.named_steps["classifier"]

        self.feature_importances_ = (
            classifier.feature_importances_
        )

        return self

    # --------------------------------------------------
    # 7. EVALUATE MODEL
    # --------------------------------------------------

    def evaluate(self, data, test_size=0.2):
        """
        Evaluate the model using a holdout test set.

        The model is trained on the training subset,
        evaluated on unseen data, then retrained on
        the complete dataset for future predictions.

        Returns:
            Dictionary containing classification metrics.
        """

        data = (
            self.load_data(data)
            if not isinstance(data, pd.DataFrame)
            else self._validate_data(data)
        )

        if (
            not isinstance(test_size, (int, float))
            or isinstance(test_size, bool)
            or not 0 < test_size < 1
        ):
            raise ValueError(
                "test_size must be between 0 and 1."
            )

        X = self._prepare_features(data)

        y = data[self.TARGET]

        # Ensure enough examples for a stratified split.
        if y.value_counts().min() < 2:

            raise ValueError(
                "Each target class needs at least two observations."
            )

        X_train, X_test, y_train, y_test = train_test_split(

            X,
            y,

            test_size=test_size,

            random_state=self.random_state,

            stratify=y

        )

        evaluation_model = self._build_model()

        evaluation_model.fit(
            X_train,
            y_train
        )

        predictions = evaluation_model.predict(X_test)

        metrics = {

            "accuracy": float(
                accuracy_score(y_test, predictions)
            ),

            "precision": float(
                precision_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "recall": float(
                recall_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "f1_score": float(
                f1_score(
                    y_test,
                    predictions,
                    zero_division=0
                )
            ),

            "confusion_matrix": confusion_matrix(
                y_test,
                predictions
            ),

            "classification_report": classification_report(
                y_test,
                predictions,
                zero_division=0
            )

        }

        # Train the final model on all available observations.
        self.train(data)

        return metrics

    # --------------------------------------------------
    # 8. CHECK TRAINING STATUS
    # --------------------------------------------------

    def _check_trained(self):

        if not self.is_trained or self.model is None:

            raise RuntimeError(
                "The model has not been trained. Call train() first."
            )

    # --------------------------------------------------
    # 9. PREDICT ONE SESSION
    # --------------------------------------------------

    def predict(self, session):
        """
        Predict whether one session is recommended.

        Example:
            {
                "session_type": "TP",
                "time_slot": "Evening",
                "attendance_rate": 0.35,
                "average_grade": 8
            }

        Returns:
            Dictionary with prediction and probability.
        """

        self._check_trained()

        if not isinstance(session, dict):

            raise TypeError(
                "Session must be a dictionary."
            )

        missing_features = [
            feature
            for feature in (
                self.CATEGORICAL_FEATURES
                + self.NUMERICAL_FEATURES
            )
            if feature not in session
        ]

        if missing_features:

            raise ValueError(
                f"Missing prediction features: {missing_features}"
            )

        features = pd.DataFrame(
            [session]
        )

        # Validate prediction features without requiring target.
        for column in self.CATEGORICAL_FEATURES:

            if (
                not isinstance(features.loc[0, column], str)
                or not features.loc[0, column].strip()
            ):
                raise ValueError(
                    f"Invalid value for {column}."
                )

            features[column] = features[column].str.strip()

        for column in self.NUMERICAL_FEATURES:

            try:

                features[column] = pd.to_numeric(
                    features[column],
                    errors="raise"
                )

            except (ValueError, TypeError):

                raise ValueError(
                    f"{column} must be numeric."
                )

            if not np.isfinite(features[column]).all():

                raise ValueError(
                    f"{column} must contain finite values."
                )

        if not features["attendance_rate"].between(0, 1).all():

            raise ValueError(
                "Attendance rate must be between 0 and 1."
            )

        if not features["average_grade"].between(0, 20).all():

            raise ValueError(
                "Average grade must be between 0 and 20."
            )

        X = features[
            self.CATEGORICAL_FEATURES
            + self.NUMERICAL_FEATURES
        ]

        prediction = int(
            self.model.predict(X)[0]
        )

        probabilities = self.model.predict_proba(X)[0]

        classes = list(
            self.model.named_steps["classifier"].classes_
        )

        not_recommended_probability = float(
            probabilities[classes.index(1)]
        )

        return {

            "prediction": prediction,

            "status": (
                "Not Recommended"
                if prediction == 1
                else "Recommended"
            ),

            "not_recommended_probability":
                not_recommended_probability

        }

    # --------------------------------------------------
    # 10. PREDICT MULTIPLE SESSIONS
    # --------------------------------------------------

    def predict_multiple(self, sessions):
        """
        Predict recommendations for multiple sessions.

        Args:
            sessions: DataFrame or list of dictionaries.

        Returns:
            DataFrame containing predictions.
        """

        self._check_trained()

        if isinstance(sessions, list):

            sessions = pd.DataFrame(sessions)

        if not isinstance(sessions, pd.DataFrame):

            raise TypeError(
                "Sessions must be a DataFrame or list of dictionaries."
            )

        if sessions.empty:

            raise ValueError(
                "Sessions cannot be empty."
            )

        predictions = []

        for _, session in sessions.iterrows():

            result = self.predict(
                session.to_dict()
            )

            predictions.append(result)

        output = sessions.copy()

        output["prediction"] = [
            result["prediction"]
            for result in predictions
        ]

        output["status"] = [
            result["status"]
            for result in predictions
        ]

        output["not_recommended_probability"] = [
            result["not_recommended_probability"]
            for result in predictions
        ]

        return output

    # --------------------------------------------------
    # 11. GET FEATURE IMPORTANCE
    # --------------------------------------------------

    def get_feature_importance(self):
        """
        Return the importance of each encoded feature.

        Categorical features are expanded by OneHotEncoder,
        so each category gets its own importance value.
        """

        self._check_trained()

        preprocessing = self.model.named_steps["preprocessing"]

        classifier = self.model.named_steps["classifier"]

        feature_names = preprocessing.get_feature_names_out()

        importances = classifier.feature_importances_

        importance_data = pd.DataFrame({

            "feature": feature_names,

            "importance": importances

        })

        return importance_data.sort_values(
            by="importance",
            ascending=False
        ).reset_index(drop=True)