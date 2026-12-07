import numpy as np
import pandas as pd
import os

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

from ..core.data_loader import load_data


class SessionPredictor:
    """
    Predict whether a session is recommended or not.

    Training data:
        Extracted from the optimization instance.xlsx workbook.

    Target:
        not_recommended:
            0 = Recommended
            1 = Not Recommended

    Features:
        module
        category
        session_type
        time_slot
        coefficient
        initial_grade
        session_count
        duration
        grade_gain
        productivity_gain
    """

    CATEGORICAL_FEATURES = [
        "module",
        "category",
        "session_type",
        "time_slot"
    ]

    NUMERICAL_FEATURES = [
        "coefficient",
        "initial_grade",
        "session_count",
        "duration",
        "grade_gain",
        "productivity_gain"
    ]

    FEATURES = CATEGORICAL_FEATURES + NUMERICAL_FEATURES

    TARGET = "not_recommended"

    TIME_SLOTS = [
        "Morning",
        "Midday",
        "Late Afternoon"
    ]

    SESSION_TYPES = [
        "Cours",
        "TD",
        "TP"
    ]

    CATEGORIES = [
        "Fondamental",
        "Méthodologique",
        "Transversal"
    ]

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

        self.dataset = None

    # --------------------------------------------------
    # 2. LOAD AND PREPARE DATA
    # --------------------------------------------------

    def load_data(self, source=None):
        """
        Load the optimization instance and transform it
        into a machine learning dataset.

        Args:
            source: Optional Excel file path.

        Returns:
            DataFrame containing features and target.
        """

        if isinstance(source, pd.DataFrame):
            return self._validate_dataset(source)

        if isinstance(source, dict):
            instance = source
    
        else:
            if source is not None and not isinstance(
                source, (str, os.PathLike)
            ):
                raise TypeError(
                    "Source must be an Excel file path, DataFrame or dictionary."
                )
    
            instance = load_data(source) if source is not None else load_data()

        rows = []

        for m in range(instance["M"]):

            for t in range(3):

                # Skip session types that do not exist.
                if instance["n"][m, t] <= 0:
                    continue

                category_index = int(
                    np.argmax(instance["cat"][m])
                )

                category = self.CATEGORIES[category_index]

                for k in range(3):

                    rows.append({

                        "module": instance["names"][m],

                        "category": category,

                        "session_type": self.SESSION_TYPES[t],

                        "time_slot": self.TIME_SLOTS[k],

                        "coefficient": instance["rho"][m],

                        "initial_grade": instance["G0"][m],

                        "session_count": instance["n"][m, t],

                        "duration": instance["h"][m, t],

                        "grade_gain": instance["beta"][m, t],

                        "productivity_gain": instance["gamma"][m, t],

                        "not_recommended": int(
                            instance["not_rec"][m, t, k]
                        )

                    })

        dataset = pd.DataFrame(rows)

        dataset = self._validate_dataset(dataset)

        self.dataset = dataset

        return dataset

    # --------------------------------------------------
    # 3. VALIDATE DATASET
    # --------------------------------------------------

    def _validate_dataset(self, data):
        """
        Validate the generated machine learning dataset.
        """

        if not isinstance(data, pd.DataFrame):
            raise TypeError(
                "Data must be a pandas DataFrame."
            )

        if data.empty:
            raise ValueError(
                "Dataset cannot be empty."
            )

        required_columns = self.FEATURES + [self.TARGET]

        missing = [
            col for col in required_columns
            if col not in data.columns
        ]

        if missing:
            raise ValueError(
                f"Missing columns: {missing}"
            )

        data = data[required_columns].copy()

        if data.isnull().any().any():
            raise ValueError(
                "Dataset contains missing values."
            )

        for column in self.CATEGORICAL_FEATURES:

            data[column] = data[column].astype(str).str.strip()

            if (data[column] == "").any():
                raise ValueError(
                    f"Invalid categorical values in {column}."
                )

        for column in self.NUMERICAL_FEATURES:

            data[column] = pd.to_numeric(
                data[column],
                errors="coerce"
            )

            if not np.isfinite(data[column]).all():
                raise ValueError(
                    f"Invalid numerical values in {column}."
                )

        if (data[self.NUMERICAL_FEATURES] < 0).any().any():
            raise ValueError(
                "Numerical features cannot be negative."
            )

        if not data[self.TARGET].isin([0, 1]).all():
            raise ValueError(
                "not_recommended must contain only 0 or 1."
            )

        data[self.TARGET] = data[self.TARGET].astype(int)

        if data[self.TARGET].nunique() != 2:
            raise ValueError(
                "Dataset must contain both recommendation classes."
            )

        return data

    # --------------------------------------------------
    # 4. BUILD MODEL
    # --------------------------------------------------

    def _build_model(self):
        """
        Build the preprocessing and Random Forest pipeline.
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

        return Pipeline(

            steps=[

                ("preprocessing", preprocessing),

                ("classifier", classifier)

            ]

        )

    # --------------------------------------------------
    # 5. PREPARE FEATURES
    # --------------------------------------------------

    def _prepare_features(self, data):
        """
        Separate input features from the target.
        """

        return data[self.FEATURES]

    # --------------------------------------------------
    # 6. TRAIN MODEL
    # --------------------------------------------------

    def train(self, source=None):
        """
        Train the Random Forest classifier.

        Args:
            source: Optional Excel path or prepared DataFrame.

        Returns:
            self
        """

        if source is None:
            data = self.load_data()

        elif isinstance(source, pd.DataFrame):
            data = self._validate_dataset(source)

        else:
            data = self.load_data(source)

        X = self._prepare_features(data)

        y = data[self.TARGET]

        self.model = self._build_model()

        self.model.fit(X, y)

        self.is_trained = True

        classifier = self.model.named_steps["classifier"]

        self.feature_importances_ = classifier.feature_importances_

        self.dataset = data

        return self

    # --------------------------------------------------
    # 7. EVALUATE MODEL
    # --------------------------------------------------

    def evaluate(self, source=None, test_size=0.2):
        """
        Evaluate the classifier using a holdout test set.

        After evaluation, train the final model on all
        available examples.

        Returns:
            Dictionary containing evaluation metrics.
        """

        if not isinstance(test_size, (int, float)) or isinstance(test_size, bool):
            raise ValueError(
                "test_size must be a number between 0 and 1."
            )

        if not 0 < test_size < 1:
            raise ValueError(
                "test_size must be between 0 and 1."
            )

        if source is None:
            data = self.load_data()

        elif isinstance(source, pd.DataFrame):
            data = self._validate_dataset(source)

        else:
            data = self.load_data(source)

        X = self._prepare_features(data)

        y = data[self.TARGET]

        if y.value_counts().min() < 2:
            raise ValueError(
                "Each class needs at least two observations."
            )

        X_train, X_test, y_train, y_test = train_test_split(

            X,

            y,

            test_size=test_size,

            random_state=self.random_state,

            stratify=y

        )

        evaluation_model = self._build_model()

        evaluation_model.fit(X_train, y_train)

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

        # Train final model on the complete dataset.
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
    # 9. VALIDATE PREDICTION INPUT
    # --------------------------------------------------

    def _validate_prediction(self, session):
        """
        Validate one prediction example.
        """

        if not isinstance(session, dict):
            raise TypeError(
                "Session must be a dictionary."
            )

        missing = [
            feature for feature in self.FEATURES
            if feature not in session
        ]

        if missing:
            raise ValueError(
                f"Missing prediction features: {missing}"
            )

        features = pd.DataFrame([session])[self.FEATURES].copy()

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

            features[column] = pd.to_numeric(
                features[column],
                errors="coerce"
            )

            if not np.isfinite(features[column]).all():
                raise ValueError(
                    f"Invalid numerical value for {column}."
                )

            if (features[column] < 0).any():
                raise ValueError(
                    f"{column} cannot be negative."
                )

        return features

    # --------------------------------------------------
    # 10. PREDICT ONE SESSION
    # --------------------------------------------------

    def predict(self, session):
        """
        Predict whether a session is recommended.

        Returns:
            Prediction, status and probability.
        """

        self._check_trained()

        features = self._validate_prediction(session)

        prediction = int(
            self.model.predict(features)[0]
        )

        probabilities = self.model.predict_proba(features)[0]

        classes = list(
            self.model.named_steps["classifier"].classes_
        )

        probability = float(
            probabilities[classes.index(1)]
        )

        return {

            "prediction": prediction,

            "status": (
                "Not Recommended"
                if prediction == 1
                else "Recommended"
            ),

            "not_recommended_probability": probability

        }

    # --------------------------------------------------
    # 11. PREDICT MULTIPLE SESSIONS
    # --------------------------------------------------

    def predict_multiple(self, sessions):
        """
        Predict recommendation status for multiple sessions.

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

        results = []

        for _, session in sessions.iterrows():

            result = self.predict(
                session.to_dict()
            )

            results.append(result)

        output = sessions.copy()

        output["prediction"] = [
            result["prediction"]
            for result in results
        ]

        output["status"] = [
            result["status"]
            for result in results
        ]

        output["not_recommended_probability"] = [
            result["not_recommended_probability"]
            for result in results
        ]

        return output

    # --------------------------------------------------
    # 12. FEATURE IMPORTANCE
    # --------------------------------------------------

    def get_feature_importance(self):
        """
        Return feature importance from the trained Random Forest.
        """

        self._check_trained()

        preprocessing = self.model.named_steps["preprocessing"]

        classifier = self.model.named_steps["classifier"]

        feature_names = preprocessing.get_feature_names_out()

        importance_data = pd.DataFrame({

            "feature": feature_names,

            "importance": classifier.feature_importances_

        })

        return importance_data.sort_values(
            by="importance",
            ascending=False
        ).reset_index(drop=True)