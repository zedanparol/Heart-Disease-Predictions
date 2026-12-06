"""Logistic regression and random forest models with their evaluation metrics."""

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             precision_recall_curve, precision_score, recall_score, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

LOGISTIC = "Logistic Regression"
FOREST = "Random Forest"
NOT_FEATURES = ["Heart Disease", "Heart_Disease_Binary", "Risk_Category"]


class HeartDiseaseModel:
    def __init__(self, df, random_state=42):
        self.features = [c for c in df.columns if c not in NOT_FEATURES]
        self.X = df[self.features]
        self.y = df["Heart_Disease_Binary"]
        self.random_state = random_state
        self.scaler = StandardScaler()
        self.models = {}
        self.metrics = {}

    def split_data(self, test_size=0.2):
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=self.random_state, stratify=self.y)
        self.scaler.fit(self.X_train)

    def _inputs(self, name, X):
        X = X[self.features]
        return self.scaler.transform(X) if name == LOGISTIC else X

    def _fit(self, name, model):
        model.fit(self._inputs(name, self.X_train), self.y_train)
        self.models[name] = model
        inputs = self._inputs(name, self.X_test)
        probability = model.predict_proba(inputs)[:, 1]
        predicted = model.predict(inputs)
        matrix = confusion_matrix(self.y_test, predicted, labels=[0, 1])
        true_negative, false_positive = matrix[0]
        self.metrics[name] = {
            "accuracy": accuracy_score(self.y_test, predicted),
            "precision": precision_score(self.y_test, predicted, zero_division=0),
            "recall": recall_score(self.y_test, predicted, zero_division=0),
            "specificity": true_negative / max(true_negative + false_positive, 1),
            "f1": f1_score(self.y_test, predicted, zero_division=0),
            "auc": roc_auc_score(self.y_test, probability),
            "confusion_matrix": matrix,
            "classification_report": classification_report(
                self.y_test, predicted, output_dict=True, zero_division=0),
            "roc_curve": roc_curve(self.y_test, probability),
            "precision_recall_curve": precision_recall_curve(self.y_test, probability),
        }

    def train_logistic_regression(self):
        self._fit(LOGISTIC, LogisticRegression(max_iter=1000, random_state=self.random_state))

    def train_random_forest(self):
        self._fit(FOREST, RandomForestClassifier(
            n_estimators=200, max_depth=6, min_samples_leaf=3, random_state=self.random_state))

    def predict(self, name, input_data):
        probability = float(self.models[name].predict_proba(self._inputs(name, input_data))[0, 1])
        return int(probability >= 0.5), probability

    def get_feature_importance(self, name):
        model = self.models[name]
        values = abs(model.coef_[0]) if name == LOGISTIC else model.feature_importances_
        table = pd.DataFrame({"Feature": self.features, "Importance": values})
        return table.sort_values("Importance", ascending=False).reset_index(drop=True)

    def get_coefficients(self, name=LOGISTIC):
        table = pd.DataFrame({"Feature": self.features, "Coefficient": self.models[LOGISTIC].coef_[0]})
        return table.sort_values("Coefficient", key=abs, ascending=False).reset_index(drop=True)
