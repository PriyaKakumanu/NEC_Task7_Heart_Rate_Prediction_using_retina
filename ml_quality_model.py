import os
import pickle
import numpy as np
from sklearn.linear_model import LogisticRegression

MODEL_PATH = os.path.join(os.path.dirname(__file__), "..", "models", "quality_model.pkl")


class MLQualityModel:
    def __init__(self):
        self.model = None
        self._ensure_model()

    def _ensure_model(self):
        if os.path.exists(MODEL_PATH):
            with open(MODEL_PATH, "rb") as f:
                self.model = pickle.load(f)
        else:
            self.model = self._train_model()
            os.makedirs(os.path.dirname(MODEL_PATH), exist_ok=True)
            with open(MODEL_PATH, "wb") as f:
                pickle.dump(self.model, f)

    def _train_model(self):
        rng = np.random.default_rng(42)
        good_samples = np.column_stack(
            (
                rng.normal(20, 7, 500),
                rng.normal(0.7, 0.1, 500),
                rng.normal(8, 3, 500),
            )
        )
        bad_samples = np.column_stack(
            (
                rng.normal(40, 10, 500),
                rng.normal(0.2, 0.1, 500),
                rng.normal(25, 8, 500),
            )
        )
        X = np.vstack((good_samples, bad_samples))
        y = np.hstack((np.ones(len(good_samples)), np.zeros(len(bad_samples))))
        model = LogisticRegression(max_iter=500)
        model.fit(X, y)
        return model

    def predict_quality(self, features):
        if self.model is None:
            return 0.0
        probability = self.model.predict_proba([features])[0, 1]
        return float(probability)
