from sklearn.pipeline import Pipeline

from src.modeling.base_estimators import logistic_regression
from src.modeling.preprocessors import standard_scaler
from src.features.registry import FEATURE_REGISTRY


FEATURES = [
    feature
    for feature, feature_type in FEATURE_REGISTRY.items()
    if feature_type in {"cardinal", "ordinal", "binary"}
]

THR = 0.5

# Configuración predeterminada de este modelo.
MODEL_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": 123,
}


class LogisticRegressionAllFtrsV02:
    """Regresión logística con StandardScaler y features numéricas de v02."""

    @staticmethod
    def build():
        return Pipeline([
            ("preprocessing", standard_scaler()),
            ("model", logistic_regression(**MODEL_PARAMS)),
        ])