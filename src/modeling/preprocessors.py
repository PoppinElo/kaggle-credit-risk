from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import (
    MinMaxScaler,
    OneHotEncoder,
    StandardScaler,
)

from src.features.registry import FEATURE_REGISTRY


def standard_scaler(strategy="median"):
    return Pipeline([
        ("imputer", SimpleImputer(strategy=strategy)),
        ("scaler", StandardScaler()),
    ])


def min_max_scaler(strategy="median"):
    """Imputa valores faltantes y escala variables numéricas a [0, 1]."""

    return Pipeline([
        ("imputer", SimpleImputer(strategy=strategy)),
        ("scaler", MinMaxScaler()),
    ])


def select_cardinal(X):
    return [
        feature for feature in X.columns
        if FEATURE_REGISTRY.get(feature) == "cardinal"
    ]


def select_ordinal(X):
    return [
        feature for feature in X.columns
        if FEATURE_REGISTRY.get(feature) == "ordinal"
    ]


def select_binary(X):
    return [
        feature for feature in X.columns
        if FEATURE_REGISTRY.get(feature) == "binary"
    ]


def select_categorical(X):
    return [
        feature for feature in X.columns
        if FEATURE_REGISTRY.get(feature) == "categorical"
    ]


def typed_preprocessor(strategy="median"):
    """Aplica un preprocesamiento según el tipo de feature."""

    return ColumnTransformer(
        transformers=[
            ("cardinal", standard_scaler(strategy), select_cardinal),
            ("ordinal", min_max_scaler(strategy), select_ordinal),
            ("binary", "passthrough", select_binary),
            ("categorical", Pipeline([
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", OneHotEncoder(handle_unknown="ignore")),
            ]), select_categorical),
        ],
        remainder="drop",
    )