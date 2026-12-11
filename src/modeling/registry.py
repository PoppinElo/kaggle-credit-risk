from src.modeling.base_estimators import (
    logistic_regression,
    random_forest,
)

from src.modeling.preprocessors import (
    standard_scaler,
)


BASE_ESTIMATORS = {
    "logistic_regression": logistic_regression,
    "random_forest": random_forest,
}


PREPROCESSORS = {
    "standard_scaler": standard_scaler,
}