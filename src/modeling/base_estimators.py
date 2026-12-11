from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression


def logistic_regression(**params):
    defaults = {
        "max_iter": 1000,
        "random_state": 123,
    }
    defaults.update(params)

    return LogisticRegression(**defaults)


def random_forest(**params):
    defaults = {
        "n_estimators": 200,
        "random_state": 123,
    }
    defaults.update(params)

    return RandomForestClassifier(**defaults)