from sklearn.pipeline import Pipeline

from src.modeling.base_estimators import logistic_regression
from src.modeling.preprocessors import typed_preprocessor


# Modelo obtenido mediante scripts/run_ablation_importance.py sobre v02
# Usando typed_preprocessor


FEATURES = [
    "duration_in_year",
    "credit_amount_ranked",
    "installment_rate_in_percentage_of_disposable_income",
    "checking_account_ranked",
    "savings_account_or_bounds_ranked",
    "personal_status_and_sex_ranked",
    "present_employment_since_ranked",
    "foreign_worker_is_yes",
    "residence_housing_profile_ranked",
    "credit_history_credits_profile_ranked",
    "other_debtors_or_guarantors_ranked",
]

THR = 0.53

MODEL_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": 123,
}


class LogisticRegressionAbltSelectedTypedV02:
    FEATURES = FEATURES
    THR = THR

    @staticmethod
    def build():
        return Pipeline([
            ("preprocessing", typed_preprocessor()),
            ("model", logistic_regression(**MODEL_PARAMS)),
        ])