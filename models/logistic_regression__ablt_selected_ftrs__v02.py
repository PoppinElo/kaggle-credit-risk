from sklearn.pipeline import Pipeline

from src.modeling.base_estimators import logistic_regression
from src.modeling.preprocessors import standard_scaler


# Modelo obtenido mediante scripts/run_ablation_importance.py sobre v02


FEATURES = [
    "credit_history_ranked",
    "number_of_existing_credits_at_this_bank_eq1",
    "checking_account_ranked",
    "savings_account_or_bounds_ranked",
    "duration_in_year",
    "maintenance_family_profile_ranked",
    "present_employment_since_ranked",
    "installment_rate_in_percentage_of_disposable_income",
    "foreign_worker_is_yes",
    "residence_housing_profile_ranked",
    "other_debtors_or_guarantors_ranked",
]

THR = 0.50

MODEL_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": 123,
}


class LogisticRegressionAbltSelectedV02:
    FEATURES = FEATURES
    THR = THR

    @staticmethod
    def build():
        return Pipeline([
            ("preprocessing", standard_scaler()),
            ("model", logistic_regression(**MODEL_PARAMS)),
        ])