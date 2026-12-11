from sklearn.pipeline import Pipeline

from src.modeling.base_estimators import logistic_regression
from src.modeling.preprocessors import typed_preprocessor


# Modelo obtenido mediante scripts/run_ablation_importance.py sobre v02
# Usando typed_preprocessor
# Se retira 'credit_amount' y 'checking_account_ranked'
# Se agregan features con potencial manteniendo VIF bajo


FEATURES = [
    "credit_amount_ranked",
    "duration_in_year",
    "property_ranked",
    "purpose_checking_profile_ranked",
    "job_is_management",
    "purpose_ranked",
    "telephone_is_yes",
    "residence_housing_profile_ranked",
    "property_credit_profile_ranked",
    "installment_rate_in_percentage_of_disposable_income",
    "personal_status_and_sex_ranked",
    "credit_history_credits_profile_ranked",
    "age_in_years_ranked",
    "present_employment_since_ranked",
    "other_installment_plans_ranked",
    "other_debtors_or_guarantors_ranked",
    "savings_account_or_bounds_ranked",
    "foreign_worker_is_yes",
    "number_of_existing_credits_at_this_bank_eq1",
]

THR = 0.5

MODEL_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": 123,
}


class LogisticRegressionAbltRescuedTypedV02:
    FEATURES = FEATURES
    THR = THR

    @staticmethod
    def build():
        return Pipeline([
            ("preprocessing", typed_preprocessor()),
            ("model", logistic_regression(**MODEL_PARAMS)),
        ])