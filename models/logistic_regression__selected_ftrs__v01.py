from sklearn.pipeline import Pipeline

from src.modeling.base_estimators import logistic_regression
from src.modeling.preprocessors import standard_scaler


LOGISTIC_REGRESSION_SELECTED_V01_FEATURES = [
    'installment_rate_in_percentage_of_disposable_income',
    'number_of_people_being_liable_to_provide_maintenance_for',
    'duration_in_year',
    'credit_amount_ranked',
    'credit_history_ranked',
    'savings_account_or_bounds_ranked',
    'present_employment_since_ranked',
    'personal_status_and_sex_ranked',
    'other_debtors_or_guarantors_ranked',
    'other_installment_plans_ranked',
    'number_of_existing_credits_at_this_bank_eq1',
    'housing_is_own',
    'job_is_management',
    'telephone_is_yes',
    'foreign_worker_is_yes',
]

THR = 0.44

# Configuración predeterminada de este modelo.
MODEL_PARAMS = {
    "C": 1.0,
    "max_iter": 1000,
    "random_state": 123,
}


class LogisticRegressionSelectedFtrsV01:
    """Regresión logística con las features seleccionadas de v01."""

    @staticmethod
    def build():
        return Pipeline([
            ("preprocessing", standard_scaler()),
            ("model", logistic_regression(**MODEL_PARAMS)),
        ])