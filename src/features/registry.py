from src.features.v01 import transform_v01
from src.features.v02 import transform_v02


TRANSFORMATIONS = {
    "v01": transform_v01,
    "v02": transform_v02,
}


FEATURE_REGISTRY = {
    # --- raw ---
    # Identifier
    "id": "identifier",

    # Cardinal
    "duration_in_month": "cardinal",
    "credit_amount": "cardinal",
    "age_in_years": "cardinal",

    # Ordinal
    "installment_rate_in_percentage_of_disposable_income": "ordinal",
    "present_residence_since": "ordinal",
    "number_of_existing_credits_at_this_bank": "ordinal",
    "number_of_people_being_liable_to_provide_maintenance_for": "ordinal",

    # Categorical
    "status_of_existing_checking_account": "categorical",
    "credit_history": "categorical",
    "purpose": "categorical",
    "savings_account_or_bounds": "categorical",
    "present_employment_since": "categorical",
    "personal_status_and_sex": "categorical",
    "other_debtors_or_guarantors": "categorical",
    "property": "categorical",
    "other_installment_plans": "categorical",
    "housing": "categorical",
    "job": "categorical",
    "telephone": "categorical",
    "foreign_worker": "categorical",

    # --- Nuevas (v01) ---
    # Cardinal
    
    # Ordinal
    "duration_in_year": "ordinal",
    "credit_amount_ranked": "ordinal",
    "age_in_years_ranked": "ordinal",
    "credit_history_ranked": "ordinal",
    "purpose_ranked": "ordinal",
    "savings_account_or_bounds_ranked": "ordinal",
    "present_employment_since_ranked": "ordinal",
    "personal_status_and_sex_ranked": "ordinal",
    "other_debtors_or_guarantors_ranked": "ordinal",
    "property_ranked": "ordinal",
    "other_installment_plans_ranked": "ordinal",
    "job_ranked": "ordinal",

    # Binary
    "number_of_existing_credits_at_this_bank_eq1": "binary",
    "housing_is_own": "binary",
    "job_is_management": "binary",
    "telephone_is_yes": "binary",
    "foreign_worker_is_yes": "binary",

    # --- Nuevas (v02) ---
    # Ordinal
    "checking_account_ranked": "ordinal",
    "credit_history_credits_profile_ranked": "ordinal",
    "maintenance_credit_profile_ranked": "ordinal",
    "maintenance_family_profile_ranked": "ordinal",
    "property_credit_profile_ranked": "ordinal",
    "property_ranked_v2": "ordinal",
    "purpose_checking_profile_ranked": "ordinal",
    "purpose_ranked_v2": "ordinal",
    "residence_housing_profile_ranked": "ordinal",

    # Categorical
    "credit_history_credits_profile": "categorical",
    "maintenance_credit_profile": "categorical",
    "maintenance_family_profile": "categorical",
    "property_credit_profile": "categorical",
    "purpose_checking_profile": "categorical",
    "residence_housing_profile": "categorical",
}