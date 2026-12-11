import numpy as np

from .v01 import transform_v01


def transform_v02(df):
    df = transform_v01(df)

    # Purpose: codificación ordinal
    purpose_custom_map = {
        "car (new)": 1,
        "business": 1,
        "education": 2,
        "retraining": 0,
        "furniture/equipment": 1,
        "domestic appliances": 1,
        "others": 1,
        "car (used)": 0,
        "radio/television": 0,
        "repairs": 1,
    }
    df["purpose_ranked_v2"] = df["purpose"].map(purpose_custom_map)

    # Property: codificación ordinal alternativa
    property_rank_map = {
        "unknown / no property": 0,
        "car or other": 1,
        "building society savings agreement / life insurance": 2,
        "real estate": 3,
    }
    df["property_ranked_v2"] = (
        df["property"]
        .map(property_rank_map)
        .fillna(-1)
    )

    # Checking account: codificación ordinal
    checking_account_rank_map = {
        "no checking account": 0,
        "... >= 200 DM / salary assignments for at least 1 year": 1,
        "0 <= ... < 200 DM": 2,
        "... < 0 DM": 3,
    }
    df["checking_account_ranked"] = (
        df["status_of_existing_checking_account"]
        .map(checking_account_rank_map)
        .fillna(-1)
    )

    # Purpose x checking account
    conditions = [
        (df["purpose_ranked_v2"] == 0)
        & (df["checking_account_ranked"] == 0),

        (df["purpose_ranked_v2"] == 0)
        & df["checking_account_ranked"].between(1, 3),

        (df["purpose_ranked_v2"] == 1)
        & (df["checking_account_ranked"] == 0),

        (df["purpose_ranked_v2"] == 1)
        & df["checking_account_ranked"].between(1, 3),

        (df["purpose_ranked_v2"] == 2)
        & df["checking_account_ranked"].between(0, 1),

        (df["purpose_ranked_v2"] == 2)
        & df["checking_account_ranked"].between(2, 3),
    ]
    df["purpose_checking_profile"] = np.select(
        conditions,
        ["Low", "Medium", "Low", "Higher", "Medium", "High"],
        default="unknown",
    )
    df["purpose_checking_profile_ranked"] = (
        df["purpose_checking_profile"]
        .map({
            "Low": 0,
            "Medium": 1,
            "Higher": 2,
            "High": 3,
        })
        .fillna(-1)
    )

    # Property x credit amount
    conditions = [
        (df["credit_amount_ranked"] == 0)
        & df["property_ranked_v2"].between(0, 2),

        (
            (df["credit_amount_ranked"] == 1)
            & df["property_ranked_v2"].between(0, 2)
        )
        | (
            (df["credit_amount_ranked"] == 0)
            & (df["property_ranked_v2"] == 3)
        ),

        (
            (df["credit_amount_ranked"] == 1)
            & (df["property_ranked_v2"] == 3)
        )
        | (df["credit_amount_ranked"] == 2),
    ]
    df["property_credit_profile"] = np.select(
        conditions,
        ["Medium", "Low", "High"],
        default="unknown",
    )
    df["property_credit_profile_ranked"] = (
        df["property_credit_profile"]
        .map({
            "Low": 0,
            "Medium": 1,
            "High": 2,
        })
        .fillna(-1)
        .astype(int)
    )

    # Credit history x number of existing credits
    conditions = [
        (df["credit_history_ranked"] == 0),

        (df["credit_history_ranked"] == 1)
        & (df["number_of_existing_credits_at_this_bank"] == 1),

        (df["credit_history_ranked"] == 1)
        & (df["number_of_existing_credits_at_this_bank"] >= 2),

        (df["credit_history_ranked"] == 2)
        & (df["number_of_existing_credits_at_this_bank"] == 1),

        (df["credit_history_ranked"] == 2)
        & (df["number_of_existing_credits_at_this_bank"] >= 2),
    ]
    df["credit_history_credits_profile"] = np.select(
        conditions,
        [
            "Historial crítico, independientemente del número",
            "Historial de pagos satisfactorio",
            "Historial satisfactorio con varios créditos",
            "Historial favorable",
            "Historial favorable con varios créditos",
        ],
        default="unknown",
    )
    df["credit_history_credits_profile_ranked"] = (
        df["credit_history_credits_profile"]
        .map({
            "Historial crítico, independientemente del número": 0,
            "Historial de pagos satisfactorio": 1,
            "Historial satisfactorio con varios créditos": 2,
            "Historial favorable": 3,
            "Historial favorable con varios créditos": 4,
        })
        .fillna(-1)
        .astype(int)
    )

    # Residence x housing
    conditions = [
        df["present_residence_since"].between(1, 3)
        & (df["housing"] == "own"),

        (df["present_residence_since"] == 4)
        & (df["housing"] == "own"),

        df["present_residence_since"].between(1, 3)
        & (df["housing"] == "rent"),

        (df["present_residence_since"] == 4)
        & (df["housing"] == "rent"),

        df["present_residence_since"].between(1, 3)
        & (df["housing"] == "for free"),

        (df["present_residence_since"] == 4)
        & (df["housing"] == "for free"),
    ]
    df["residence_housing_profile"] = np.select(
        conditions,
        [
            "Owner, shorter residence",
            "Owner, longer residence",
            "Tenant, shorter residence",
            "Tenant, longer residence",
            "Free accommodation, shorter residence",
            "Free accommodation, longer residence",
        ],
        default="unknown",
    )
    df["residence_housing_profile_ranked"] = (
        df["residence_housing_profile"]
        .map({
            "Owner, shorter residence": 1,
            "Owner, longer residence": 0,
            "Tenant, shorter residence": 3,
            "Tenant, longer residence": 4,
            "Free accommodation, shorter residence": 2,
            "Free accommodation, longer residence": 4,
        })
        .fillna(-1)
        .astype(int)
    )

    # Maintenance x credit amount
    maintenance = df[
        "number_of_people_being_liable_to_provide_maintenance_for"
    ]

    conditions = [
        (maintenance == 1)
        & (df["credit_amount_ranked"] == 0),

        (maintenance == 2)
        & (df["credit_amount_ranked"] == 0),

        (maintenance == 2)
        & (df["credit_amount_ranked"] == 1),

        (maintenance == 1)
        & (df["credit_amount_ranked"] == 1),

        (maintenance == 1)
        & (df["credit_amount_ranked"] == 2),

        (maintenance == 2)
        & (df["credit_amount_ranked"] == 2),
    ]
    df["maintenance_credit_profile"] = np.select(
        conditions,
        ["G1", "G2", "G3", "G4", "G4", "G4"],
        default="unknown",
    )
    df["maintenance_credit_profile_ranked"] = (
        df["maintenance_credit_profile"]
        .map({
            "G1": 0,
            "G2": 1,
            "G3": 2,
            "G4": 3,
        })
        .fillna(-1)
        .astype(int)
    )

    # Maintenance x personal status and sex
    conditions = [
        df["personal_status_and_sex"].isin([
            "male : single",
            "male : married/widowed",
        ])
        & (maintenance == 1),

        (df["personal_status_and_sex"] == "male : single")
        & (maintenance == 2),

        (df["personal_status_and_sex"].isin([
            "female : divorced/separated/married",
            "male : married/widowed",
        ]))
        & maintenance.between(1, 2),

        (df["personal_status_and_sex"] == "male : divorced/separated")
        & maintenance.between(1, 2),
    ]
    df["maintenance_family_profile"] = np.select(
        conditions,
        ["F1", "F2", "F3", "F4"],
        default="unknown",
    )
    df["maintenance_family_profile_ranked"] = (
        df["maintenance_family_profile"]
        .map({
            "F1": 0,
            "F2": 1,
            "F3": 2,
            "F4": 3,
        })
        .fillna(-1)
        .astype(int)
    )

    return df