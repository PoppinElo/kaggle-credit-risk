import numpy as np
import pandas as pd


def transform_v01(df):
    """Aplica las transformaciones de features para la versión v01."""

    df = df.copy()

    # Variables numéricas derivadas
    df["duration_in_year"] = np.floor(
        df["duration_in_month"] / 12
    )

    df["credit_amount_ranked"] = pd.cut(
        df["credit_amount"],
        bins=[-np.inf, 4000, 11000, np.inf],
        labels=[0, 1, 2],
        right=False,
    ).astype("Int64")

    df["age_in_years_ranked"] = pd.cut(
        df["age_in_years"],
        bins=[18, 26, 35, 49, np.inf],
        labels=[3, 2, 0, 1],
        right=False,
    ).astype("Int64")

    # Historial de créditos
    df["number_of_existing_credits_at_this_bank_eq1"] = (
        df["number_of_existing_credits_at_this_bank"] == 1
    ).astype(int)

    credit_history_map = {
        "no credits taken/ all credits paid back duly": 2,
        "all credits at this bank paid back duly": 2,
        "existing credits paid back duly till now": 1,
        "delay in paying off in the past": 1,
        "critical account/ other credits existing (not at this bank)": 0,
    }

    df["credit_history_ranked"] = df["credit_history"].map(
        credit_history_map
    )

    # Propósito del crédito
    purpose_custom_map = {
        "car (new)": 1,
        "business": 1,
        "education": 2,
        "retraining": 2,
        "furniture/equipment": 1,
        "domestic appliances": 1,
        "others": 1,
        "car (used)": 0,
        "radio/television": 0,
        "repairs": 0,
    }

    df["purpose_ranked"] = df["purpose"].map(purpose_custom_map)

    # Ahorros
    savings_account_or_bounds_custom_map = {
        "unknown/ no savings account": 0,
        "... >= 1000 DM": 0,
        "500 <= ... < 1000 DM": 0,
        "100 <= ... < 500 DM": 1,
        " ... < 100 DM": 2,
    }

    df["savings_account_or_bounds_ranked"] = df[
        "savings_account_or_bounds"
    ].map(savings_account_or_bounds_custom_map)

    # Antigüedad laboral
    present_employment_since_custom_map = {
        "unemployed": 2,
        "... < 1 year": 2,
        "1 <= ... < 4 years": 1,
        "4 <= ... < 7 years": 0,
        ".. >= 7 years": 1,
    }

    df["present_employment_since_ranked"] = df[
        "present_employment_since"
    ].map(present_employment_since_custom_map)

    # Estado civil y sexo
    personal_status_and_sex_custom_map = {
        "male : single": 0,
        "male : married/widowed": 0,
        "male : divorced/separated": 1,
        "female : divorced/separated/married": 1,
    }

    df["personal_status_and_sex_ranked"] = df[
        "personal_status_and_sex"
    ].map(personal_status_and_sex_custom_map)

    # Deudores y garantes
    other_debtors_or_guarantors_custom_map = {
        "co-applicant": 1,
        "guarantor": 0,
        "none": 1,
    }

    df["other_debtors_or_guarantors_ranked"] = df[
        "other_debtors_or_guarantors"
    ].map(other_debtors_or_guarantors_custom_map)

    # Propiedad
    property_custom_map = {
        "real estate": 0,
        "building society savings agreement / life insurance": 1,
        "car or other": 1,
        "unknown / no property": 2,
    }

    df["property_ranked"] = df["property"].map(property_custom_map)

    # Otros planes de cuotas
    other_installment_plans_custom_map = {
        "none": 0,
        "stores": 1,
        "bank": 2,
    }

    df["other_installment_plans_ranked"] = df[
        "other_installment_plans"
    ].map(other_installment_plans_custom_map)

    # Vivienda
    df["housing_is_own"] = (
        df["housing"] == "own"
    ).astype(int)

    # Ocupación
    job_custom_map = {
        "unemployed / unskilled - non-resident": 0,
        "unskilled - resident": 1,
        "skilled employee / official": 2,
        "management / self-employed /highly qualified employee / officer": 3,
    }

    df["job_ranked"] = df["job"].map(job_custom_map)

    df["job_is_management"] = (
        df["job"] == "management / self-employed /highly qualified employee / officer"
    ).astype(int)

    # Variables binarias
    df["telephone_is_yes"] = (
        df["telephone"] == "yes"
    ).astype(int)

    df["foreign_worker_is_yes"] = (
        df["foreign_worker"] == "yes"
    ).astype(int)

    return df