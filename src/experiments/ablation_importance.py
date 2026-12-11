import ds_lib_v2 as ds


def run_ablation_importance(
    df,
    model,
    model_features,
    target,
    id_col,
    cv,
    *,
    metric="pr_auc",
    baseline_metrics=None,
    seed=123,
):
    """Calcula importancia drop-column y metricas del modelo base."""

    return ds.run_feature_importance(
        df=df,
        model=model,
        model_features=model_features,
        target=target,
        id_col=id_col,
        method="drop",
        metric=metric,
        task_type="binary",
        cv=cv,
        baseline_metrics=baseline_metrics,
        seed=seed,
    )