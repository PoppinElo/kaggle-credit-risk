from pathlib import Path

import matplotlib.pyplot as plt
import altair as alt

import ds_lib_v2 as ds

from models.registry import MODELS


def _save_cv_plots(
    cv_result,
    target,
    *,
    venn_pairs=None,
    venn_feature=None,
):
    """Genera y guarda gráficos de validación para cada modelo."""

    if cv_result.experiment_dir is None:
        return

    predictions = cv_result.predictions
    oof = predictions[predictions["set_type"] == "test"].copy()

    plots_dir = Path(cv_result.experiment_dir) / "plots"

    for model_name in cv_result.model_names:
        pred_col = f"{model_name}_pred"
        threshold = MODELS[model_name]["threshold"]

        model_dir = plots_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)

        # 1. Métricas vs. threshold.
        threshold_chart = ds.plot_metrics_vs_threshold(
            df=oof,
            pred_col=pred_col,
            target=target,
            metrics=["precision", "recall", "f0.5"],
            step=0.01,
            group_col="fold",
        )

        ds.save_altair_chart(
            threshold_chart,
            model_dir / "metrics_vs_threshold",
        )

        # 2. Distribuciones marginales: bins vs. quantiles.
        bins_chart, _ = ds.bar_threshold_marginals(
            df=oof,
            score_col=pred_col,
            target_col=target,
            bins=[0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0],
            use_quantiles=False,
        )

        quantiles_chart, _ = ds.bar_threshold_marginals(
            df=oof,
            score_col=pred_col,
            target_col=target,
            bins=10,
            use_quantiles=True,
        )

        marginals_chart = alt.hconcat(
            bins_chart.properties(title="Bins"),
            quantiles_chart.properties(title="Quantiles"),
        ).resolve_scale(
            y="independent",
            color="independent",
        )

        ds.save_altair_chart(
            marginals_chart,
            model_dir / "threshold_marginals",
        )

        # 3. Matriz de confusión.
        if threshold is None:
            print(
                f"{model_name}: se omite la matriz de confusión "
                "porque no tiene threshold configurado."
            )
            continue

        confusion_df = oof[[target, pred_col]].copy()
        confusion_df["predicted_label"] = (
            confusion_df[pred_col] >= threshold
        ).astype(int)

        confusion_chart = ds.plot_confusion_matrix(
            df=confusion_df,
            true_col=target,
            pred_col="predicted_label",
            labels={
                0: "Mal riesgo",
                1: "Buen riesgo",
            },
        )

        ds.save_altair_chart(
            confusion_chart,
            model_dir / "confusion_matrix",
        )

        print(
            f"{model_name}: gráficos guardados "
            f"(threshold = {threshold:.2f})"
        )

    # 4. Diagramas de Venn.
    if not venn_pairs:
        return

    if venn_feature is None:
        raise ValueError(
            "Debes indicar venn_feature cuando especificas venn_pairs."
        )

    available_models = set(cv_result.model_names)

    for model_a, model_b in venn_pairs:
        for name in (model_a, model_b):
            if name not in available_models:
                raise ValueError(
                    f"El modelo {name!r} no está incluido en esta CV."
                )

        threshold_a = MODELS[model_a]["threshold"]
        threshold_b = MODELS[model_b]["threshold"]

        if threshold_a is None or threshold_b is None:
            raise ValueError(
                f"Venn {model_a} vs. {model_b}: "
                "ambos modelos deben tener threshold configurado."
            )

        venn_chart = ds.venn_pair_chart(
            df=oof,
            model_a=f"{model_a}_pred",
            thr_a=threshold_a,
            model_b=f"{model_b}_pred",
            thr_b=threshold_b,
            feature=venn_feature,
            color_map={},
            suffix="_pred",
        )

        venn_name = f"venn__{model_a}__vs__{model_b}"
        venn_path = plots_dir / f"{venn_name}.png"

        venn_chart.savefig(
            venn_path,
            dpi=160,
            bbox_inches="tight",
        )

        plt.close(venn_chart)


def run_cross_validation(
    df,
    model_names,
    target,
    id_col,
    *,
    split_type="stratified_montecarlo",
    n_folds=30,
    test_fraction=0.20,
    seed=123,
    groups=None,
    metrics=None,
    output_dir=None,
    save_plots=True,
    venn_pairs=None,
    venn_feature=None,
):
    """Ejecuta CV y analiza los resultados de los modelos seleccionados."""

    if metrics is None:
        metrics = [
            "f0.5",
            "pr_auc",
            "roc_auc",
            "precision",
            "recall",
        ]

    models_dict = {
        name: (
            MODELS[name]["build"](),
            MODELS[name]["features"],
        )
        for name in model_names
    }

    stratified_types = {
        "stratified_kfold",
        "stratified_montecarlo",
    }

    cv = ds.CVConfig(
        split_type=split_type,
        n_folds=n_folds,
        strata=target if split_type in stratified_types else None,
        groups=groups,
        test_fraction=(
            test_fraction if "montecarlo" in split_type else None
        ),
        seed=seed,
    )

    cv_result = ds.cross_validate_models(
        df=df,
        models_dict=models_dict,
        target=target,
        id_col=id_col,
        cv=cv,
        task_type="binary",
        metrics=metrics,
        output_dir=output_dir,
    )

    thresholds = {
        name: MODELS[name]["threshold"]
        for name in model_names
    }

    analysis = ds.analyze_cv(
        cv_result,
        metrics=metrics,
        threshold=thresholds,
        include_train=True,
        threshold_step=0.01,
        threshold_metrics=["precision", "recall", "f0.5"],
    )

    if save_plots:
        _save_cv_plots(
            cv_result=cv_result,
            target=target,
            venn_pairs=venn_pairs,
            venn_feature=venn_feature,
        )

    return cv_result, analysis