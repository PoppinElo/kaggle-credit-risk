# Evaluación de Riesgo Crediticio --- I2A2 Perú

Proyecto de clasificación binaria desarrollado para la competencia
**I2A2 Peru - Bank Credit Risk Evaluation** de Kaggle.

El objetivo es predecir si un solicitante representa un buen o mal
riesgo crediticio a partir de información financiera y características
personales.

El proyecto implementa un flujo reproducible que integra ingesta de
datos, almacenamiento en PostgreSQL, análisis exploratorio, ingeniería
de características, modelamiento, validación cruzada, feature ablation y
generación de predicciones para Kaggle.

La solución combina herramientas del ecosistema Python con `ds_lib_v2`,
una librería propia que centraliza utilidades de validación, evaluación
y análisis de experimentos de machine learning.

------------------------------------------------------------------------

## Table of Contents

1. [Objetivo y métrica](#1-objetivo-y-métrica)
2. [Dataset](#2-dataset)
3. [Arquitectura del proyecto](#3-arquitectura-del-proyecto)
4. [Tecnologías y herramientas](#4-tecnologías-y-herramientas)
5. [Configuración del entorno](#5-configuración-del-entorno)
6. [Flujo de trabajo](#6-flujo-de-trabajo)
   - [Ingesta y almacenamiento](#61-ingesta-y-almacenamiento)
   - [Transformación de datos](#62-transformación-de-datos)
   - [Construcción de datasets](#63-construcción-de-datasets)
   - [Análisis exploratorio y Metabase](#64-análisis-exploratorio-y-metabase)
7. [Ingeniería de características y evaluación de las features creadas](#7-ingeniería-de-características-y-evaluación-de-las-features-creadas)
8. [Modelamiento](#8-modelamiento)
9. [Validación cruzada](#9-validación-cruzada)
10. [Feature importance y ablation](#10-feature-importance-y-ablation)
11. [Modelos finales y resultados](#11-modelos-finales-y-resultados)
    - [Logistic Regression V2 — Selected Features](#111-logistic-regression-v2--selected-features)
    - [Logistic Regression V2 — Typed Selected Features](#112-logistic-regression-v2--typed-selected-features)
    - [Combinación OR](#113-combinación-or)
    - [Comparación de resultados](#114-comparación-de-resultados)
12. [Generación de submissions](#12-generación-de-submissions)
13. [Registro y trazabilidad de experimentos](#13-registro-y-trazabilidad-de-experimentos)
14. [Consideraciones metodológicas](#14-consideraciones-metodológicas)
15. [Próximas mejoras](#15-próximas-mejoras)
16. [Autor](#autor)

------------------------------------------------------------------------

## 1. Objetivo y métrica

La variable objetivo es `good_credit_risk`:

| Valor | Significado |
|---|---|
| `1` | Buen riesgo crediticio |
| `0` | Mal riesgo crediticio |

La métrica principal de la competencia es **F-beta con β = 0.5**:

$$ F_{0.5} = (1 + 0.5^2) \cdot
(\mathrm{Precision} \cdot \mathrm{Recall})/(0.5^2 \cdot \mathrm{Precision} +
\mathrm{Recall}) $$

Con β = 0.5, la precisión tiene mayor peso que el recall. En el contexto
del problema, clasificar como buen riesgo a un solicitante que realmente
es mal riesgo representa un error especialmente costoso.

Por ello, el desarrollo considera tanto el desempeño de clasificación
como el comportamiento de las probabilidades, la selección del umbral y
la combinación de predicciones.

Métricas complementarias:

-   Precision
-   Recall
-   PR-AUC
-   ROC-AUC

------------------------------------------------------------------------

## 2. Dataset

Archivos proporcionados por la competencia:

| Archivo | Descripción |
|---|---|
| `train.csv` | Datos de entrenamiento con la variable objetivo. |
| `test_without_labels.csv` | Datos para generar las predicciones de Kaggle. |
| `sample_submission.csv` | Plantilla del formato de envío. |

Características generales:

-   Problema: clasificación binaria.
-   Unidad de análisis: solicitud de crédito.
-   Variable objetivo: `good_credit_risk`.
-   Dataset de entrenamiento utilizado en los experimentos:
    aproximadamente 700 observaciones.
-   Fuente: competencia I2A2 Peru - Bank Credit Risk Evaluation.

La proporción observada es cercana a 30% de buenos riesgos y 70% de
malos riesgos. Este desbalance se considera al interpretar las
distribuciones y evaluar los modelos.

Debido al tamaño reducido del conjunto de datos, se utiliza validación
cruzada repetida mediante **Stratified Monte Carlo** para evaluar los
modelos sobre diferentes particiones.

------------------------------------------------------------------------

## 3. Arquitectura del proyecto

La estructura organiza el código por responsabilidades: ingesta,
transformación, features, modelamiento, experimentación y generación de
resultados.

``` text
.
├── artifacts/
│   └── models/
├── data/
│   ├── raw/
│   │   ├── train.csv
│   │   ├── test_without_labels.csv
│   │   └── sample_submission.csv
│   ├── processed/
│   └── registry.py
├── models/
│   ├── logistic_regression__all_ftrs__v01.py
│   ├── logistic_regression__all_ftrs__v02.py
│   ├── logistic_regression__selected_ftrs__v01.py
│   ├── logistic_regression__ablt_selected_ftrs__v02.py
│   ├── logistic_regression__ablt_selected_typed_ftrs__v02.py
│   ├── logistic_regression__ablt_rescued_ftrs__v02.py
│   ├── logistic_regression__ablt_rescued_typed_ftrs__v02.py
│   └── registry.py
├── notebooks/
│   ├── 01_eda.ipynb
│   ├── 02_eda v01.ipynb
│   ├── combo_exploration.ipynb
│   ├── cross_val_results_analysis.ipynb
│   ├── LRAFTRSV01_post_ablation_analysis.ipynb
│   └── LRAFTRSV02_post_ablation_analysis.ipynb
├── results/
│   ├── ablation_importance/
│   └── cross_validation/
├── scripts/
│   ├── build_dataset.py
│   ├── generate_submission.py
│   ├── run_ablation_importance.py
│   ├── run_cross_validation.py
│   ├── run_extract_and_load.py
│   └── run_transformation.py
├── sql/
│   └── init.sql
├── src/
│   ├── elt/
│   │   ├── database.py
│   │   ├── elt.py
│   │   └── kaggle.py
│   ├── experiments/
│   │   ├── ablation_importance.py
│   │   └── cross_validation.py
│   ├── features/
│   │   ├── registry.py
│   │   ├── v01.py
│   │   └── v02.py
│   └── modeling/
│       ├── base_estimators.py
│       ├── preprocessors.py
│       └── registry.py
├── submissions/
│   ├── combos/
│   └── *.csv
├── requirements.txt
└── README.md
```

### Responsabilidades

| Directorio | Responsabilidad |
|---|---|
| `data/` | Datos originales y datasets procesados. |
| `src/elt/` | Extracción, carga y acceso a PostgreSQL. |
| `src/features/` | Transformaciones y registro de características. |
| `src/modeling/` | Estimadores, preprocesadores y registro de modelos. |
| `src/experiments/` | Lógica de validación cruzada y feature ablation. |
| `models/` | Configuraciones independientes de los modelos. |
| `scripts/` | Puntos de entrada para ejecutar los procesos. |
| `notebooks/` | EDA y análisis complementarios. |
| `sql/` | Inicialización de la base de datos. |
| `results/` | Resultados de experimentos, métricas y artefactos. |
| `artifacts/` | Modelos finales serializados. |
| `submissions/` | Predicciones generadas para Kaggle. |

------------------------------------------------------------------------

## 4. Tecnologías y herramientas

| Tecnología | Uso |
|---|---|
| Python | Procesamiento de datos y modelamiento. |
| Pandas / NumPy | Manipulación y análisis de datos. |
| PostgreSQL | Almacenamiento y consulta de los datos. |
| Metabase | Exploración analítica y dashboards. |
| Scikit-learn | Pipelines, preprocesamiento y estimadores. |
| Altair | Visualización interactiva. |
| Joblib | Serialización de modelos. |
| `ds_lib_v2` | Validación cruzada, métricas, análisis e importancia de variables. |
| MLflow | Integración prevista para tracking de experimentos. |

### `ds_lib_v2`

`ds_lib_v2` es una librería propia desarrollada para centralizar
funcionalidades reutilizables de data science. Se utiliza principalmente
para:

-   Generación reproducible de particiones de validación.
-   Entrenamiento y evaluación de modelos.
-   Cálculo unificado de métricas.
-   Análisis de resultados por fold y predicciones OOF.
-   Evaluación del comportamiento de las métricas según el umbral.
-   Feature importance y drop-column ablation.
-   Análisis de correlación y multicolinealidad.
-   Visualizaciones interactivas con Altair.

------------------------------------------------------------------------

## 5. Configuración del entorno

El proyecto utiliza un entorno Conda denominado `ds_elo`.

``` bash
conda activate ds_elo
pip install -r requirements.txt
```

La librería `ds_lib_v2` debe estar disponible en el entorno. Los scripts
se ejecutan desde la raíz del repositorio.

### PostgreSQL

La configuración inicial de la base de datos se encuentra en
`sql/init.sql`. La conexión y las operaciones de acceso a datos se
gestionan desde `src/elt/database.py`.

Las credenciales y parámetros de conexión deben mantenerse fuera del
código fuente.

------------------------------------------------------------------------

## 6. Flujo de trabajo

### 6.1. Ingesta y almacenamiento

``` bash
python -m scripts.run_extract_and_load
```

La lógica de extracción y carga se encuentra en `src/elt/`. PostgreSQL
funciona como capa de almacenamiento para los datos originales y
procesados.

### 6.2. Transformación de datos

``` bash
python -m scripts.run_transformation
```

Las transformaciones se organizan por versiones dentro de
`src/features/`:

-   `v01`: primera versión del proceso de ingeniería de características.
-   `v02`: evolución de las transformaciones y nuevas representaciones
    de variables.

El registro de transformaciones se encuentra en
`src/features/registry.py`.

### 6.3. Construcción de datasets

``` bash
python -m scripts.build_dataset --source data_v01 --version v02
```

El proceso genera datasets consistentes a partir de las transformaciones
registradas. Los datasets procesados se almacenan en `data/processed/` y
se identifican mediante un registro centralizado.

### 6.4. Análisis exploratorio y Metabase

El análisis exploratorio se desarrolla en notebooks y se complementa con un dashboard de Metabase conectado a PostgreSQL. El dashboard se organiza en cuatro pestañas. Cada una aborda una dimensión distinta del conjunto de solicitudes y permite relacionar la frecuencia de las categorías (`Count`) con la tasa de buenos riesgos (`GCR`, proporción de `good_credit_risk = 1`).

El dashboard se ejecuta localmente; por ello, el repositorio documenta sus resultados mediante imágenes exportadas. Las rutas indicadas son espacios reservados para incorporar esas imágenes.

#### Dashboard: Data Overview

![DATA OVERVIEW](docs/metabase/images/DATA_OVERVIEW.png)

Esta pestaña presenta una visión general del conjunto de datos: distribución de la variable objetivo, composición de las variables originales y señal univariada observada mediante Information Value (IV).

**Distribución de `good_credit_risk`**

La muestra contiene 700 solicitudes. Aproximadamente el 30% corresponde a buenos riesgos y el 70% a malos riesgos. Este desbalance es importante para contextualizar las tasas observadas en las demás pestañas y la evaluación posterior de los modelos.

**Composición de las variables originales**

Las variables se clasificaron según su naturaleza para describir la estructura del dataset y orientar su tratamiento durante el preprocesamiento.

| Tipo | #features | Variables |
|---|---:|---|
| Categorical | 13 | `status_of_existing_checking_account`, `credit_history`, `purpose`, `savings_account_or_bounds`, `present_employment_since`, `personal_status_and_sex`, `other_debtors_or_guarantors`, `property`, `other_installment_plans`, `housing`, `job`, `telephone`, `foreign_worker` |
| Cardinal | 3 | `duration_in_month`, `credit_amount`, `age_in_years` |
| Ordinal | 3 | `installment_rate_in_percentage_of_disposable_income`, `present_residence_since`, `number_of_existing_credits_at_this_bank` |
| Binary | 1 | `number_of_people_being_liable_to_provide_maintenance_for` |
| Identificator | 1 | `id` |
| Target | 1 | `good_credit_risk` |

**Information Value de las features raw**

Se calculó el IV de las variables originales para identificar cuáles mostraban una asociación univariada más marcada con el target. La tabla presenta también la cantidad de valores distintos y el tipo asignado a cada variable.

| Feature raw | Valores distintos | Tipo | IV |
|---|---:|---|---:|
| `status_of_existing_checking_account` | 4 | Categorical | 0.6400 |
| `duration_in_month` | 30 | Cardinal | 0.2600 |
| `credit_history` | 5 | Categorical | 0.2500 |
| `savings_account_or_bounds` | 5 | Categorical | 0.2300 |
| `present_employment_since` | 5 | Categorical | 0.1400 |
| `property` | 4 | Categorical | 0.1400 |
| `purpose` | 10 | Categorical | 0.1300 |
| `other_installment_plans` | 3 | Categorical | 0.1200 |
| `housing` | 3 | Categorical | 0.1000 |
| `age_in_years` | 52 | Cardinal | 0.0930 |
| `credit_amount` | 658 | Cardinal | 0.0860 |
| `foreign_worker` | 2 | Categorical | 0.0770 |
| `personal_status_and_sex` | 4 | Categorical | 0.0390 |
| `installment_rate_in_percentage_of_disposable_income` | 4 | Ordinal | 0.0340 |
| `other_debtors_or_guarantors` | 3 | Categorical | 0.0270 |
| `job` | 4 | Categorical | 0.0230 |
| `number_of_existing_credits_at_this_bank` | 4 | Ordinal | 0.0035 |
| `telephone` | 2 | Categorical | 0.0029 |
| `present_residence_since` | 4 | Ordinal | 0.0018 |
| `number_of_people_being_liable_to_provide_maintenance_for` | 2 | Binary | 0.00017 |

Los valores más destacados corresponden al estado de la cuenta corriente (IV = 0.64), duración del crédito (0.26), historial crediticio (0.25) y ahorros (0.23). También aparecen señales en antigüedad laboral, propiedad y propósito del crédito. Estos resultados motivaron un análisis más detallado de algunas variables categóricas y la exploración de representaciones derivadas.

El IV es una medida univariada: ayuda a priorizar variables para investigar, pero no demuestra causalidad ni que una variable aporte información incremental al combinarse con otras.

#### Dashboard: Financial Behavior & Credit History

![01 - FINANCIAL BEHAVIOR & CREDIT HISTORY](docs/metabase/images/01_FINANCIAL_BEHAVIOR_&_CREDIT_HISTORY.png)

Esta pestaña reúne las variables relacionadas con el historial crediticio y la situación financiera del solicitante. Los gráficos muestran el número de solicitudes de cada categoría y su GCR.

**Credit History**

| Categoría | Count | GCR |
|---|---:|---:|
| Critical account / other credits existing | 205 | 18% |
| Existing credits paid back duly till now | 362 | 32% |
| Delay in paying off in the past | 67 | 33% |
| All credits at this bank paid back duly | 38 | 55% |
| No credits taken / all credits paid back duly | 28 | 57% |

Las categorías asociadas con antecedentes más favorables presentan mayores tasas de buenos riesgos. La diferencia entre categorías respalda la relevancia exploratoria del historial crediticio, que también mostró IV elevado en el análisis raw.

**Number of Existing Credits at This Bank**

| Créditos existentes | Count | GCR |
|---:|---:|---:|
| 1 | 439 | 31% |
| 2 | 243 | 28% |
| 3 | 15 | 33% |
| 4 | 3 | 33% |

Las tasas son relativamente cercanas entre las categorías. Sin embargo, esta variable se considera junto con el historial crediticio, ya que su combinación puede representar perfiles que no se distinguen al analizar cada variable por separado. Las categorías con tres y cuatro créditos tienen pocos registros.

**Savings Account or Bounds**

| Categoría | Count | GCR |
|---|---:|---:|
| >= 1000 DM | 37 | 14% |
| Unknown / no savings account | 124 | 15% |
| 500 <= ... < 1000 DM | 41 | 17% |
| 100 <= ... < 500 DM | 81 | 32% |
| < 100 DM | 417 | 37% |

Se observan diferencias entre los niveles de ahorro, aunque la relación no sigue un orden monotónico. La categoría `< 100 DM` concentra la mayor cantidad de solicitudes, por lo que su tasa representa un segmento considerable de la muestra.

**Status of Existing Checking Account**

| Categoría | Count | GCR |
|---|---:|---:|
| No checking account | 276 | 12% |
| >= 200 DM / salary assignments at least 1 year | 44 | 27% |
| 0 <= ... < 200 DM | 188 | 39% |
| < 0 DM | 192 | 48% |

Esta variable presenta una de las separaciones más marcadas entre categorías. El resultado es coherente con su IV raw de 0.64, el más alto entre las variables evaluadas. La asociación observada es descriptiva y no debe interpretarse como causal.

#### Dashboard: Applicant Profile & Stability

![02 - APPLICANT PROFILE & STABILITY](docs/metabase/images/02_APPLICANT_PROFILE_&_STABILITY.png)

Esta pestaña explora características personales, familiares, laborales y residenciales de los solicitantes.

**Present Employment Since**

| Categoría | Count | GCR |
|---|---:|---:|
| 4 <= ... < 7 years | 113 | 20% |
| >= 7 years | 184 | 26% |
| 1 <= ... < 4 years | 246 | 28% |
| < 1 year | 120 | 43% |
| Unemployed | 37 | 46% |

Las tasas observadas no siguen una relación monotónica con la antigüedad laboral. Por tanto, no se asume que una mayor permanencia en el empleo implique necesariamente un mayor GCR.

**Housing × Residence Duration**

| Housing | Residence duration | Count | GCR |
|---|---|---:|---:|
| Own | Longer | 149 | 17% |
| Own | Shorter | 353 | 29% |
| For free | Shorter | 15 | 33% |
| Rent | Shorter | 55 | 38% |
| Rent | Longer | 68 | 43% |
| For free | Longer | 60 | 43% |

La combinación de vivienda y duración de residencia permite observar diferencias entre perfiles. Este patrón motivó explorar una característica conjunta (`residence_housing_profile`) en la ingeniería de features.

**Personal Status & Sex**

| Categoría | Count | GCR |
|---|---:|---:|
| Male single | 386 | 27% |
| Male married / widowed | 67 | 28% |
| Female divorced / separated / married | 209 | 35% |
| Male divorced / separated | 38 | 37% |

Se observan diferencias entre categorías, aunque los tamaños de muestra no son iguales. El gráfico se interpreta de forma descriptiva y no atribuye causalidad a las características personales.

**Dependents × Personal Status / Sex**

| Dependents | Categoría | Count | GCR |
|---:|---|---:|---:|
| 1 | Female divorced / separated / married | 197 | 35% |
| 1 | Male divorced / separated | 35 | 40% |
| 1 | Male married / widowed | 67 | 28% |
| 1 | Male single | 290 | 26% |
| 2 | Female divorced / separated / married | 12 | 42% |
| 2 | Male divorced / separated | 3 | 0% |
| 2 | Male single | 96 | 30% |

La segmentación permite observar diferencias entre perfiles familiares. Las categorías con muy pocas solicitudes —por ejemplo, tres observaciones— deben interpretarse con especial cautela.

**Foreign Worker**

| Categoría | Count | GCR |
|---|---:|---:|
| No | 28 | 7.1% |
| Yes | 672 | 31% |

La diferencia entre categorías es visible, pero existe un fuerte desbalance en su frecuencia. La categoría `No` contiene solamente 28 solicitudes, por lo que su tasa puede ser inestable.

**Other Debtors / Guarantors**

| Categoría | Count | GCR |
|---|---:|---:|
| Guarantor | 34 | 21% |
| None | 636 | 30% |
| Co-applicant | 30 | 43% |

Las solicitudes con co-solicitante presentan un GCR mayor en esta muestra. No obstante, tanto esta categoría como la de garante tienen pocos registros.

#### Dashboard: Credit Structure

![03 - CREDIT STRUCTURE & REPAYMENT](docs/metabase/images/03_CREDIT_STRUCTURE_&_REPAYMENT_CONDITIONS.png)

Esta pestaña reúne las variables que describen las condiciones cuantitativas del crédito.

**Duration in Month**

| Duration (months) | Count | GCR |
|---:|---:|---:|
| 4 | 5 | 0% |
| 6 | 53 | 11% |
| 7 | 3 | 0% |
| 8 | 5 | 0% |
| 9 | 37 | 27% |
| 10 | 21 | 14% |
| 11 | 5 | 0% |
| 12 | 131 | 27% |
| 13 | 1 | 0% |
| 14 | 3 | 0% |
| 15 | 45 | 22% |
| 18 | 74 | 39% |
| 20 | 7 | 14% |
| 21 | 18 | 33% |
| 22 | 1 | 0% |
| 24 | 130 | 33% |
| 26 | 1 | 0% |
| 27 | 8 | 25% |
| 28 | 2 | 50% |
| 30 | 29 | 34% |
| 33 | 2 | 0% |
| 36 | 59 | 44% |
| 39 | 4 | 25% |
| 40 | 1 | 100% |
| 42 | 9 | 22% |
| 45 | 2 | 50% |
| 47 | 1 | 0% |
| 48 | 33 | 55% |
| 54 | 1 | 100% |
| 60 | 9 | 44% |

El gráfico de burbujas permite observar conjuntamente duración, GCR y volumen de solicitudes. Algunas duraciones presentan tasas altas, pero con muy pocos registros; por ejemplo, 40 y 54 meses tienen una sola observación cada una. Las conclusiones deben centrarse en patrones respaldados por grupos con mayor frecuencia.

**Installment Rate**

| Installment rate | Count | GCR |
|---:|---:|---:|
| 1 | 99 | 24% |
| 2 | 167 | 26% |
| 3 | 112 | 32% |
| 4 | 322 | 33% |

Se observa un incremento moderado del GCR entre las categorías. Esta variable representa la proporción del ingreso disponible comprometida en cuotas; su comportamiento se analiza como asociación descriptiva.

#### Síntesis del análisis exploratorio

El análisis permitió identificar variables raw con señal univariada destacada y categorías con diferencias descriptivas en el GCR. En particular, el historial crediticio, el estado de la cuenta corriente y los ahorros mostraron patrones relevantes. También surgieron hipótesis de interacción, especialmente entre historial crediticio y créditos existentes, y entre vivienda y duración de residencia.

Estos hallazgos guiaron la ingeniería de características. No constituyen evidencia causal ni bastan para afirmar que una variable mejora el modelo: esa contribución se contrasta posteriormente mediante validación cruzada y feature ablation.

------------------------------------------------------------------------

## 7. Ingeniería de características y evaluación de las features creadas

Las observaciones del EDA y el análisis de IV de las variables originales sirvieron como punto de partida para formular hipótesis de nuevas representaciones.

Las transformaciones se organizan por versiones en `src/features/`. La versión `v02` incorpora, entre otras, características ordinales y perfiles derivados de combinaciones de variables.

Algunos ejemplos de las hipótesis exploradas:

| Feature derivada | Variables de origen | Hipótesis explorada |
|---|---|---|
| `checking_account_ranked` | Estado de cuenta corriente | Representar el orden definido para las categorías de checking account. |
| `credit_history_credits_profile_ranked` | Historial crediticio + créditos existentes | Combinar la calidad del historial con la cantidad de créditos en el banco. |
| `savings_account_or_bounds_ranked` | Categoría de ahorro | Representar las categorías de ahorro mediante una codificación ordinal definida. |
| `duration_in_year` | Duración en meses | Expresar la duración en una escala temporal más interpretable. |
| `residence_housing_profile_ranked` | Vivienda + duración de residencia | Representar perfiles residenciales combinados. |
| `present_employment_since_ranked` | Antigüedad laboral | Codificar las categorías de empleo en una escala ordenada definida. |
| `purpose_checking_profile_ranked` | Propósito + estado de cuenta corriente | Explorar perfiles que combinan el propósito del préstamo y la situación de cuenta. |
| `property_credit_profile_ranked` | Propiedad + monto del crédito | Explorar perfiles que combinan patrimonio declarado y monto solicitado. |
| `maintenance_credit_profile_ranked` | Dependientes + monto del crédito | Explorar la combinación de obligaciones familiares y monto solicitado. |
| `maintenance_family_profile_ranked` | Dependientes + estado civil/sexo | Representar perfiles familiares combinados. |

Las codificaciones ordinales representan hipótesis de orden definidas para el problema. No deben interpretarse automáticamente como distancias equivalentes entre categorías.

### IV de features creadas

Después de construir las nuevas representaciones, se calculó nuevamente el IV para estudiar su asociación individual con el target.

| Feature creada | IV |
|---|---:|
| `checking_account_ranked` | 0.64 |
| `credit_history_credits_profile_ranked` | 0.28 |
| `savings_account_or_bounds_ranked` | 0.23 |
| `duration_in_year` | 0.22 |
| `residence_housing_profile_ranked` | 0.17 |
| `present_employment_since_ranked` | 0.14 |
| `credit_amount_ranked` | 0.12 |
| `credit_amount` | 0.10 |
| `foreign_worker_is_yes` | 0.08 |
| `personal_status_and_sex_ranked` | 0.04 |
| `installment_rate_in_percentage_of_disposable_income` | 0.03 |
| `other_debtors_or_guarantors_ranked` | 0.01 |

#### Comparación e interpretación

La comparación entre los resultados de IV raw y los de las features creadas ayudó a evaluar las hipótesis iniciales:

- `checking_account_ranked` conserva una señal univariada alta, consistente con el IV de la variable original.
- `credit_history_credits_profile_ranked` presenta un IV de 0.28, superior al IV raw de `credit_history` (0.25). Es una señal exploratoria favorable para la combinación con créditos existentes.
- `residence_housing_profile_ranked` presenta IV de 0.17, mientras que `present_residence_since` por sí sola tenía IV de 0.0018. Esto respalda investigar la representación combinada con vivienda, aunque la comparación no constituye por sí sola una prueba de mejora predictiva.
- `duration_in_year` mantiene una señal univariada relevante (IV = 0.22), cercana a la observada para `duration_in_month` (IV = 0.26).
- Algunas variables con IV raw bajo se mantuvieron como candidatas para explorar su contribución en combinación con otras variables.

La comparación de IV debe interpretarse con cuidado: las variables pueden tener distinta cardinalidad, agrupaciones y codificaciones. El IV sirve para priorizar hipótesis; la evaluación de utilidad incremental se realiza mediante validación cruzada y feature ablation.

### Multicolinealidad: VIF

Se calculó el Variance Inflation Factor (VIF) para revisar la multicolinealidad lineal entre las características del conjunto evaluado.

| Feature | VIF | Evaluación |
|---|---:|---|
| `credit_history_ranked` | 1.25 | Bajo (< 5) |
| `number_of_existing_credits_at_this_bank_eq1` | 1.20 | Bajo (< 5) |
| `checking_account_ranked` | 1.15 | Bajo (< 5) |
| `savings_account_or_bounds_ranked` | 1.10 | Bajo (< 5) |
| `duration_in_year` | 1.09 | Bajo (< 5) |
| `maintenance_family_profile_ranked` | 1.08 | Bajo (< 5) |
| `present_employment_since_ranked` | 1.07 | Bajo (< 5) |
| `installment_rate_in_percentage_of_disposable_income` | 1.06 | Bajo (< 5) |
| `foreign_worker_is_yes` | 1.06 | Bajo (< 5) |
| `residence_housing_profile_ranked` | 1.06 | Bajo (< 5) |
| `other_debtors_or_guarantors_ranked` | 1.05 | Bajo (< 5) |

Los valores observados son bajos y no indican multicolinealidad lineal preocupante dentro del conjunto evaluado. Esto no implica que las variables sean estadísticamente independientes ni descarta redundancias no lineales. La tabla corresponde al conjunto de características utilizado en ese análisis y no necesariamente al mismo conjunto de la tabla de IV.

------------------------------------------------------------------------

## 8. Modelamiento

Los estimadores base y preprocesadores se encuentran en `src/modeling/`.
Las configuraciones específicas se organizan dentro de `models/`.

Los modelos desarrollados utilizan Logistic Regression como estimador
principal, con diferentes conjuntos de características y estrategias de
preprocesamiento.

Estrategias evaluadas:

-   `standard_scaler`: escalamiento estándar de las variables.
-   `typed_preprocessor`: preprocesamiento diferenciado según el tipo de
    variable.

Los modelos se registran en `models/registry.py`, lo que permite
seleccionarlos por identificador al ejecutar los experimentos.

------------------------------------------------------------------------

## 9. Validación cruzada

La validación cruzada se ejecuta mediante:

``` bash
python -m scripts.run_cross_validation
```

La lógica experimental se encuentra en
`src/experiments/cross_validation.py` y utiliza `ds_lib_v2` para generar
los splits, entrenar los modelos y analizar los resultados.

### Configuración de referencia

  Parámetro            Valor
  -------------------- ------------------------
  Tipo de validación   Stratified Monte Carlo
  Número de folds      30
  Fracción de test     30%
  Semilla              123
  Métrica principal    F0.5

La estratificación permite mantener aproximadamente la proporción de
clases del target en los conjuntos de entrenamiento y evaluación. Con
aproximadamente 700 observaciones, cada fold utiliza alrededor de 210
observaciones para evaluación.

### Métricas analizadas

-   F0.5 Score.
-   Precision.
-   Recall.
-   PR-AUC.
-   ROC-AUC.

También se estudia el comportamiento de las métricas frente a diferentes
umbrales de clasificación.

### Artefactos generados

Cada experimento se almacena en un directorio independiente:

``` text
results/cross_validation/
└── exp_<experiment_id>/
    ├── config.json
    ├── cv_results.parquet
    ├── cv_splits.parquet
    ├── metrics/
    │   ├── fold_metrics_test.parquet
    │   ├── fold_metrics_train.parquet
    │   ├── fold_metrics_gap.parquet
    │   ├── summary_metrics_test.parquet
    │   ├── summary_metrics_train.parquet
    │   └── threshold_sweep_oof.parquet
    ├── models/
    └── plots/
```

Los resultados permiten analizar el desempeño promedio, la variabilidad
entre folds y la diferencia entre entrenamiento y evaluación.

------------------------------------------------------------------------

## 10. Feature importance y ablation

El análisis de importancia de variables se ejecuta mediante:

``` bash
python -m scripts.run_ablation_importance --help
```

Ejemplo:

``` bash
python -m scripts.run_ablation_importance \
    --model logistic_regression__all_ftrs__v02 \
    --dataset train_v02
```

La lógica se encuentra en `src/experiments/ablation_importance.py`.

El procedimiento de drop-column consiste en:

1.  Entrenar y evaluar un modelo con el conjunto completo de
    características.
2.  Eliminar una característica.
3.  Volver a entrenar y evaluar el modelo.
4.  Comparar el desempeño con el modelo base.
5.  Identificar las variables cuya eliminación produce una mayor pérdida
    de desempeño.

La métrica utilizada como referencia para el análisis es PR-AUC.

Los resultados se almacenan en `results/ablation_importance/`. Este
análisis permite identificar variables relevantes y construir
subconjuntos más compactos, que posteriormente se evalúan mediante
nuevos experimentos de validación cruzada.

------------------------------------------------------------------------

## 11. Modelos finales y resultados

Después de los experimentos de ingeniería de características, selección
de variables y validación cruzada, se seleccionaron dos modelos Logistic
Regression como componentes de la solución final. También se evaluó una
estrategia de combinación de predicciones mediante unión lógica (`OR`).

### 11.1. Logistic Regression V2 --- Selected Features

![Métricas según threshold - LR Selected Features](results/cross_validation/exp_20261209_202209_0025/plots/logistic_regression__ablt_selected_ftrs__v02/metrics_vs_threshold.png)

| Parámetro | Valor |
|---|---|
| Modelo | Logistic Regression |
| Versión de features | V02 |
| Número de features | 11 |
| Preprocesamiento | StandardScaler |
| Threshold | 0.50 |

Métricas de validación cruzada:

| Métrica | Resultado |
|---|---:|
| F0.5 | 0.6101 |
| PR-AUC | 0.6547 |
| Precision | 0.6998 |
| Recall | 0.4138 |

Artefacto:

``` text
artifacts/models/
└── logistic_regression__ablt_selected_ftrs__v02__thr050.joblib
```

Submission:

``` text
submissions/
└── logistic_regression__ablt_selected_ftrs__v02__thr050__submission.csv
```

### 11.2. Logistic Regression V2 --- Typed Selected Features

| Parámetro | Valor |
|---|---|
| Modelo | Logistic Regression |
| Versión de features | V02 |
| Número de features | 11 |
| Preprocesamiento | Typed Preprocessor |
| Threshold | 0.53 |

Métricas de validación cruzada:

![Métricas según threshold - LR Typed Selected Features](results/cross_validation/exp_20261209_202209_0025/plots/logistic_regression__ablt_selected_typed_ftrs__v02/metrics_vs_threshold.png)

| Métrica | Resultado |
|---|---:|
| F0.5 | 0.6080 |
| PR-AUC | 0.6578 |
| Precision | 0.6686 |
| Recall | 0.4524 |

Artefacto:

``` text
artifacts/models/
└── logistic_regression__ablt_selected_typed_ftrs__v02__thr053.joblib
```

Submission:

``` text
submissions/
└── logistic_regression__ablt_selected_typed_ftrs__v02__thr053__submission.csv
```

### 11.3. Combinación OR

Se exploró una estrategia de combinación de ambos modelos. La regla OR
considera positiva una observación cuando al menos uno de los dos
modelos predice un buen riesgo crediticio:

$$\hat{y}_{\mathrm{OR}} = \hat{y}_{\mathrm{LR}} \lor \hat{y}_{\mathrm{Typed}}$$

Los modelos mantienen sus respectivos umbrales:

-   Logistic Regression V2: `0.50`.
-   Logistic Regression V2 Typed: `0.53`.

La combinación busca aprovechar las predicciones positivas de ambos
modelos.

![Solapamiento de predicciones entre los dos modelos](results/cross_validation/exp_20261209_202209_0025/plots/venn__logistic_regression__ablt_selected_ftrs__v02__vs__logistic_regression__ablt_selected_typed_ftrs__v02.png)

La distribución de las decisiones es la siguiente:

| Región | Regla de aprobación | Registros | Valor mostrado |
|---|---|---:|---:|
| Intersección | Ambos modelos aprueban | 1,085 | 0.70 |
| Solo Selected Features | Solo LR Selected Features aprueba | 284 | 0.49 |
| Solo Typed Selected Features | Solo LR Typed Selected Features aprueba | 40 | 0.55 |
| Ninguno | Ninguno de los dos modelos aprueba | 4,891 | 0.20 |

La mayor parte de las aprobaciones coincide entre ambos modelos (1,085
registros). También existen 284 registros aprobados únicamente por el
modelo Selected Features y 40 aprobados únicamente por el modelo Typed.
Esta diferencia muestra que, aunque ambos modelos tienen configuraciones
y resultados de validación cercanos, sus decisiones no son idénticas.

**Nota:** los 6,300 registros se obtuvieron al combinar las observaciones
de todos los folds de validación cruzada. Por tanto, esta visualización
resume las predicciones reunidas de los folds y no debe interpretarse
como el número de solicitudes únicas del dataset original.

Submission:

``` text
submissions/combos/
└── logistic_regression__ablt_selected_ftrs_OR_typed_ftrs__v02__thr050_thr053__submission.csv
```

La combinación OR es, hasta el momento, la mejor solución desarrollada
en el proyecto, alcanzando **Top 2 según el Private Score** de la
competencia.

### 11.4. Comparación de resultados

| Modelo | Features | Preprocesamiento | Threshold | F0.5 CV | PR-AUC CV | Kaggle Public | Kaggle Private |
|---|---:|---|---:|---:|---:|---:|---:|
| LR V2 Selected | 11 | StandardScaler | 0.50 | 0.6101 | 0.6547 | 0.60606 | **0.64777** |
| LR V2 Typed | 11 | Typed | 0.53 | 0.6080 | 0.6578 | 0.60439 | **0.63876** |
| LR V2 OR Typed | 11 + 11 | - | 0.50 / 0.53 | - | - | 0.61306 | **0.68441** |

Los resultados de validación cruzada y Kaggle representan evaluaciones
diferentes y deben interpretarse por separado.

------------------------------------------------------------------------

## 12. Generación de submissions

Los modelos finales serializados se encuentran en `artifacts/models/`.
La generación de predicciones se realiza mediante
`scripts/generate_submission.py`.

Consultar los argumentos disponibles:

``` bash
python -m scripts.generate_submission --help
```

El formato requerido por Kaggle es:

``` csv
id,good_credit_risk
```

Las predicciones deben generarse utilizando el modelo seleccionado y el
umbral definido en su configuración.

Las submissions individuales se almacenan en `submissions/` y las
combinaciones de predicciones en `submissions/combos/`.

------------------------------------------------------------------------

## 13. Registro y trazabilidad de experimentos

Los experimentos se organizan en directorios independientes dentro de
`results/cross_validation/`.

Cada ejecución conserva información sobre:

-   Configuración del experimento.
-   Modelos evaluados.
-   Particiones de validación.
-   Predicciones OOF.
-   Métricas de entrenamiento y evaluación.
-   Diferencias entre entrenamiento y evaluación.
-   Barridos de umbral.
-   Modelos entrenados por fold.
-   Gráficos de análisis.

El archivo `results/cross_validation/experiments_registry.csv` permite
mantener un registro centralizado de las ejecuciones.

### Integración futura con MLflow

Se contempla integrar MLflow para centralizar el seguimiento de
experimentos y facilitar la comparación de modelos. La integración
permitirá registrar parámetros, métricas, umbrales, experimentos de
feature ablation, modelos y artefactos.

------------------------------------------------------------------------

## 14. Consideraciones metodológicas

Para mantener la reproducibilidad y reducir el riesgo de data leakage:

-   Las transformaciones que aprenden parámetros de los datos deben
    ajustarse únicamente con las observaciones de entrenamiento de cada
    fold.
-   La selección de características debe realizarse sin utilizar
    información del conjunto de test final.
-   Los modelos deben compararse utilizando los mismos splits cuando se
    busca atribuir diferencias de desempeño a cambios en sus
    configuraciones.
-   El análisis de umbrales debe realizarse sobre datos de validación.
-   Las métricas promedio deben interpretarse junto con su variabilidad
    entre folds.
-   Los resultados de Kaggle deben considerarse como una evaluación
    externa y no como sustituto de la validación cruzada.
-   Los análisis de IV y GCR son exploratorios y no deben interpretarse
    como evidencia causal.

El objetivo es mantener un proceso de experimentación controlado,
reproducible y fácil de mantener.

------------------------------------------------------------------------

## 15. Próximas mejoras

-   Incorporar las imágenes finales exportadas desde Metabase.
-   Documentar nuevas hipótesis de ingeniería de características.
-   Integrar MLflow para tracking y comparación de experimentos.
-   Profundizar el análisis de estabilidad de predicciones y selección
    de umbrales.
-   Evaluar nuevas estrategias de combinación de modelos.
-   Automatizar la generación y validación de submissions.

------------------------------------------------------------------------

## Autor

**Kevin Juan Roman**

Proyecto desarrollado para la competencia **I2A2 Peru - Bank Credit Risk
Evaluation** de Kaggle.
