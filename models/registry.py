# v01
from models.logistic_regression__all_ftrs__v01 import (
    LogisticRegressionAllFtrsV01,
    FEATURES as LOGISTIC_REGRESSION_V01_FEATURES,
)

from models.logistic_regression__selected_ftrs__v01 import (
    LogisticRegressionSelectedFtrsV01,
    LOGISTIC_REGRESSION_SELECTED_V01_FEATURES,
    THR as LOGISTIC_REGRESSION_SELECTED_V01_THR,
)

from models.logistic_regression__selected_plus_ftrs__v01 import (
    LogisticRegressionSelectedPlusFtrsV01,
    LOGISTIC_REGRESSION_SELECTED_PLUS_V01_FEATURES,
    THR as LOGISTIC_REGRESSION_SELECTED_PLUS_V01_THR,
)

# v02
from models.logistic_regression__all_ftrs__v02 import (
    LogisticRegressionAllFtrsV02,
    FEATURES as LOGISTIC_REGRESSION_V02_FEATURES,
)

from models.logistic_regression__typed__all_ftrs__v02 import (
    LogisticRegressionTypedAllFtrsV02,
    FEATURES as LOGISTIC_REGRESSION_TYPED_V02_FEATURES,
)
# selected and rescued
from models.logistic_regression__ablt_selected_ftrs__v02 import (
    LogisticRegressionAbltSelectedV02,
    FEATURES as LOGISTIC_REGRESSION_ABLT_SELECTED_V02_FEATURES,
    THR as LOGISTIC_REGRESSION_ABLT_SELECTED_V02_THR,
)

from models.logistic_regression__ablt_rescued_ftrs__v02 import (
    LogisticRegressionAbltRescuedV02,
    FEATURES as LOGISTIC_REGRESSION_ABLT_RESCUED_V02_FEATURES,
    THR as LOGISTIC_REGRESSION_ABLT_RESCUED_V02_THR,
)

from  models.logistic_regression__ablt_selected_typed_ftrs__v02 import (
    LogisticRegressionAbltSelectedTypedV02,
    FEATURES as LOGISTIC_REGRESSION_ABLT_SELECTED_TYPED_V02_FEATURES,
    THR as LOGISTIC_REGRESSION_ABLT_SELECTED_TYPED_V02_THR,
)

from models.logistic_regression__ablt_rescued_typed_ftrs__v02 import (
    LogisticRegressionAbltRescuedTypedV02,
    FEATURES as LOGISTIC_REGRESSION_ABLT_RESCUED_TYPED_V02_FEATURES,
    THR as LOGISTIC_REGRESSION_ABLT_RESCUED_TYPED_V02_THR,
)


MODELS = {
    # v01
    "logistic_regression__all_ftrs__v01": {
        "build": LogisticRegressionAllFtrsV01.build,
        "features": LOGISTIC_REGRESSION_V01_FEATURES,
        "threshold": 0.5,
    },
    "logistic_regression__selected_ftrs__v01": {
        "build": LogisticRegressionSelectedFtrsV01.build,
        "features": LOGISTIC_REGRESSION_SELECTED_V01_FEATURES,
        "threshold": LOGISTIC_REGRESSION_SELECTED_V01_THR,
    },
    "logistic_regression__selected_plus_ftrs__v01": {
        "build": LogisticRegressionSelectedPlusFtrsV01.build,
        "features": LOGISTIC_REGRESSION_SELECTED_PLUS_V01_FEATURES,
        "threshold": LOGISTIC_REGRESSION_SELECTED_PLUS_V01_THR,
    },

    # v02
    "logistic_regression__all_ftrs__v02": {
        "build": LogisticRegressionAllFtrsV02.build,
        "features": LOGISTIC_REGRESSION_V02_FEATURES,
        "threshold": 0.5,
    },
    "logistic_regression__typed__all_ftrs__v02": {
        "build": LogisticRegressionTypedAllFtrsV02.build,
        "features": LOGISTIC_REGRESSION_TYPED_V02_FEATURES,
        "threshold": 0.5,
    },
    # selected and rescued
    "logistic_regression__ablt_selected_ftrs__v02": {
        "build": LogisticRegressionAbltSelectedV02.build,
        "features": LOGISTIC_REGRESSION_ABLT_SELECTED_V02_FEATURES,
        "threshold": LOGISTIC_REGRESSION_ABLT_SELECTED_V02_THR,
    },
    "logistic_regression__ablt_rescued_ftrs__v02": {
        "build": LogisticRegressionAbltRescuedV02.build,
        "features": LOGISTIC_REGRESSION_ABLT_RESCUED_V02_FEATURES,
        "threshold": LOGISTIC_REGRESSION_ABLT_RESCUED_V02_THR,
    },
    "logistic_regression__ablt_selected_typed_ftrs__v02": {
        "build": LogisticRegressionAbltSelectedTypedV02.build,
        "features": LOGISTIC_REGRESSION_ABLT_SELECTED_TYPED_V02_FEATURES,
        "threshold": LOGISTIC_REGRESSION_ABLT_SELECTED_TYPED_V02_THR,
    },
    "logistic_regression__ablt_rescued_typed_ftrs__v02": {
        "build": LogisticRegressionAbltRescuedTypedV02.build,
        "features": LOGISTIC_REGRESSION_ABLT_RESCUED_TYPED_V02_FEATURES,
        "threshold": LOGISTIC_REGRESSION_ABLT_RESCUED_TYPED_V02_THR,
    },
}