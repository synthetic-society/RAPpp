"""RAP++ (Relaxed Adaptive Projection).

The code under this package is vendored from the reference implementation
(https://github.com/amazon-science/relaxed-adaptive-projection/, commit acfa716) with relative imports;
changes to its behaviour are marked PATCH. :class:`RAPppModel` is a thin wrapper that runs it as upstream's
main.py and run.py do.
"""

from __future__ import annotations

import logging

from typing import Any

import numpy as np
import pandas as pd

from .dataloading.dataloading_util import get_upsampled_dataset_from_relaxed
from .dataloading.transformer import Transformer
from .mechanisms.rap_pp import RAPpp, RAPppConfiguration
from .modules.marginal_queries import MarginalQueryClass
from .modules.random_features_linear import RandomFeaturesLinearQueryClass


log = logging.getLogger(__name__)

#: Integer columns with fewer distinct values than this are treated as categorical when the
#: configuration does not say which columns are which.
COL_NUNIQUE_THRESHOLD = 10

#: Default number of random halfspace projections in the second query class. The paper uses
#: 200_000; that is also what makes RAP++ expensive, so we recommend trying a lower value.
DEFAULT_RANDOM_PROJECTIONS = 200_000

#: Rows processed at a time (upstream main.py uses 2000 for projections).
DEFAULT_MAX_ROWS = 2_000


def split_column_types(data: pd.DataFrame) -> tuple[list[str], list[str]]:
    """Split columns into (categorical, continuous) from their dtypes.

    Only used when RAPppModel has no explicit split. Non-numeric columns are categorical, as
    are integer columns with fewer than :data:`COL_NUNIQUE_THRESHOLD` distinct values.
    """
    categorical: list[str] = []
    continuous: list[str] = []
    for column in data.columns:
        values = data[column]
        if not pd.api.types.is_numeric_dtype(values) or pd.api.types.is_bool_dtype(values):
            categorical.append(str(column))
        elif pd.api.types.is_integer_dtype(values) and values.nunique() < COL_NUNIQUE_THRESHOLD:
            categorical.append(str(column))
        else:
            continuous.append(str(column))
    return categorical, continuous


def default_configurations(
    marginal_epochs: int | None,
    projection_epochs: int,
) -> list[RAPppConfiguration]:
    """Specify the two phases of the reference implementation's ``main.py``.

    Phase one fits low-order marginals over the categorical columns, phase two fits random
    halfspace projections that mix the continuous ones. ``get_dp_select_epochs`` decides how many
    selection rounds each phase gets, and ``get_privacy_budget_weight`` how the zCDP budget is
    divided between them: proportional to the number of categorical and continuous columns.

    Setting ``marginal_epochs`` to None reproduces the reference behaviour with one selection round
    per categorical column.
    """
    marginal_rounds = (
        (lambda domain: len(domain.get_cat_cols())) if marginal_epochs is None else (lambda _: marginal_epochs)
    )
    return [
        RAPppConfiguration(
            iterations=[1],
            sigmoid_doubles=[0],
            optimizer_learning_rate=[0.003],
            top_q=1,
            get_dp_select_epochs=marginal_rounds,
            get_privacy_budget_weight=lambda domain: len(domain.get_cat_cols()),
            debug=False,
        ),
        RAPppConfiguration(
            iterations=[3],
            sigmoid_0=[2],
            sigmoid_doubles=[10],
            optimizer_learning_rate=[0.006],
            top_q=5,
            get_dp_select_epochs=lambda _: projection_epochs,
            get_privacy_budget_weight=lambda domain: len(domain.get_cont_cols()),
            debug=False,
        ),
    ]


class RAPppModel:
    """Fit RAP or RAP++ and sample rows from the relaxed dataset it optimises.

    RAP++ optimises a fixed-size *relaxed* dataset ``D'`` (continuous columns in [0, 1],
    categorical columns as one-hot features) against noisy answers to two families of queries:
    k-way marginals over the categorical columns, and random halfspace projections over the
    continuous ones. ``sample`` expands each of the ``num_generated_points`` relaxed rows into
    ``oversample`` hard rows, as upstream's run.py does, and draws the requested count from them.

    Privacy
    -------
    ``(epsilon, delta)`` is the total budget, converted to zCDP by RAP++'s Proposition 1.3
    conversion. Without ``delta`` the reference implementation's ``1 / n**2`` is used.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        *,
        algorithm: str = "RAP++",
        k: int = 2,
        seed: int = 0,
        num_generated_points: int = 1000,
        marginal_epochs: int | None = None,
        projection_epochs: int = 50,
        num_random_projections: int = DEFAULT_RANDOM_PROJECTIONS,
        max_number_rows: int = DEFAULT_MAX_ROWS,
        max_number_queries: int = 256,
        oversample: int = 40,
        categorical_columns: list[str] | None = None,
        continuous_columns: list[str] | None = None,
        target_columns: list[str] | None = None,
    ) -> None:
        if algorithm not in ("RAP", "RAP++"):
            raise ValueError("algorithm must be 'RAP' or 'RAP++'.")
        for parameter, batch_size in (("max_number_rows", max_number_rows), ("max_number_queries", max_number_queries)):
            if isinstance(batch_size, bool) or not isinstance(batch_size, (int, np.integer)) or batch_size < 1:
                raise ValueError(f"{parameter} must be a positive integer.")
        self.algorithm = algorithm
        self.epsilon = epsilon
        self.k = k
        self.seed = seed
        self.num_generated_points = num_generated_points
        self.marginal_epochs = marginal_epochs
        self.projection_epochs = projection_epochs
        self.num_random_projections = num_random_projections
        self.max_number_rows = max_number_rows
        self.max_number_queries = max_number_queries
        self.oversample = oversample
        self.categorical_columns = categorical_columns
        self.continuous_columns = continuous_columns
        self.target_columns = target_columns
        self._mechanism: RAPpp | None = None
        self._transformer: Transformer | None = None
        self._domain: Any = None

    def fit(self, data: pd.DataFrame, **kwargs: Any) -> RAPppModel:
        """Fit RAP++ on a the provided tabular dataset ``data``."""
        self.epsilon = float(kwargs.pop("epsilon", self.epsilon))
        self.seed = int(kwargs.pop("seed", self.seed))
        delta = kwargs.pop("delta", None)
        categories = kwargs.pop("categories", None)
        if kwargs:
            raise TypeError(f"Unexpected fit arguments: {sorted(kwargs)}")

        categorical, continuous = self.categorical_columns, self.continuous_columns
        if categorical is None or continuous is None:
            categorical, continuous = split_column_types(data)
        targets = list(self.target_columns or [])
        unknown = [name for name in targets if name not in categorical]
        if unknown:
            raise ValueError(f"target_columns must be categorical columns, got {unknown}")
        if not categorical:
            raise ValueError("RAP++ needs a categorical column: its marginal queries and its targets are categorical.")
        # without targets, the threshold queries fall back to upstream's binary columns
        targets = targets or None

        # PATCH: with public categories the continuous columns arrive scaled to [0, 1] on public bounds, as
        # upstream's acs.py scales them on the full state table; otherwise scale them on this sample
        transformer = Transformer(categorical, continuous, bin_size=None, normalize=categories is None)
        transformer.fit(data, categories=categories)
        dataset = transformer.transform(data, target=targets)

        phases = 2 if self.algorithm == "RAP++" else 1
        mechanism = RAPpp(
            default_configurations(self.marginal_epochs, self.projection_epochs)[:phases],
            [
                MarginalQueryClass(K=self.k, max_number_rows=self.max_number_rows),
                RandomFeaturesLinearQueryClass(
                    self.num_random_projections,
                    max_number_rows=self.max_number_rows,
                    max_number_queries=self.max_number_queries,
                ),
            ][:phases],
            num_generated_points=self.num_generated_points,
            name=self.algorithm,
        )
        log.info(
            "Fitting %s on %d rows (%d categorical, %d continuous columns) at epsilon=%g, "
            "optimising %d relaxed rows",
            self.algorithm,
            len(data),
            len(categorical),
            len(continuous),
            self.epsilon,
            self.num_generated_points,
        )
        mechanism.initialize(dataset, self.seed)
        mechanism.train(epsilon=self.epsilon, seed=self.seed, delta=delta)

        self.run_info = {"algorithm": mechanism.algo_name, "delta": mechanism.delta, "cdp_rho": mechanism.rho}
        self.run_info.update(max_number_rows=self.max_number_rows, max_number_queries=self.max_number_queries)
        self._mechanism = mechanism
        self._transformer = transformer
        self._domain = dataset.domain
        return self

    def sample(self, count: int) -> pd.DataFrame:
        """Expand the relaxed rows ``oversample`` times, as upstream's run.py does, and draw ``count`` rows."""
        if self._mechanism is None or self._transformer is None:
            raise RuntimeError("RAPppModel must be fitted before sampling")

        relaxed = np.asarray(self._mechanism.get_dprime())
        expanded = get_upsampled_dataset_from_relaxed(relaxed, self._domain, self.oversample, self.seed)
        # PATCH: upstream releases all n_hat * oversample rows; PrivacyPark asks for a row count
        rows = np.random.default_rng(self.seed).choice(len(expanded.df), size=count, replace=count > len(expanded.df))
        expanded.df = expanded.df.iloc[rows].reset_index(drop=True)
        return self._transformer.inverse_transform(expanded)
