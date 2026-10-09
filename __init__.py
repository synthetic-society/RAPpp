"""RAP++ (Relaxed Adaptive Projection).

The code under this package is vendored from the reference implementation
(https://github.com/amazon-science/relaxed-adaptive-projection/) with some corrections: imports
are now relative and the few edge cases privacyparks suffer from (empty query workloads, tables
with a single kind of column) protected against. :class:`RAPppModel` is a thin wrapper over RAP++.
"""

from __future__ import annotations

import logging

from typing import Any

import numpy as np
import pandas as pd

from .dataloading.dataset import Dataset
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

#: Default cap on how many of those projections are calculated in a single batch.
DEFAULT_MAX_QUERIES = 2_000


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
    divided between them: proportional to the number of categorical and continuous columns, so a
    table with no continuous column spends nothing on phase two.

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
    """Fit RAP++ on a table and sample rows from the relaxed dataset it optimises.

    RAP++ optimises a fixed-size *relaxed* dataset ``D'`` (continuous columns in [0, 1],
    categorical columns as one-hot features) against noisy answers to two families of queries:
    k-way marginals over the categorical columns, and random halfspace projections over the
    continuous ones. The mechanism optimises for ``num_generated_points``, not the generated
    synthetic samples, so asking for more rows than that resamples with replacement.

    Privacy
    -------
    ``(epsilon, delta)`` is the total budget, converted to zCDP by RAP++'s Proposition 1.3
    conversion. Without ``delta`` the reference implementation's ``1 / n**2`` is used.
    """

    def __init__(
        self,
        epsilon: float = 1.0,
        *,
        k: int = 2,
        seed: int = 0,
        num_generated_points: int = 1000,
        marginal_epochs: int | None = None,
        projection_epochs: int = 50,
        num_random_projections: int = DEFAULT_RANDOM_PROJECTIONS,
        max_number_queries: int = DEFAULT_MAX_QUERIES,
        categorical_columns: list[str] | None = None,
        continuous_columns: list[str] | None = None,
        target_columns: list[str] | None = None,
    ) -> None:
        self.epsilon = epsilon
        self.k = k
        self.seed = seed
        self.num_generated_points = num_generated_points
        self.marginal_epochs = marginal_epochs
        self.projection_epochs = projection_epochs
        self.num_random_projections = num_random_projections
        self.max_number_queries = max_number_queries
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
        if kwargs:
            raise TypeError(f"Unexpected fit arguments: {sorted(kwargs)}")

        categorical, continuous = self.categorical_columns, self.continuous_columns
        if categorical is None or continuous is None:
            categorical, continuous = split_column_types(data)
        targets = list(self.target_columns or [])
        unknown = [name for name in targets if name not in categorical]
        if unknown:
            raise ValueError(f"target_columns must be categorical columns, got {unknown}")
        # Use 'or None' to ensure that RAP++ actually fits continuous columns
        targets = targets or None

        transformer = Transformer(categorical, continuous, bin_size=None, normalize=True)
        transformer.fit(data)
        dataset = transformer.transform(data, target=targets)

        points = max(1, min(self.num_generated_points, len(data)))
        mechanism = RAPpp(
            default_configurations(self.marginal_epochs, self.projection_epochs),
            [
                MarginalQueryClass(K=self.k),
                RandomFeaturesLinearQueryClass(self.num_random_projections, self.max_number_queries),
            ],
            num_generated_points=points,
            name="RAPpp",
        )
        log.info(
            "Fitting RAP++ on %d rows (%d categorical, %d continuous columns) at epsilon=%g, "
            "optimising %d relaxed rows",
            len(data),
            len(categorical),
            len(continuous),
            self.epsilon,
            points,
        )
        mechanism.initialize(dataset, self.seed)
        mechanism.train(epsilon=self.epsilon, seed=self.seed, delta=delta)

        self.run_info = {"delta": mechanism.delta, "cdp_rho": mechanism.rho}
        self._mechanism = mechanism
        self._transformer = transformer
        self._domain = dataset.domain
        return self

    def sample(self, count: int) -> pd.DataFrame:
        """Read ``count`` rows out of the optimised relaxed dataset."""
        if self._mechanism is None or self._transformer is None:
            raise RuntimeError("RAPppModel must be fitted before sampling")

        relaxed = np.asarray(self._mechanism.get_dprime())
        if relaxed is None or relaxed.size == 0:
            raise RuntimeError("RAP++ produced no relaxed dataset to sample from")

        rng = np.random.default_rng(self.seed)
        available = relaxed.shape[0]
        if count != available:
            indices = rng.choice(available, size=count, replace=count > available)
            relaxed = relaxed[indices]

        return self._transformer.inverse_transform(
            self._as_dataset(relaxed, self._transformer, self._domain, rng)
        )

    @staticmethod
    def _as_dataset(
        relaxed: np.ndarray, transformer: Transformer, domain: Any, rng: np.random.Generator
    ) -> Dataset:
        """Collapse the relaxed one-hot encodings of categorical columns back to categories.

        ``inverse_transform`` expects one column per original column: a normalised value for a
        continuous column and a category index for a categorical one. The relaxed dataset instead
        has one column per continuous column and ``size`` columns per categorical one, so the
        categorical encodings are read back by *sampling* each row's block.
        """
        columns: list[np.ndarray] = []
        names: list[str] = []
        offset = 0
        for info in transformer.meta:
            names.append(info["name"])
            if info["type"] == "continuous":
                columns.append(relaxed[:, offset].astype(np.float64).reshape(-1, 1))
                offset += 1
            else:
                size = info["size"]
                block = np.clip(relaxed[:, offset : offset + size].astype(np.float64), 0.0, None)
                totals = block.sum(axis=1, keepdims=True)
                # A degenerate all-zero row falls back to argmax (arbitrary but valid)
                probabilities = np.divide(block, totals, out=np.zeros_like(block), where=totals > 0)
                drawn = (rng.random((block.shape[0], 1)) > probabilities.cumsum(axis=1)).sum(axis=1)
                drawn = np.where(totals.reshape(-1) > 0, drawn, np.argmax(block, axis=1))
                columns.append(np.clip(drawn, 0, size - 1).astype(np.int64).reshape(-1, 1))
                offset += size

        frame = pd.DataFrame(np.hstack(columns), columns=names)
        for info in transformer.meta:
            dtype = np.float64 if info["type"] == "continuous" else np.int64
            frame[info["name"]] = frame[info["name"]].to_numpy(dtype=dtype)

        dataset = Dataset.__new__(Dataset)
        dataset.domain = domain
        dataset.df = frame
        return dataset
