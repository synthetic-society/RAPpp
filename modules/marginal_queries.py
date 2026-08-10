import itertools

import jax.numpy as jnp
import numpy as np

from jax import vmap

from ..dataloading.domain import Domain
from .base_statistics import BaseQueryClass, Statistics


class MarginalQueryClass(BaseQueryClass):
    def __init__(self, K, conditional=True, max_number_rows=5000):
        super().__init__()
        self.K = K
        self.conditional = conditional
        self.max_number_rows = max_number_rows

    def get_statistics(self, domain: Domain, seed=0) -> Statistics:
        temp = MarginalStatistics(
            domain,
            self.K,
            conditional=self.conditional,
            seed=seed,
            max_number_rows=self.max_number_rows,
        )
        temp.max_number_rows = self.max_number_rows
        return temp


class MarginalStatistics(Statistics):
    def __init__(self, domain, k, conditional=True, seed=0, max_number_rows=5000):
        super().__init__()
        cols = domain.get_cat_cols()
        num_cols = domain.get_cont_cols()

        print(f"num_cols={num_cols}")
        self.domain = domain
        # Ensure K >= 1 for meaningful marginals
        self.K = max(1, min(k, len(cols)))
        self.max_number_rows = max_number_rows

        feature_indices_map = self.domain.get_feature_indices_map()
        queries = []

        max_size = 0
        targets = domain.targets
        print(f"targets={targets}")

        # Handle case when there are no target columns
        if conditional and (targets is None or len(targets) == 0):
            # Use unconditional marginals - combine all cols
            workload = list(itertools.combinations(cols, self.K))
            conditional = False  # Switch to unconditional mode
            K_temp = self.K
        elif conditional:
            features = [feat for feat in cols if feat not in targets]
            workload = list(itertools.combinations(features, self.K))

            new_workload = []
            for wk in workload:
                for tar in targets:
                    new_workload.append(wk + (tar,))
            workload = new_workload
            K_temp = self.K + 1
        else:
            workload = list(itertools.combinations(cols, self.K))
            K_temp = self.K

        print(f"workload size = {len(workload)}")

        # Handle case when workload is empty (e.g., K > number of columns)
        if len(workload) == 0:
            # Create a single dummy query to avoid empty array issues
            # Use a single column if available
            if cols:
                single_col = cols[0]
                workload = [(single_col,)]
                K_temp = 1
                print(f"workload empty - using fallback K=1 with column {single_col}")
            else:
                # No columns at all - create minimal empty structure
                workload = []
                K_temp = 1
                max_size = 0
                self.marginal_size = np.array([])
                self.queries = jnp.zeros((1, K_temp, max_size), dtype=int)
                self.mask_matrix = jnp.zeros((1, max_size), dtype=int)
                self.workload = []
                print("no columns available - empty structure created")
                return

        self.marginal_size = []
        for marginal in workload:
            positions = []
            for col in marginal:
                positions.append(feature_indices_map[col])
            indices = []
            for tup in itertools.product(*positions):
                indices.append(tup)
            # K-way Index vector
            # For each marginal dimension k, extract the k-th position for each index value
            idx = []
            for k in range(K_temp):
                idx.append(jnp.array([q[k] for q in indices]))
            idx = jnp.array(idx)
            # Ensure 2D (can be 1D if only 1 value in indices)
            if len(idx.shape) == 1:
                idx = idx.reshape(1, -1)
            # Handle edge case where idx might be empty (no values for this marginal)
            if idx.shape[0] == 0:
                idx = jnp.zeros((K_temp, 1), dtype=int)
            # marginal_size tracks the number of unique values in this marginal (columns of idx)
            self.marginal_size.append(idx.shape[1])
            max_size = max(max_size, idx.shape[1])
            queries.append(idx)
        print(f"marginal max_size = {max_size}")
        self.marginal_size = np.array(self.marginal_size)

        if queries:
            # Ensure K_temp >= 1 and padding is non-negative
            K_temp = max(1, K_temp)
            max_size = max(1, max_size)

            # Ensure proper shapes for mask_matrix - all must be (max_size,)
            padded_mask_matrix = []
            for query_idx in queries:
                # Truncate or pad to exactly max_size
                if query_idx.shape[1] >= max_size:
                    mask = jnp.ones((max_size,), dtype=int)
                else:
                    padding_size = max_size - query_idx.shape[1]
                    mask = jnp.concatenate([
                        jnp.ones((query_idx.shape[1],), dtype=int),
                        jnp.zeros((padding_size,), dtype=int),
                    ])
                padded_mask_matrix.append(mask)
            self.mask_matrix = jnp.array(padded_mask_matrix).astype(int)
            self.mask_matrix = jnp.vstack([self.mask_matrix, jnp.zeros((1, max_size), dtype=int)])

            # Ensure proper shapes for queries - all must be (K_temp, max_size)
            padded_queries = []
            for query_idx in queries:
                # Truncate or pad to exactly (K_temp, max_size)
                if query_idx.shape[1] >= max_size:
                    padded_queries.append(query_idx[:, :max_size])
                else:
                    padding_size = max_size - query_idx.shape[1]
                    padding = -jnp.ones((K_temp, padding_size), dtype=int)
                    padded_queries.append(jnp.hstack([query_idx, padding]))
            queries = jnp.array(padded_queries).astype(int)

            extra_zeroes = -jnp.ones((1, K_temp, max_size), dtype=int)
            self.queries = jnp.vstack([queries, extra_zeroes])
        else:
            # No queries possible - create empty structure
            self.mask_matrix = jnp.zeros((1, max_size), dtype=int)
            self.queries = jnp.zeros((1, K_temp, max_size), dtype=int)
        self.workload = workload
        print(f"self.queries.shape={self.queries.shape}")

    def compute_stat(self, D_zeroes, query_index):
        sub_marginal_queries = self.queries[query_index]
        D_temp = D_zeroes[:, sub_marginal_queries]
        answers = D_temp.prod(axis=1)
        stats = answers.sum(axis=0)
        return stats

    def get_num_queries(self):
        return self.queries.shape[0] - 1

    def get_exact_statistics_fn(self, queries_size):
        compute_stats_vmap = vmap(self.compute_stat, in_axes=(None, 0))

        def compute_statistics_fn(queries_idx: jnp.ndarray, D):
            queries_idx = queries_idx.reshape(-1).astype(int)
            # Queries index is padded with -1 at the end.
            assert queries_idx.shape[0] == queries_size, f"{queries_idx.shape} and {queries_size}"
            D_zeroes = jnp.hstack([D, jnp.zeros((D.shape[0], 1))])  # add a column of zeros
            D_zeroes = jnp.asarray(D_zeroes)
            rows = D_zeroes.shape[0]

            num_D_split = max(2, int(rows / self.max_number_rows + 0.5))
            D_splits = jnp.array_split(D_zeroes, num_D_split)
            stats = jnp.array([compute_stats_vmap(D_sub, queries_idx) for D_sub in D_splits]).sum(axis=0)
            stats_normed = stats / D.shape[0]

            return stats_normed

        return compute_statistics_fn

    def get_differentiable_statistics_fn(self, queries_size):
        stat_fn = self.get_exact_statistics_fn(queries_size=queries_size)

        def compute_statistics_fn(queries_idx: jnp.ndarray, D, sigmoid_param):
            return stat_fn(queries_idx, D)

        return compute_statistics_fn
