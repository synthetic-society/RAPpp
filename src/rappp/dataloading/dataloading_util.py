"""Relaxed-to-hard conversion, copied from upstream dataloading/dataloading_util.py (acfa716)."""

import jax
import numpy as np
import pandas as pd
from jax import jit
from jax import numpy as jnp
from jax import random
from jax import vmap

from .dataset import Dataset
from .domain import Domain


def get_upsample_fn(oversample):
    def get_upsample_row(key, prob):
        cat_size = prob.shape[0]  # number of categories. 1 if continuous

        if cat_size > 1:
            categorical_labels = jnp.arange(prob.shape[0])
            categories_sizes = (oversample * prob.squeeze() + 0.5).astype(
                int
            )  # round to nearest integer
            idx_permuted = random.permutation(key, jnp.arange(prob.shape[0]))
            categorical_labels = categorical_labels[idx_permuted]
            categories_sizes = categories_sizes[idx_permuted]
            all_labels = jnp.repeat(
                categorical_labels, categories_sizes, total_repeat_length=oversample
            )
            all_labels = random.permutation(key, all_labels)
            return all_labels.astype(int)
        else:
            temp = prob[0] * jnp.ones(oversample).astype(float)
            return temp

    return get_upsample_row


def get_upsampled_dataset_from_relaxed(D, domain: Domain, oversample=1, seed=0):
    feats_idx = domain.get_feats_idx()
    n, d = D.shape
    key = jax.random.PRNGKey(seed)
    key_cols = jax.random.split(key, len(feats_idx))

    all_columns = []
    for i, (feat, key_col) in enumerate(zip(feats_idx, key_cols)):
        get_upsample_row = get_upsample_fn(oversample)
        get_upsample_row_vmap = jit(vmap(get_upsample_row))
        sub_keys = jax.random.split(key_col, n)
        col = get_upsample_row_vmap(sub_keys, D[:, feat]).reshape(-1, 1)
        all_columns.append(col)

    new_D = np.hstack(all_columns)
    df = pd.DataFrame(data=new_D, columns=list(domain.attrs))
    dataset = Dataset(df, domain=domain)
    return dataset
