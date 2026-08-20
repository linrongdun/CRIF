import numpy as np


def shuffle_rows(values):
    indices = np.argsort(np.random.uniform(size=values.shape), axis=-1)
    return values[np.arange(values.shape[0])[:, None], indices]
