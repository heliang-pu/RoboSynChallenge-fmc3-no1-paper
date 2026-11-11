"""Episode filtering and phase oversampling via a sample-index mapping.

Some tasks put the decisive motion in a tiny fraction of each episode. In
sample_loading the final press-down is 15 of 372 frames (4%), and ~18% of the
episodes release the gripper while the tube is still ~9cm above the rack, which
actively teaches the policy to let go early. Training on the raw frame
distribution therefore gives the press-down almost no signal.

This module applies both corrections without touching the dataset on disk: an
offline pass writes a list of global frame indices (dropped episodes excluded,
decisive-phase frames repeated), and `maybe_wrap` remaps the torch dataset
through it.

Enable by pointing OPENPI_SAMPLE_INDICES at the .npy produced by that pass.
"""

import logging
import os

import numpy as np
from torch.utils.data import Dataset

logger = logging.getLogger(__name__)

ENV_VAR = "OPENPI_SAMPLE_INDICES"


class IndexRemappedDataset(Dataset):
    """Presents `base` through an explicit index list.

    Indices may repeat: that is how a phase gets oversampled. The wrapper is
    transparent otherwise, so it composes with the transform stack and with
    delta_timestamps action chunking.
    """

    def __init__(self, base: Dataset, indices: np.ndarray):
        base_len = len(base)
        indices = np.asarray(indices, dtype=np.int64).reshape(-1)
        if indices.size == 0:
            raise ValueError("Sample index list is empty.")
        out_of_range = (indices < 0) | (indices >= base_len)
        if out_of_range.any():
            raise ValueError(
                f"{int(out_of_range.sum())} sample indices fall outside the dataset "
                f"(len={base_len}, max index={int(indices.max())}). The index file was "
                "almost certainly built against a different dataset revision."
            )
        self._base = base
        self._indices = indices

    def __len__(self) -> int:
        return int(self._indices.size)

    def __getitem__(self, index):
        return self._base[int(self._indices[index])]

    @property
    def base(self) -> Dataset:
        return self._base


def maybe_wrap(dataset: Dataset) -> Dataset:
    """Wrap `dataset` when OPENPI_SAMPLE_INDICES names an index file."""
    path = os.environ.get(ENV_VAR)
    if not path:
        return dataset
    indices = np.load(path)
    wrapped = IndexRemappedDataset(dataset, indices)
    unique = int(np.unique(indices).size)
    logger.info(
        "Sample remapping active from %s: %d samples per epoch drawn from %d distinct "
        "frames (%.1fx repetition), base dataset has %d frames.",
        path,
        len(wrapped),
        unique,
        len(wrapped) / max(unique, 1),
        len(dataset),
    )
    return wrapped
