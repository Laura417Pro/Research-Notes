import os

import h5py
import numpy as np
from torch.utils.data import Dataset

from dataset.utils import rotate_point_cloud_and_gt


class PairedPatches(Dataset):
    def __init__(self, args, validation=False):
        self.path = args.h5_file_path
        self.seed = args.seed
        self.sparse_count = args.num_points
        self.dense_count = self.sparse_count * args.up_rate
        self.validation = validation
        self.key = f'poisson_{self.dense_count}'
        with h5py.File(self.path, 'r') as handle:
            size, count, channels = handle[self.key].shape
        if count != self.dense_count or channels != 3 or size < 2:
            raise ValueError(f'Unexpected training data shape for {self.path}: {(size, count, channels)}')
        heldout = min(128, max(1, size // 100))
        train_size = size - heldout
        self.start = train_size if validation else 0
        self.length = heldout if validation else train_size
        limit = args.val_limit if validation else args.sample_limit
        if limit is not None:
            self.length = min(self.length, limit)
        self.handle = None
        self.pid = None

    def __len__(self):
        return self.length

    def __getitem__(self, index):
        if self.pid != os.getpid():
            if self.handle is not None:
                self.handle.close()
            self.handle = h5py.File(self.path, 'r')
            self.pid = os.getpid()
        dense = self.handle[self.key][self.start + index].astype(np.float32)
        random = np.random.default_rng(self.seed + index) if self.validation else np.random
        sparse = dense[random.choice(self.dense_count, self.sparse_count, replace=False)]
        center = sparse.mean(axis=0)
        radius = np.linalg.norm(sparse - center, axis=1).max()
        if not np.isfinite(radius) or radius <= 0:
            raise ValueError(f'Degenerate patch {self.start + index} in {self.path}')
        sparse, dense = (sparse - center) / radius, (dense - center) / radius
        if not self.validation:
            sparse, dense = rotate_point_cloud_and_gt(sparse, dense)
            shift = np.random.uniform(-0.1, 0.1, size=3)
            sparse, dense = sparse + shift, dense + shift
        return sparse.astype(np.float32), dense.astype(np.float32)


class PUDataset_self(PairedPatches):
    pass


class PUDataset_test(PairedPatches):
    def __init__(self, args):
        super().__init__(args, validation=True)


PUDataset = PUDataset_self
