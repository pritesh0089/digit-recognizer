from dataclasses import dataclass
from typing import Optional, Callable
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

@dataclass
class MeanStd:
    mean: float
    std: float

class DigitsCsvDataset(Dataset):
    """Train/Val dataset: first column is label, remaining 784 are pixels."""
    def __init__(self, csv_path: str, indices, mean_std: Optional[MeanStd], header='infer', dtype='float32', transform: Optional[Callable]=None):
        self.header = None if header == 'none' else 'infer'
        df = pd.read_csv(csv_path, header=self.header)
        if df.shape[1] != 785:
            raise ValueError(f"Expected 785 columns; got {df.shape[1]}")
        self.labels = df.iloc[:, 0].astype('int64').values
        self.pixels = df.iloc[:, 1:].astype('float32').values
        self.indices = np.asarray(indices)
        self.mean_std = mean_std
        self.dtype = dtype
        self.transform = transform

    def __len__(self): return len(self.indices)

    def __getitem__(self, idx):
        ridx = self.indices[idx]
        y = int(self.labels[ridx])
        x = self.pixels[ridx].reshape(1,28,28) / 255.0
        x = torch.from_numpy(x.astype(self.dtype))
        if self.transform is not None:
            x = self.transform(x)
        if self.mean_std is not None:
            x = (x - self.mean_std.mean) / (self.mean_std.std + 1e-8)
        return x, torch.tensor(y, dtype=torch.long)

class TestCsvDataset(Dataset):
    """Test dataset: 784 pixel columns (no label)."""
    def __init__(self, csv_path: str, mean_std: MeanStd, header='infer', dtype='float32'):
        self.header = None if header == 'none' else 'infer'
        df = pd.read_csv(csv_path, header=self.header)
        if df.shape[1] == 785:
            pixels = df.iloc[:, 1:]
        elif df.shape[1] == 784:
            pixels = df
        else:
            raise ValueError(f"Expected 784 or 785 columns; got {df.shape[1]}")
        self.pixels = pixels.astype('float32').values
        self.mean_std = mean_std
        self.dtype = dtype

    def __len__(self): return self.pixels.shape[0]

    def __getitem__(self, idx):
        x = self.pixels[idx].reshape(1,28,28) / 255.0
        import torch
        x = torch.from_numpy(x.astype(self.dtype))
        x = (x - self.mean_std.mean) / (self.mean_std.std + 1e-8)
        return x

def compute_mean_std(csv_path: str, train_indices, header: str = 'infer') -> MeanStd:
    hdr = None if header == 'none' else 'infer'
    df = pd.read_csv(csv_path, header=hdr)
    pixels = df.iloc[train_indices, 1:].astype('float32').values  # only train
    pixels = pixels / 255.0
    mean = float(pixels.mean())
    std  = float(pixels.std())
    return MeanStd(mean=mean, std=std)
