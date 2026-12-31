"""Brainrot dataset: 64x64 PNGs labelled by (animal, object) pair.

Canonical label order is fixed here so the SAME index mapping is used at train
and generate time. Indices are derived as the sorted unique values, which both
train.csv and generate.csv agree on (verified)."""
import csv
import os
from typing import Dict, List, Tuple

import torch
from PIL import Image
from torch.utils.data import Dataset, WeightedRandomSampler
from torchvision import transforms

ANIMALS: List[str] = ["bird", "capybara", "cat", "crocodile", "dog",
                      "elephant", "fish", "frog", "monkey", "shark"]
OBJECTS: List[str] = ["airplane", "banana", "cactus", "car", "chair",
                      "coffee cup", "drum", "pizza", "sneaker", "toilet"]
ANIMAL2IDX = {a: i for i, a in enumerate(ANIMALS)}
OBJECT2IDX = {o: i for i, o in enumerate(OBJECTS)}
NUM_ANIMALS = len(ANIMALS)
NUM_OBJECTS = len(OBJECTS)


def read_csv(path: str) -> List[dict]:
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


class BrainrotDataset(Dataset):
    def __init__(self, image_dir: str, csv_path: str, augment: bool = True):
        self.image_dir = image_dir
        self.rows = read_csv(csv_path)
        tfm = [transforms.RandomHorizontalFlip(p=0.5)] if augment else []
        tfm += [transforms.ToTensor(),                       # [0,1]
                transforms.Normalize([0.5] * 3, [0.5] * 3)]  # -> [-1,1]
        self.transform = transforms.Compose(tfm)

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, idx: int):
        r = self.rows[idx]
        img = Image.open(os.path.join(self.image_dir, r["id"])).convert("RGB")
        x = self.transform(img)
        a = ANIMAL2IDX[r["animal"]]
        o = OBJECT2IDX[r["object"]]
        return x, a, o

    def pair_balanced_sampler(self) -> WeightedRandomSampler:
        """Weight each sample by 1/count(its pair) so every (animal,object) pair
        is drawn with equal probability -> matches the uniform eval/generate set."""
        counts: Dict[Tuple[int, int], int] = {}
        keys = []
        for r in self.rows:
            k = (ANIMAL2IDX[r["animal"]], OBJECT2IDX[r["object"]])
            counts[k] = counts.get(k, 0) + 1
            keys.append(k)
        weights = torch.tensor([1.0 / counts[k] for k in keys], dtype=torch.double)
        return WeightedRandomSampler(weights, num_samples=len(weights), replacement=True)
