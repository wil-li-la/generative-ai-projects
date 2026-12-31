import logging
import random
from pathlib import Path

import numpy as np
import torch

from src.utils import set_seed, setup_logging


def test_set_seed_makes_python_random_deterministic():
    set_seed(123)
    a = [random.random() for _ in range(5)]
    set_seed(123)
    b = [random.random() for _ in range(5)]
    assert a == b


def test_set_seed_makes_numpy_deterministic():
    set_seed(123)
    a = np.random.rand(5).tolist()
    set_seed(123)
    b = np.random.rand(5).tolist()
    assert a == b


def test_set_seed_makes_torch_deterministic():
    set_seed(123)
    a = torch.rand(5).tolist()
    set_seed(123)
    b = torch.rand(5).tolist()
    assert a == b


def test_setup_logging_writes_to_file(tmp_path: Path):
    log_path = tmp_path / "train.log"
    setup_logging(log_path)
    logging.getLogger("test").info("hello")
    assert log_path.exists()
    assert "hello" in log_path.read_text()
