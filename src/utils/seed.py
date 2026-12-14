from __future__ import annotations

import os
import random
import numpy as np
import torch


def set_deterministic_seed(seed: int) -> None:
    """Set Python, NumPy, and PyTorch RNG seeds for reproducible experiments."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)


def make_generator(seed: int, device: torch.device | str) -> torch.Generator:
    """Create a deterministic torch.Generator on the target device."""
    dev_str = str(device)
    if dev_str.startswith("cuda") and torch.cuda.is_available():
        gen = torch.Generator(device=dev_str)
    else:
        gen = torch.Generator(device="cpu")
    gen.manual_seed(int(seed))
    return gen
