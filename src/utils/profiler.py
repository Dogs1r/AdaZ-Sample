from __future__ import annotations

import time
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Any
import torch
import torch.nn as nn


class NFECounterHook:
    """
    Ground-truth NFE verifier attached via PyTorch forward_pre_hook onto the
    denoising backbone (UNet or MMDiT). Counts actual batch elements passed
    through the model so self-reported NFE can be verified 100% accurately.
    """

    def __init__(self, module: nn.Module) -> None:
        self._module = module
        self._handle = None
        self.actual_nfe: int = 0
        self.num_calls: int = 0

    def _hook(self, _mod: nn.Module, args: tuple, kwargs: dict) -> None:
        tensor = None
        if args and isinstance(args[0], torch.Tensor):
            tensor = args[0]
        else:
            for key in ("hidden_states", "sample", "x"):
                val = kwargs.get(key)
                if isinstance(val, torch.Tensor):
                    tensor = val
                    break
        if tensor is not None and tensor.ndim >= 1:
            self.actual_nfe += int(tensor.shape[0])
        else:
            self.actual_nfe += 1
        self.num_calls += 1

    def __enter__(self) -> "NFECounterHook":
        self.actual_nfe = 0
        self.num_calls = 0
        self._handle = self._module.register_forward_pre_hook(self._hook, with_kwargs=True)
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self._handle is not None:
            self._handle.remove()
            self._handle = None


class DenoiseProfiler:
    """
    Measures pure denoising loop wall-clock latency (ms) and peak GPU memory (GB),
    using CUDA Events when running on GPU and time.perf_counter on CPU.
    """

    def __init__(self, device: torch.device | str) -> None:
        self.device = torch.device(device)
        self.is_cuda = self.device.type == "cuda" and torch.cuda.is_available()
        self.latency_ms: float = 0.0
        self.peak_vram_gb: float = 0.0
        self._start_event = None
        self._end_event = None
        self._start_cpu: float = 0.0

    def __enter__(self) -> "DenoiseProfiler":
        if self.is_cuda:
            torch.cuda.synchronize(self.device)
            torch.cuda.reset_peak_memory_stats(self.device)
            self._start_event = torch.cuda.Event(enable_timing=True)
            self._end_event = torch.cuda.Event(enable_timing=True)
            self._start_event.record()
        else:
            self._start_cpu = time.perf_counter()
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        if self.is_cuda:
            self._end_event.record()
            torch.cuda.synchronize(self.device)
            self.latency_ms = float(self._start_event.elapsed_time(self._end_event))
            self.peak_vram_gb = float(
                torch.cuda.max_memory_allocated(self.device) / (1024 ** 3)
            )
        else:
            self.latency_ms = float((time.perf_counter() - self._start_cpu) * 1000.0)
            self.peak_vram_gb = 0.0


@dataclass
class SamplingTelemetry:
    prompt_id: str = ""
    prompt: str = ""
    category: str = ""
    method: str = ""
    model_id: str = ""
    seed: int = 0
    num_steps: int = 0
    total_nfe: int = 0
    hook_verified_nfe: Optional[int] = None
    denoise_latency_ms: float = 0.0
    peak_vram_gb: float = 0.0
    nfe_breakdown: Dict[str, int] = field(
        default_factory=lambda: {
            "dual_steps": 0,
            "single_steps": 0,
            "skipped_steps": 0,
            "exact_reflections": 0,
            "z2_surrogate_steps": 0,
        }
    )
    curvature_trace: List[Optional[float]] = field(default_factory=list)
    smoothness_trace: List[Optional[float]] = field(default_factory=list)
    energy_trace: List[Optional[float]] = field(default_factory=list)
    step_actions: List[str] = field(default_factory=list)
    extra: Dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)
