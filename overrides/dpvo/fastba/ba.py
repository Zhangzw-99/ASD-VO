import torch
import cuda_ba
from pathlib import Path

if getattr(cuda_ba, "HUBER_API_VERSION", None) != 1:
    raise RuntimeError("Rebuild this candidate's cuda_ba extension: Huber API version 1 is required")
if getattr(cuda_ba, "RELATIVE_DEPTH_API_VERSION", None) != 1:
    raise RuntimeError("Rebuild this candidate's cuda_ba extension: relative depth API version 1 is required")
if getattr(cuda_ba, "NUMERICAL_GUARD_API_VERSION", None) != 1:
    raise RuntimeError("Rebuild this candidate's cuda_ba extension: numerical guard API version 1 is required")
if Path(cuda_ba.__file__).resolve().parent != Path(__file__).resolve().parents[2]:
    raise RuntimeError("Load cuda_ba from this candidate's source root, not a shared installation")

neighbors = cuda_ba.neighbors
reproject = cuda_ba.reproject

def BA(poses, patches, intrinsics, target, weight, lmbda, ii, jj, kk, t0, t1, M, iterations, eff_impl=False, huber_delta=0.0, relative_depth_beta=0.0):
    return cuda_ba.forward(poses.data, patches, intrinsics, target, weight, lmbda, ii, jj, kk, M, t0, t1, iterations, eff_impl, huber_delta, relative_depth_beta)
