"""Run as `python -m app.gpu_check` before a GPU worker starts. Without it, a
container started without the NVIDIA runtime would announce itself as a GPU
worker and then fail every job."""

import sys


def gpu_problem() -> str | None:
    try:
        import torch
    except ImportError:
        return "torch is not installed in this image"
    if not torch.cuda.is_available():
        return (
            "CUDA is not available. Install or update the NVIDIA driver and the NVIDIA Container "
            "Toolkit on the host, and start the container with GPU access (--gpus all)."
        )
    return None


if __name__ == "__main__":
    problem = gpu_problem()
    if problem:
        sys.exit(f"GPU worker refused to start: {problem}")
