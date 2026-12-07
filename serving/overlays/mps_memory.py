# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""Make SGLang-Omni's per-stage GPU memory accounting see processes running under NVIDIA MPS.

Under MPS, NVML's ComputeRunningProcesses list is empty for client processes, so the per-stage budget
check would read 0 bytes. Rewrite the one call to the MPS variant at runtime (source-level patch of the
installed sglang_omni.utils.gpu_memory function; the package on disk is not modified).
Environment: TWELVE_MPS_PIPE must equal CUDA_MPS_PIPE_DIRECTORY (default /run/twelve-mps).
"""
def install():
    import inspect, os
    from sglang_omni.utils import gpu_memory
    assert os.environ.get('CUDA_MPS_PIPE_DIRECTORY') == os.environ.get('TWELVE_MPS_PIPE', '/run/twelve-mps')
    source = inspect.getsource(gpu_memory.get_process_gpu_memory_bytes)
    needle = 'pynvml.nvmlDeviceGetComputeRunningProcesses(handle)'
    assert source.count(needle) == 1
    source = source.replace(needle, 'pynvml.nvmlDeviceGetMPSComputeRunningProcesses(handle)')
    exec(compile(source, 'mps_memory.py', 'exec'), gpu_memory.__dict__)
