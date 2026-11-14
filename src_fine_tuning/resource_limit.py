import os

os.environ["OMP_NUM_THREADS"] = "20"
os.environ["MKL_NUM_THREADS"] = "20"
os.environ["OPENBLAS_NUM_THREADS"] = "20"
os.environ["NUMEXPR_NUM_THREADS"] = "20"

import psutil


def limit_resources(cpu_percent=85, ram_gb=None, gpu_memory_fraction=None):
    import torch
    total_cores = os.cpu_count()
    limited_cores = max(1, int(total_cores * cpu_percent / 100))
    torch.set_num_threads(limited_cores)
    print(f"CPU thread limit: {limited_cores}/{total_cores} ({cpu_percent}%)")

    if gpu_memory_fraction is not None and torch.cuda.is_available():
        torch.cuda.set_per_process_memory_fraction(gpu_memory_fraction, device=0)
        print(f"GPU VRAM limit: {int(gpu_memory_fraction * 100)}%")

    p = psutil.Process(os.getpid())
    try:
        p.nice(psutil.BELOW_NORMAL_PRIORITY_CLASS)
        print("Process priority: BELOW_NORMAL")
    except Exception as e:
        print(f"Priority configuration skipped: {e}")

    if ram_gb is not None and os.name == "nt":
        try:
            import win32job
            import win32api

            job = win32job.CreateJobObject(None, "")
            ext_info = win32job.QueryInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation
            )
            ext_info['BasicLimitInformation']['LimitFlags'] = win32job.JOB_OBJECT_LIMIT_PROCESS_MEMORY
            ext_info['ProcessMemoryLimit'] = int(ram_gb * 1024 * 1024 * 1024)
            win32job.SetInformationJobObject(
                job, win32job.JobObjectExtendedLimitInformation, ext_info
            )
            hProcess = win32api.GetCurrentProcess()
            win32job.AssignProcessToJobObject(job, hProcess)
            print(f"RAM limit: {ram_gb} GB")
        except Exception as e:
            print(f"RAM limit skipped: {e}")