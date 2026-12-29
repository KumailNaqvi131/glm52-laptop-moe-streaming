"""
Phase 1 benchmark for the GLM-5.2 on RTX 4060 Laptop project.

Measures the three numbers that replace the Phase 0 guesses:
  1. NVMe read speed on expert-sized random reads (12-40 MB), cold and over time (heat)
  2. PCIe host-to-GPU copy speed (pinned and pageable)
  3. RAM copy bandwidth
Plus a hardware inventory. Writes phase1_results.json next to the script.

Runs on native Windows (python) and inside WSL2. Run it in both if you want
the Windows-vs-WSL2 comparison; the JSON records which one it was.

Usage:
  python phase1_bench.py --testfile D:\\glm\\bench.bin --make-testfile 48
      (creates a 48 GB file once; must be bigger than RAM so reads hit the disk)
  python phase1_bench.py --testfile D:\\glm\\bench.bin
      (re-uses it)
  Options: --minutes 10 (sustained read test), --skip-gpu, --skip-sustained

The only thing it writes is the test file you name and phase1_results.json.
Delete the test file afterwards if you like.
"""
import argparse, json, os, platform, random, subprocess, sys, time

MB = 1024 * 1024
GB = 1024 * MB


def sh(cmd):
    try:
        return subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception as e:
        return f"error: {e}"


def inventory():
    inv = {
        "platform": platform.platform(),
        "is_wsl": "microsoft" in platform.release().lower(),
        "python": sys.version.split()[0],
        "cpu": platform.processor(),
        "logical_cpus": os.cpu_count(),
        "nvidia_smi": sh("nvidia-smi --query-gpu=name,memory.total,pcie.link.gen.max,pcie.link.width.max,"
                         "pcie.link.gen.current,pcie.link.width.current,power.limit,driver_version --format=csv"),
    }
    try:
        import psutil
        inv["ram_total_gb"] = round(psutil.virtual_memory().total / GB, 1)
        inv["ram_available_gb"] = round(psutil.virtual_memory().available / GB, 1)
        inv["physical_cores"] = psutil.cpu_count(logical=False)
    except ImportError:
        inv["psutil"] = "not installed (pip install psutil for RAM numbers)"
    if os.name == "nt":
        inv["cpu_name"] = sh('powershell -NoProfile "(Get-CimInstance Win32_Processor).Name"')
        inv["ram_modules"] = sh('powershell -NoProfile "Get-CimInstance Win32_PhysicalMemory | '
                                'Select-Object Capacity,Speed,ConfiguredClockSpeed,SMBIOSMemoryType | Format-Table -HideTableHeaders"')
        inv["disks"] = sh('powershell -NoProfile "Get-PhysicalDisk | Select-Object FriendlyName,MediaType,BusType,Size | '
                          'Format-Table -HideTableHeaders"')
    else:
        inv["cpu_name"] = sh("grep -m1 'model name' /proc/cpuinfo | cut -d: -f2")
        inv["disks"] = sh("lsblk -d -o NAME,MODEL,SIZE,ROTA,TRAN")
    return inv


def make_testfile(path, size_gb):
    chunk = os.urandom(64 * MB)  # random data so no drive-level compression helps
    t0 = time.time()
    with open(path, "wb") as f:
        for i in range(int(size_gb * GB // len(chunk))):
            f.write(chunk)
            if i % 16 == 0:
                print(f"  writing {i * 64 / 1024:.1f} / {size_gb} GB", end="\r")
        f.flush()
        os.fsync(f.fileno())
    dt = time.time() - t0
    print(f"\n  wrote {size_gb} GB in {dt:.0f} s ({size_gb * 1024 / dt:.0f} MB/s)")
    return size_gb * 1024 / dt


def random_reads(path, read_mb, n_reads, seed=0):
    """Random aligned reads of read_mb each. File must be larger than RAM."""
    size = os.path.getsize(path)
    blk = int(read_mb * MB)
    rng = random.Random(seed)
    offsets = [rng.randrange(0, (size - blk) // 4096) * 4096 for _ in range(n_reads)]
    buf = bytearray(blk)
    mv = memoryview(buf)
    fd = os.open(path, os.O_RDONLY | getattr(os, "O_BINARY", 0))
    try:
        t0 = time.perf_counter()
        for off in offsets:
            os.lseek(fd, off, os.SEEK_SET)
            got = 0
            while got < blk:
                n = os.readv(fd, [mv[got:]]) if hasattr(os, "readv") else _read_into(fd, mv[got:])
                if n <= 0:
                    break
                got += n
        dt = time.perf_counter() - t0
    finally:
        os.close(fd)
    return n_reads * blk / MB / dt


def _read_into(fd, mv):
    data = os.read(fd, len(mv))
    mv[:len(data)] = data
    return len(data)


def threaded_reads(path, read_mb, n_reads, threads):
    from concurrent.futures import ThreadPoolExecutor
    per = n_reads // threads
    t0 = time.perf_counter()
    with ThreadPoolExecutor(threads) as ex:
        list(ex.map(lambda s: random_reads(path, read_mb, per, seed=s + 1), range(threads)))
    dt = time.perf_counter() - t0
    return per * threads * read_mb / dt


def ram_bandwidth():
    try:
        import numpy as np
    except ImportError:
        return None
    a = np.ones(2 * GB // 8, dtype=np.float64)
    b = np.empty_like(a)
    np.copyto(b, a)
    t0 = time.perf_counter()
    for _ in range(5):
        np.copyto(b, a)
    dt = time.perf_counter() - t0
    return round(5 * 2 * a.nbytes / GB / dt, 1)  # read + write GB/s


def pcie_bandwidth():
    try:
        import torch
    except ImportError:
        return {"error": "torch not installed"}
    if not torch.cuda.is_available():
        return {"error": "CUDA not available"}
    out = {"gpu": torch.cuda.get_device_name(0),
           "vram_gb": round(torch.cuda.get_device_properties(0).total_memory / GB, 2)}
    n = 256 * MB
    dev = torch.empty(n, dtype=torch.uint8, device="cuda")
    for pinned in (True, False):
        host = torch.empty(n, dtype=torch.uint8, pin_memory=pinned)
        dev.copy_(host, non_blocking=pinned); torch.cuda.synchronize()
        t0 = time.perf_counter()
        for _ in range(20):
            dev.copy_(host, non_blocking=pinned)
        torch.cuda.synchronize()
        out["h2d_pinned_gbs" if pinned else "h2d_pageable_gbs"] = round(20 * n / GB / (time.perf_counter() - t0), 2)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--testfile", required=True)
    ap.add_argument("--make-testfile", type=float, default=0, help="GB to create (> RAM size)")
    ap.add_argument("--minutes", type=float, default=10)
    ap.add_argument("--skip-gpu", action="store_true")
    ap.add_argument("--skip-sustained", action="store_true")
    a = ap.parse_args()

    res = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "inventory": inventory()}
    print(json.dumps(res["inventory"], indent=2))

    if a.make_testfile:
        res["seq_write_mbs"] = round(make_testfile(a.testfile, a.make_testfile), 0)
    size_gb = os.path.getsize(a.testfile) / GB
    res["testfile_gb"] = round(size_gb, 1)
    ram = res["inventory"].get("ram_total_gb", 0)
    if ram and size_gb < ram * 1.3:
        print(f"WARNING: test file ({size_gb:.0f} GB) is not much bigger than RAM ({ram} GB); "
              "results may be inflated by the OS cache.")

    print("\nRandom reads (single thread), MB/s:")
    res["random_read_mbs"] = {}
    for mb in (6, 12, 22, 40):  # 2-bit, 3-bit, 4-bit, FP8 expert sizes
        n = max(8, int(4096 / mb))  # ~4 GB per size
        v = round(random_reads(a.testfile, mb, n, seed=mb), 0)
        res["random_read_mbs"][f"{mb}MB"] = v
        print(f"  {mb:>3} MB reads: {v:.0f}")

    print("\n22 MB reads with several threads, MB/s:")
    res["threaded_22MB_mbs"] = {}
    for t in (2, 4, 8):
        v = round(threaded_reads(a.testfile, 22, 192, t), 0)
        res["threaded_22MB_mbs"][str(t)] = v
        print(f"  {t} threads: {v:.0f}")

    res["ram_copy_gbs"] = ram_bandwidth()
    print(f"\nRAM copy bandwidth: {res['ram_copy_gbs']} GB/s")

    if not a.skip_gpu:
        res["pcie"] = pcie_bandwidth()
        print(f"PCIe: {res['pcie']}")

    if not a.skip_sustained:
        print(f"\nSustained 22 MB reads for {a.minutes} min (checks for heat slowdown):")
        series, t_end, i = [], time.time() + a.minutes * 60, 0
        while time.time() < t_end:
            v = threaded_reads(a.testfile, 22, 96, 4)
            series.append([round(time.time() - (t_end - a.minutes * 60)), round(v)])
            print(f"  t={series[-1][0]:>4}s  {v:.0f} MB/s", end="\r")
            i += 1
        res["sustained_22MB_4thr"] = series
        first = sum(v for _, v in series[:3]) / max(1, len(series[:3]))
        last = sum(v for _, v in series[-3:]) / max(1, len(series[-3:]))
        res["sustained_drop_pct"] = round(100 * (1 - last / first), 1)
        print(f"\n  start {first:.0f} MB/s, end {last:.0f} MB/s, drop {res['sustained_drop_pct']}%")

    tag = "wsl" if res["inventory"]["is_wsl"] else "windows"
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), f"phase1_results_{tag}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
