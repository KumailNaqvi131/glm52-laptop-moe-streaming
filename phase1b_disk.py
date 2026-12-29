"""
Phase 1b: true NVMe read speed, with the OS file cache bypassed.

Why: in Phase 1 the 4-thread sustained reads averaged 6.06 GB/s on a PCIe 3.0 x4
drive, above what the link can carry (~3.9 GB/s). Windows was serving part of each
read from its file cache (the tail of the freshly written test file stayed cached).
This script opens files unbuffered (Windows FILE_FLAG_NO_BUFFERING, Linux O_DIRECT),
so every byte comes from the drive. Each thread has its own handle and buffer, and
the reads run outside the Python lock, so threads really run in parallel.

What it measures:
  1. each drive alone: 12 / 22 / 40 MB random reads at 1, 2, 4, 8, 16 threads
  2. both drives at once (the two-tier idea): N threads on each file together
  3. optional sustained read per drive (heat check)

Usage (glm-env, from D:\\glm_5.2):
  # one-time: a 16 GB test file on C: (the KIOXIA). The D: file from Phase 1 is reused.
  python phase1b_disk.py --make C:\\glm_bench\\bench_c.bin 16
  # the measurement
  python phase1b_disk.py --file D=D:\\glm_5.2\\bench.bin --file C=C:\\glm_bench\\bench_c.bin
  Options: --sustain-min 5   --sizes 12,22,40   --threads 1,2,4,8,16

Reads only, except --make, which writes the one file you name.
Writes phase1b_results.json next to this script.
"""
import argparse, json, os, random, sys, threading, time

MB = 1024 * 1024
ALIGN = 4096
IS_WIN = os.name == "nt"

if IS_WIN:
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    GENERIC_READ, FILE_SHARE_READ, OPEN_EXISTING = 0x80000000, 0x1, 3
    FILE_FLAG_NO_BUFFERING = 0x20000000
    MEM_COMMIT_RESERVE, MEM_RELEASE, PAGE_READWRITE = 0x3000, 0x8000, 0x04
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                             ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong,
                                     ctypes.POINTER(ctypes.c_longlong), wintypes.DWORD]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    k32.VirtualFree.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD]
    k32.CloseHandle.argtypes = [wintypes.HANDLE]
    INVALID = ctypes.c_void_p(-1).value

    class Reader:
        def __init__(self, path, blk):
            self.h = k32.CreateFileW(path, GENERIC_READ, FILE_SHARE_READ, None, OPEN_EXISTING,
                                     FILE_FLAG_NO_BUFFERING, None)
            if self.h in (None, INVALID):
                raise OSError(ctypes.get_last_error(), f"CreateFileW failed for {path}")
            self.blk = blk
            self.buf = k32.VirtualAlloc(None, blk, MEM_COMMIT_RESERVE, PAGE_READWRITE)  # page aligned
            self.got = wintypes.DWORD(0)

        def read(self, off):
            k32.SetFilePointerEx(self.h, off, None, 0)
            if not k32.ReadFile(self.h, self.buf, self.blk, ctypes.byref(self.got), None):
                raise OSError(ctypes.get_last_error(), "ReadFile failed")
            return self.got.value

        def close(self):
            k32.VirtualFree(self.buf, 0, MEM_RELEASE)
            k32.CloseHandle(self.h)
else:
    import mmap

    class Reader:
        def __init__(self, path, blk):
            flags = os.O_RDONLY | getattr(os, "O_DIRECT", 0)
            self.direct = bool(getattr(os, "O_DIRECT", 0))
            try:
                self.fd = os.open(path, flags)
            except OSError:  # file system without O_DIRECT (e.g. tmpfs, 9p): fall back, flagged
                self.fd, self.direct = os.open(path, os.O_RDONLY), False
            self.blk = blk
            self.buf = mmap.mmap(-1, blk)  # page aligned

        def read(self, off):
            return os.preadv(self.fd, [self.buf], off)

        def close(self):
            os.close(self.fd)
            self.buf.close()


def offsets(size, blk, n, seed):
    rng = random.Random(seed)
    top = (size - blk) // ALIGN
    return [rng.randrange(0, top) * ALIGN for _ in range(n)]


def run(jobs, seconds=None, total_bytes=None):
    """jobs: list of (path, blk_bytes, n_threads). All threads start together.
    Stops after total_bytes per job or after `seconds`. Returns MB/s per job and total."""
    threads, counts, errors = [], {}, []
    start = threading.Barrier(sum(t for _, _, t in jobs) + 1)
    stop_at = [None]

    def worker(key, path, blk, per_thread_reads, seed):
        try:
            r = Reader(path, blk)
        except Exception as e:
            errors.append(str(e)); start.wait(); return
        size = os.path.getsize(path)
        offs = offsets(size, blk, per_thread_reads or 10**6, seed)
        start.wait()
        done = 0
        try:
            for off in offs:
                if stop_at[0] and time.perf_counter() > stop_at[0]:
                    break
                if per_thread_reads and done >= per_thread_reads:
                    break
                r.read(off)
                done += 1
        except Exception as e:
            errors.append(str(e))
        finally:
            r.close()
        counts[key] = counts.get(key, 0) + done * blk

    for j, (path, blk, nthr) in enumerate(jobs):
        per = None if seconds else max(1, total_bytes // blk // nthr)
        for t in range(nthr):
            th = threading.Thread(target=worker, args=(j, path, blk, per, j * 1000 + t + int(time.time())))
            th.start(); threads.append(th)
    start.wait()
    t0 = time.perf_counter()
    if seconds:
        stop_at[0] = t0 + seconds
    for th in threads:
        th.join()
    dt = time.perf_counter() - t0
    if errors:
        raise RuntimeError(errors[0])
    per_job = [round(counts.get(j, 0) / MB / dt) for j in range(len(jobs))]
    return per_job, sum(per_job)


def make(path, gb):
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    chunk = os.urandom(64 * MB)
    with open(path, "wb") as f:
        for i in range(int(gb * 1024 // 64)):
            f.write(chunk)
            print(f"  {i * 64 / 1024:.1f} / {gb} GB", end="\r")
        f.flush(); os.fsync(f.fileno())
    print(f"\nCreated {path} ({gb} GB)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--make", nargs=2, metavar=("PATH", "GB"))
    ap.add_argument("--file", action="append", default=[], help="LABEL=PATH, e.g. D=D:\\glm_5.2\\bench.bin")
    ap.add_argument("--sizes", default="12,22,40")
    ap.add_argument("--threads", default="1,2,4,8,16")
    ap.add_argument("--gb-per-test", type=float, default=3.0)
    ap.add_argument("--sustain-min", type=float, default=0)
    a = ap.parse_args()

    if a.make:
        make(a.make[0], float(a.make[1]))
        if not a.file:
            return

    files = dict(f.split("=", 1) for f in a.file)
    sizes = [int(s) for s in a.sizes.split(",")]
    thr = [int(t) for t in a.threads.split(",")]
    tb = int(a.gb_per_test * 1024 * MB)
    res = {"when": time.strftime("%Y-%m-%d %H:%M:%S"), "platform": sys.platform,
           "unbuffered": True, "files": {k: {"path": v, "gb": round(os.path.getsize(v) / 2**30, 1)}
                                         for k, v in files.items()},
           "single": {}, "both": {}, "sustained": {}}
    if not IS_WIN:
        r = Reader(next(iter(files.values())), ALIGN); res["unbuffered"] = r.direct; r.close()
        if not res["unbuffered"]:
            print("WARNING: O_DIRECT not supported here; numbers may include the page cache.")

    for label, path in files.items():
        print(f"\n[{label}] {path}  (MB/s, cache bypassed)")
        print("  size  " + "".join(f"{t:>8} thr" for t in thr))
        res["single"][label] = {}
        for mb in sizes:
            row = {}
            for t in thr:
                row[str(t)] = run([(path, mb * MB, t)], total_bytes=tb)[1]
            res["single"][label][f"{mb}MB"] = row
            print(f"  {mb:>3} MB" + "".join(f"{row[str(t)]:>12}" for t in thr))

    if len(files) == 2:
        (la, pa), (lb, pb) = files.items()
        print(f"\nBoth drives at once, 22 MB reads (MB/s: {la} + {lb} = total)")
        for t in [x for x in thr if x >= 2]:
            (va, vb), tot = run([(pa, 22 * MB, t), (pb, 22 * MB, t)], total_bytes=tb)
            res["both"][f"{t}+{t}"] = {la: va, lb: vb, "total": tot}
            print(f"  {t:>2} + {t:<2} threads: {va:>6} + {vb:>6} = {tot:>6}")

    if a.sustain_min:
        for label, path in files.items():
            print(f"\n[{label}] sustained 22 MB x 8 threads for {a.sustain_min} min")
            series, t_end = [], time.time() + a.sustain_min * 60
            t_start = time.time()
            while time.time() < t_end:
                v = run([(path, 22 * MB, 8)], seconds=10)[1]
                series.append([round(time.time() - t_start), v])
                print(f"  t={series[-1][0]:>4}s  {v} MB/s", end="\r")
            first = sum(v for _, v in series[:3]) / len(series[:3])
            last = sum(v for _, v in series[-3:]) / len(series[-3:])
            res["sustained"][label] = {"series": series, "start": round(first), "end": round(last),
                                       "drop_pct": round(100 * (1 - last / first), 1)}
            print(f"\n  start {first:.0f}, end {last:.0f} MB/s, drop {res['sustained'][label]['drop_pct']}%")

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "phase1b_results.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
