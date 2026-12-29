"""
Stage C, step 2: how fast can real GLM-5.2 experts be read from the GGUF files?

Uses layout/<model>/experts.csv from inspect_gguf.py. Simulates a token's expert reads
layer by layer (8 random experts per MoE layer, no cache), with the OS file cache
bypassed (Windows FILE_FLAG_NO_BUFFERING / Linux O_DIRECT), and compares two patterns:

  gguf    as stored: 3 reads per expert (gate, up, down are separate tensors), ~4-8 MB each
  contig  one read per expert of the same total size, as a repacked file would allow
          (reads the same file regions, so it measures the I/O pattern, not real expert data)

For each pattern and thread count it reports useful GB/s and seconds per token of expert reads.
Reads only. Writes bench/expert_read_<model>.json next to this script.

Usage (glm-env, from D:\\glm_5.2):
  python expert_read_bench.py --model-dir D:\\models\\GLM-5.2-GGUF\\UD-IQ2_M
  options: --tokens 6  --threads 4,8,16,32  --patterns gguf,contig
"""
import argparse, csv, json, os, random, sys, threading, time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

SECTOR = 4096
IS_WIN = os.name == "nt"

if IS_WIN:
    import ctypes
    from ctypes import wintypes
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.CreateFileW.restype = wintypes.HANDLE
    k32.CreateFileW.argtypes = [wintypes.LPCWSTR, wintypes.DWORD, wintypes.DWORD, ctypes.c_void_p,
                                wintypes.DWORD, wintypes.DWORD, wintypes.HANDLE]
    k32.ReadFile.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                             ctypes.POINTER(wintypes.DWORD), ctypes.c_void_p]
    k32.SetFilePointerEx.argtypes = [wintypes.HANDLE, ctypes.c_longlong, ctypes.c_void_p, wintypes.DWORD]
    k32.VirtualAlloc.restype = ctypes.c_void_p
    k32.VirtualAlloc.argtypes = [ctypes.c_void_p, ctypes.c_size_t, wintypes.DWORD, wintypes.DWORD]
    INVALID = ctypes.c_void_p(-1).value

    class Handle:
        def __init__(self, path, bufsize):
            self.h = k32.CreateFileW(path, 0x80000000, 0x1, None, 3, 0x20000000, None)  # read, no buffering
            if self.h in (None, INVALID):
                raise OSError(ctypes.get_last_error(), f"cannot open {path}")
            self.buf = k32.VirtualAlloc(None, bufsize, 0x3000, 0x04)
            self.got = wintypes.DWORD(0)

        def read(self, off, n):
            k32.SetFilePointerEx(self.h, off, None, 0)
            if not k32.ReadFile(self.h, self.buf, n, ctypes.byref(self.got), None):
                raise OSError(ctypes.get_last_error(), "ReadFile failed")
            return self.got.value
else:
    import mmap

    class Handle:
        def __init__(self, path, bufsize):
            try:
                self.fd = os.open(path, os.O_RDONLY | getattr(os, "O_DIRECT", 0))
            except OSError:
                self.fd = os.open(path, os.O_RDONLY)
            self.buf = mmap.mmap(-1, bufsize)

        def read(self, off, n):
            return os.preadv(self.fd, [memoryview(self.buf)[:n]], off)


def aligned(off, n):
    start = off // SECTOR * SECTOR
    end = (off + n + SECTOR - 1) // SECTOR * SECTOR
    return start, end - start


def load_layout(csv_path):
    layers = defaultdict(dict)
    with open(csv_path) as f:
        for r in csv.DictReader(f):
            layers[int(r["layer"])][r["proj"]] = {
                "file": r["file"], "off0": int(r["expert0_offset"]),
                "bpe": int(r["bytes_per_expert"]), "n": int(r["n_expert"])}
    return dict(sorted(layers.items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model-dir", required=True)
    ap.add_argument("--layout-dir", help="default: layout/<model folder name> next to this script")
    ap.add_argument("--tokens", type=int, default=6)
    ap.add_argument("--threads", default="4,8,16,32")
    ap.add_argument("--patterns", default="gguf,contig")
    ap.add_argument("--experts", type=int, default=8)
    ap.add_argument("--include-mtp", action="store_true", help="also read the MTP layer's experts")
    a = ap.parse_args()

    here = os.path.dirname(os.path.abspath(__file__))
    name = os.path.basename(a.model_dir.rstrip("\\/"))
    layout = load_layout(os.path.join(a.layout_dir or os.path.join(here, "layout", name), "experts.csv"))
    if not a.include_mtp:
        last = max(layout)
        if len(layout) == 76:      # 75 MoE layers + the MTP layer (blk.78) at the end
            layout.pop(last)
    n_layers = len(layout)
    biggest = max(sum(p["bpe"] for p in L.values()) for L in layout.values()) + 2 * SECTOR
    useful_per_token = sum(sum(p["bpe"] for p in L.values()) for L in layout.values()) * a.experts
    print(f"{name}: {n_layers} MoE layers, {useful_per_token / 1e9:.2f} GB of experts per token "
          f"({a.experts} per layer), file cache bypassed")

    res = {"model": name, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "moe_layers": n_layers,
           "experts_per_layer": a.experts, "useful_gb_per_token": round(useful_per_token / 1e9, 3), "runs": []}
    rng = random.Random(0)
    plans = []                                     # same random experts for every pattern/thread count
    for _ in range(a.tokens):
        plans.append({l: rng.sample(range(next(iter(L.values()))["n"]), a.experts) for l, L in layout.items()})

    for pattern in a.patterns.split(","):
        for nthr in [int(x) for x in a.threads.split(",")]:
            local = threading.local()

            def do_read(job):
                fname, off, n = job
                hs = getattr(local, "hs", None)
                if hs is None:
                    hs = local.hs = {}
                if fname not in hs:
                    hs[fname] = Handle(os.path.join(a.model_dir, fname), biggest)
                s, ln = aligned(off, n)
                hs[fname].read(s, ln)
                return ln

            layer_times, read_bytes = [], 0
            t0 = time.perf_counter()
            with ThreadPoolExecutor(nthr) as ex:
                for plan in plans:
                    for l, experts in plan.items():
                        L = layout[l]
                        jobs = []
                        for e in experts:
                            if pattern == "gguf":
                                for p in L.values():
                                    jobs.append((p["file"], p["off0"] + e * p["bpe"], p["bpe"]))
                            else:   # one contiguous read of the same size, starting at the gate slice
                                g = L.get("gate") or next(iter(L.values()))
                                jobs.append((g["file"], g["off0"] + e * g["bpe"], sum(p["bpe"] for p in L.values())))
                        tl = time.perf_counter()
                        read_bytes += sum(ex.map(do_read, jobs))     # a layer must finish before the next
                        layer_times.append(time.perf_counter() - tl)
            dt = time.perf_counter() - t0
            s_tok = dt / a.tokens
            run = {"pattern": pattern, "threads": nthr, "s_per_token": round(s_tok, 3),
                   "useful_gb_s": round(useful_per_token / s_tok / 1e9, 3),
                   "read_overhead_pct": round(100 * (read_bytes / (useful_per_token * a.tokens) - 1), 2),
                   "ms_per_layer_median": round(1000 * sorted(layer_times)[len(layer_times) // 2], 1)}
            res["runs"].append(run)
            print(f"  {pattern:6s} {nthr:>2} threads: {run['useful_gb_s']:.2f} GB/s useful, "
                  f"{s_tok:.2f} s/token of expert reads, {run['ms_per_layer_median']} ms/layer")

    os.makedirs(os.path.join(here, "bench"), exist_ok=True)
    out = os.path.join(here, "bench", f"expert_read_{name}.json")
    with open(out, "w") as f:
        json.dump(res, f, indent=2)
    print(f"Saved {out}")


if __name__ == "__main__":
    main()
