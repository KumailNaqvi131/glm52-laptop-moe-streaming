"""
Phase 2: llama.cpp reference runs of GLM-5.2, with every number logged for the write-up.

One call = one run. It starts llama.cpp (greedy, fixed seed), and while it runs it samples:
  - bytes read from each physical disk (D: Lexar = PhysicalDrive1, C: KIOXIA = PhysicalDrive0)
  - free system RAM and the llama process's memory
  - GPU memory used (nvidia-smi)
Then it parses llama.cpp's timing lines and saves:
  runs/<tag>/output.txt      the full llama.cpp output
  runs/<tag>/result.json     settings, timings, disk bytes, memory peaks, "Paris" check

Usage (glm-env, from D:\\glm_5.2):
  python phase2_llama.py --tag q4_D_ngl20 ^
      --llama-dir D:\\glm_5.2\\llama.cpp ^
      --model D:\\models\\GLM-5.2-GGUF\\UD-Q4_K_M\\GLM-5.2-UD-Q4_K_M-00001-of-000NN.gguf ^
      --ngl 20
  Options: --prompt "..."  --n-predict 32  --ctx 4096  --threads 16  --no-cpu-experts
           --extra "<more llama.cpp flags>"  --dry-run (print the command only)

Reads the model; writes only inside runs/<tag>/.
"""
import argparse, json, os, re, shlex, subprocess, sys, threading, time

try:
    import psutil
except ImportError:
    sys.exit("psutil missing: pip install psutil")

DISKS = {"PhysicalDrive1": "D_lexar", "PhysicalDrive0": "C_kioxia"}  # from Get-Partition on 10 Dec 2026


def find_binary(llama_dir):
    """Prefer llama-completion (plain text completion); fall back to llama-cli in non-chat mode."""
    # -no-cnv on both: GLM-5.2 ships a chat template, and without it llama.cpp switches to
    # interactive chat, answers once, then waits for keyboard input forever (seen 11-15 Dec 2026).
    for name, extra in (("llama-completion", ["-no-cnv"]), ("llama-cli", ["-no-cnv"])):
        for cand in (os.path.join(llama_dir, name + ".exe"), os.path.join(llama_dir, name)):
            if os.path.isfile(cand):
                return cand, extra
    sys.exit(f"No llama-completion or llama-cli found in {llama_dir}")


def gpu_mem_used_mb():
    try:
        out = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                             shell=True, capture_output=True, text=True, timeout=10).stdout
        return int(out.strip().splitlines()[0])
    except Exception:
        return None


def disk_bytes():
    try:
        c = psutil.disk_io_counters(perdisk=True)
        return {DISKS.get(k, k): v.read_bytes for k, v in c.items() if k in DISKS}
    except Exception:
        return {}


def kill_tree(proc):
    """Stop llama.cpp and anything it started (Windows: taskkill /T /F)."""
    try:
        if os.name == "nt":
            subprocess.run(f"taskkill /PID {proc.pid} /T /F", shell=True, capture_output=True)
        else:
            proc.kill()
        proc.wait(timeout=30)
    except Exception:
        pass


class Sampler(threading.Thread):
    def __init__(self, proc, period=2.0):
        super().__init__(daemon=True)
        self.proc, self.period, self.stop = proc, period, False
        self.samples = []

    def run(self):
        p = psutil.Process(self.proc.pid)
        t0 = time.time()
        while not self.stop and self.proc.poll() is None:
            s = {"t": round(time.time() - t0, 1), "disk_read_bytes": disk_bytes(),
                 "ram_available_gb": round(psutil.virtual_memory().available / 2**30, 2),
                 "gpu_mem_mb": gpu_mem_used_mb()}
            try:
                mi = p.memory_info()
                s["proc_rss_gb"] = round(mi.rss / 2**30, 2)
                s["proc_private_gb"] = round(getattr(mi, "private", mi.vms) / 2**30, 2)
            except psutil.Error:
                pass
            self.samples.append(s)
            time.sleep(self.period)


NUM = r"([0-9.]+)"
PATTERNS = {
    "load_ms": rf"load time\s*=\s*{NUM}\s*ms",
    "prompt_ms": rf"prompt eval time\s*=\s*{NUM}\s*ms\s*/\s*(\d+)\s*tokens",
    "eval_ms": rf"(?<!prompt )eval time\s*=\s*{NUM}\s*ms\s*/\s*(\d+)\s*(?:runs|tokens)",
    "total_ms": rf"total time\s*=\s*{NUM}\s*ms",
}


def parse_timings(text):
    t = {}
    for key, pat in PATTERNS.items():
        m = re.findall(pat, text)
        if not m:
            continue
        last = m[-1]
        if isinstance(last, tuple):
            t[key] = float(last[0]); t[key.replace("_ms", "_tokens")] = int(last[1])
        else:
            t[key] = float(last)
    if "eval_ms" in t and t.get("eval_tokens"):
        t["s_per_new_token"] = round(t["eval_ms"] / 1000 / t["eval_tokens"], 3)
        t["new_tokens_per_s"] = round(t["eval_tokens"] / (t["eval_ms"] / 1000), 4)
    if "prompt_ms" in t:
        t["prompt_s"] = round(t["prompt_ms"] / 1000, 1)
    # newer llama-cli summary line: [ Prompt: X t/s | Generation: Y t/s ]
    m = re.findall(r"Generation:\s*([0-9.]+)\s*t/s", text)
    if m and "new_tokens_per_s" not in t:
        t["new_tokens_per_s"] = float(m[-1]); t["s_per_new_token"] = round(1 / float(m[-1]), 3)
    return t


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tag", required=True, help="run name, e.g. q4_D_ngl20")
    ap.add_argument("--llama-dir", required=True)
    ap.add_argument("--model", required=True, help="first .gguf file of the split set")
    ap.add_argument("--ngl", type=int, default=20, help="layers whose non-expert weights go on the GPU")
    ap.add_argument("--no-cpu-experts", action="store_true", help="do not force experts onto the CPU")
    ap.add_argument("--prompt", default="The capital of France is")
    ap.add_argument("--n-predict", type=int, default=8)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--threads", type=int, default=16, help="CPU threads (i9-13900HX: 8 P-cores + 16 E-cores)")
    ap.add_argument("--extra", default="", help="additional llama.cpp flags, quoted")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    exe, mode_flags = find_binary(a.llama_dir)
    cmd = [exe, *mode_flags, "-m", a.model, "-p", a.prompt, "-n", str(a.n_predict),
           "-c", str(a.ctx), "-ngl", str(a.ngl), "-t", str(a.threads),
           "--temp", "0", "--seed", "0"]
    if not a.no_cpu_experts:
        cmd += ["-ot", r"\.ffn_(up|down|gate|gate_up)_exps\.=CPU"]
    if a.extra:
        cmd += shlex.split(a.extra, posix=False)

    outdir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs", a.tag)
    print("Command:\n  " + " ".join(f'"{c}"' if " " in c else c for c in cmd))
    if a.dry_run:
        return
    os.makedirs(outdir, exist_ok=True)

    model_dir = os.path.dirname(os.path.abspath(a.model))
    ggufs = [f for f in os.listdir(model_dir) if f.endswith(".gguf")]
    model_gb = round(sum(os.path.getsize(os.path.join(model_dir, f)) for f in ggufs) / 1e9, 1)

    res = {"tag": a.tag, "when": time.strftime("%Y-%m-%d %H:%M:%S"), "command": cmd,
           "model_dir": model_dir, "model_files": len(ggufs), "model_gb": model_gb,
           "settings": {k: v for k, v in vars(a).items() if k not in ("llama_dir",)},
           "ram_available_gb_before": round(psutil.virtual_memory().available / 2**30, 2),
           "gpu_mem_mb_before": gpu_mem_used_mb()}
    d0 = disk_bytes()
    t0 = time.time()
    log_path = os.path.join(outdir, "output.txt")
    interrupted = False
    with open(log_path, "w", encoding="utf-8", errors="replace") as log:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                text=True, encoding="utf-8", errors="replace", bufsize=1)
        sampler = Sampler(proc); sampler.start()
        try:
            for line in proc.stdout:
                sys.stdout.write(line); log.write(line); log.flush()
            proc.wait()
        except KeyboardInterrupt:
            # Ctrl+C: stop llama.cpp too, so it cannot keep running and holding RAM
            interrupted = True
            print("\nCtrl+C: stopping llama.cpp and saving partial results...")
        finally:
            if proc.poll() is None:
                kill_tree(proc)
            sampler.stop = True; sampler.join(timeout=5)
    wall = time.time() - t0
    d1 = disk_bytes()
    text = open(log_path, encoding="utf-8", errors="replace").read()

    res["exit_code"] = proc.returncode
    res["interrupted"] = interrupted
    res["wall_s"] = round(wall, 1)
    res["timings"] = parse_timings(text)
    res["disk_read_gb"] = {k: round((d1.get(k, 0) - d0.get(k, 0)) / 1e9, 2) for k in d1}
    s = sampler.samples
    res["peaks"] = {
        "proc_rss_gb": max((x.get("proc_rss_gb", 0) for x in s), default=None),
        "ram_available_gb_min": min((x["ram_available_gb"] for x in s), default=None),
        "gpu_mem_mb_max": max((x["gpu_mem_mb"] or 0 for x in s), default=None),
    }
    gen = text.split(a.prompt, 1)[-1][:300] if a.prompt in text else ""
    res["generated_head"] = gen.strip()[:200]
    res["paris_check"] = "Paris" in gen if a.prompt.startswith("The capital of France") else None
    tok = res["timings"].get("eval_tokens")
    if tok:
        res["disk_gb_per_token_processed"] = {k: round(v / max(1, tok + res["timings"].get("prompt_tokens", 0)), 2)
                                               for k, v in res["disk_read_gb"].items()}
    res["samples"] = s
    with open(os.path.join(outdir, "result.json"), "w") as f:
        json.dump(res, f, indent=2)

    t = res["timings"]
    print("\n==== summary ====")
    if interrupted:
        print("NOTE: run was stopped with Ctrl+C; timings below are partial")
    print(f"exit {proc.returncode} | wall {res['wall_s']} s | model {model_gb} GB in {len(ggufs)} files")
    print(f"load {t.get('load_ms', 0) / 1000:.1f} s | prompt {t.get('prompt_s')} s for {t.get('prompt_tokens')} tokens"
          f" | {t.get('s_per_new_token')} s per new token ({t.get('new_tokens_per_s')} tok/s)")
    print(f"disk read GB: {res['disk_read_gb']} | peak RSS {res['peaks']['proc_rss_gb']} GB"
          f" | min free RAM {res['peaks']['ram_available_gb_min']} GB | peak VRAM {res['peaks']['gpu_mem_mb_max']} MB")
    print(f"Paris check: {res['paris_check']} | saved {outdir}")


if __name__ == "__main__":
    main()
