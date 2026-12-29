"""
Checks the `glm` conda env before any phase runs. Reads nothing from the model
and writes only env_check.json next to this script.

  conda activate glm
  python check_env.py
"""
import importlib, json, os, platform, shutil, subprocess, sys

PACKAGES = [  # (import name, pip name, phase)
    ("psutil", "psutil", "1"), ("numpy", "numpy", "1"), ("torch", "torch", "1"),
    ("huggingface_hub", "huggingface_hub", "download"), ("gguf", "gguf", "2"),
    ("transformers", "transformers", "3"), ("tokenizers", "tokenizers", "3"),
    ("jinja2", "jinja2", "3"), ("safetensors", "safetensors", "3"),
    ("pandas", "pandas", "4"), ("matplotlib", "matplotlib", "4"), ("tqdm", "tqdm", "5-6"),
]

out, ok = {"python": sys.version.split()[0], "platform": platform.platform(),
           "conda_env": os.environ.get("CONDA_DEFAULT_ENV")}, True
print(f"Python {out['python']}  env={out['conda_env']}  {out['platform']}")
if not (out["conda_env"] or "").startswith("glm"):
    print("  WARNING: not running inside a glm conda env")

print("\nPackages:")
out["packages"] = {}
for mod, pip, phase in PACKAGES:
    try:
        v = getattr(importlib.import_module(mod), "__version__", "installed")
        print(f"  OK   {pip:16s} {v:12s} (phase {phase})")
    except Exception as e:
        v, ok = f"MISSING ({e.__class__.__name__})", False
        print(f"  FAIL {pip:16s} missing      (phase {phase})")
    out["packages"][pip] = v

print("\nGPU:")
try:
    import torch
    out["torch_cuda"] = torch.version.cuda
    out["cuda_available"] = torch.cuda.is_available()
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        out["gpu"] = {"name": p.name, "vram_gb": round(p.total_memory / 2**30, 2),
                      "compute_capability": f"{p.major}.{p.minor}"}
        x = torch.randn(1024, 1024, device="cuda")
        (x @ x).sum().item()
        print(f"  OK   {p.name}, {out['gpu']['vram_gb']} GB, sm_{p.major}{p.minor}, torch CUDA {torch.version.cuda}")
    else:
        ok = False
        print(f"  FAIL CUDA not available (torch CUDA build: {torch.version.cuda}); "
              "run: pip uninstall -y torch, then pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132")
except Exception as e:
    ok = False
    print(f"  FAIL {e}")

print("\nTools outside pip:")
out["tools"] = {}
for name, cmd in [("nvidia-smi", "nvidia-smi --query-gpu=driver_version --format=csv,noheader"),
                  ("llama-cli", "llama-cli --version"), ("hf", "hf version"), ("git", "git --version")]:
    path = shutil.which(name)
    if not path:
        out["tools"][name] = None
        print(f"  --   {name:11s} not found" + ("  (needed from Phase 2)" if name == "llama-cli" else ""))
        continue
    try:
        r = subprocess.run(cmd, shell=True, capture_output=True, text=True, timeout=20)
        v = (r.stdout or r.stderr).strip().splitlines()
        v = v[0] if v else ""
    except Exception as e:
        v = str(e)
    out["tools"][name] = v
    print(f"  OK   {name:11s} {v}")

out["all_python_ok"] = ok
path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "env_check.json")
with open(path, "w") as f:
    json.dump(out, f, indent=2)
print(f"\n{'READY' if ok else 'NOT READY'} - saved {path}")
