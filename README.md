# GLM-5.2 (744B MoE) on an 8 GB laptop GPU

Measurements and tools for running **GLM-5.2** (743.8 B parameters, ~42 B active per token) on a consumer
laptop: RTX 4060 Laptop 8 GB, 32 GB RAM, two NVMe SSDs, Windows 11. The routed experts are streamed from SSD.

This is a **preliminary measurement study**. The paper draft is in [`docs/paper_draft.md`](docs/paper_draft.md);
the full lab log, including failed attempts, is in [`docs/project_log.md`](docs/project_log.md).

## Headline results

All numbers below are recomputed from the raw logs in `results/raw/` by `verify_results.py` (50/50 checks pass).

| | 4-bit (UD-Q4_K_M, 466 GB) | 2-bit (UD-IQ2_M, 239 GB) |
| --- | --- | --- |
| llama.cpp, time per generated token | 18.01 s | 4.20 s (31 tokens) |
| Bytes read from SSD per token | 21.8 GB | 3.9 GB |
| Expert bytes actually needed per token | 13.72 GB | 6.86 GB |
| Output for "The capital of France is" | " Paris. Distance from Paris to Lyon is" | " Paris. Distance from Paris to Toulouse is approximately 588 kilometers and to Lyon is approximately 391 kilometers ..." |

- **Cache cliff:** 2-bit is 4.3–4.6× faster than 4-bit although only 2× smaller. At 2-bit the per-token
  working set fits in the OS page cache and is reused across tokens (implied expert reuse ≥ 43%);
  at 4-bit it does not, and llama.cpp reads 1.6× more than it needs.
- **llama.cpp leaves the SSD half idle at 2-bit:** 0.94 GB/s during generation, against 2.25 GB/s measured.
  Direct unbuffered reads of the real expert slices reach 2.20 GB/s (2.34×); two SSDs together reach 4.64 GB/s.
- **Buffered disk benchmarks overstate SSD speed by up to 2.7×** for this workload (6.06 GB/s "measured" on a PCIe 3.0 x4 drive).
- **GGUF's 3-slice expert layout is fine:** reading experts as stored is within 2.5% of contiguous reads at ≥ 8 reads in flight.

## Hardware used

| Component | Specification |
| --- | --- |
| CPU | Intel Core i9-13900HX (24 cores, 32 threads) |
| RAM | 2 × 16 GB DDR5-5600 |
| GPU | RTX 4060 Laptop, 8 GB, PCIe 4.0 x8 |
| SSD D: (models) | Lexar NM620 2 TB, PCIe 3.0 x4 |
| SSD C: (system) | KIOXIA BG5 1 TB |
| Software | Windows 11 build 26300, llama.cpp b13145 (CUDA 13.5), Python 3.12, PyTorch 2.15.0 (CUDA 13.2) |

## Quick start (Windows)

```bat
conda create -n glm-env python=3.12 -y
conda activate glm-env
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python check_env.py
```

A plain `pip install torch` on Windows installs a CPU-only build; install PyTorch first from the CUDA index as above.

**llama.cpp:** download a Windows CUDA 13 build (`llama-bXXXXX-bin-win-cuda-13.x-x64.zip`) and the matching
`cudart-llama-bin-win-cuda-13.x-x64.zip` from the llama.cpp GitHub releases and unzip both into one folder.

**Weights** (Unsloth GGUF): `scripts/windows/download_q4.bat` (466 GB) and `download_q2.bat` (239 GB).
They disable the Xet backend (`HF_HUB_DISABLE_XET=1`) and retry automatically; edit the target folder first.

## Scripts

| Script | What it does | Output |
| --- | --- | --- |
| `check_env.py` | Checks packages, CUDA, GPU and tools | `env_check.json` |
| `phase1_bench.py` | Hardware inventory, PCIe and RAM bandwidth (its disk figures are buffered: do not use them) | `phase1_results_<os>.json` |
| `phase1b_disk.py` | SSD reads with the OS cache bypassed, per drive and two drives at once | `phase1b_results.json` |
| `phase2_llama.py` | Runs llama.cpp and logs timings, per-disk reads, RAM and GPU memory every ~2 s | `runs/<tag>/result.json` |
| `inspect_gguf.py` | Byte layout of every tensor and every expert, from GGUF headers only | `layout/<model>/` |
| `expert_read_bench.py` | Reads real expert slices with the cache bypassed, as stored vs contiguous | `bench/expert_read_<model>.json` |
| `verify_results.py` | Recomputes every number in the paper from `results/raw/` | `results/verified.json` |

Example (2-bit, the 31-token run in the paper):

```bat
python phase2_llama.py --tag q2_D_ngl20_n32 --llama-dir D:\path\to\llama.cpp ^
  --model D:\models\GLM-5.2-GGUF\UD-IQ2_M\GLM-5.2-UD-IQ2_M-00001-of-00006.gguf --ngl 20 --n-predict 32
```

## Raw data

`results/raw/` holds the files the paper is computed from:

- `q4_D_ngl10_run3.json`, `q4_D_ngl14.json`, `q2_D_ngl14.json`, `q2_D_ngl20_n32.json`: llama.cpp runs, unedited.
- `phase1_results_windows.json`: Phase 1 output, unedited.
- `phase1b_results.json`, `expert_read_UD-IQ2_M.json`, `inspect_summary.json`: transcribed from the scripts'
  printed output (marked `_source` inside each file); the per-drive split of the two-drive test is not recorded
  because of a known bug in that part of `phase1b_disk.py` (totals are correct).

## Known pitfalls

- GLM-5.2's GGUF has a chat template: without `-no-cnv`, llama.cpp answers once and then waits for keyboard
  input forever (`phase2_llama.py` passes it).
- On Windows, unfinished `hf` downloads sit in `<local-dir>/.cache/huggingface/download/` and show stale sizes;
  watch drive free space instead.
- Disk benchmarks must bypass the OS cache; see `phase1b_disk.py`.

## Limitations

Single runs, one prompt, short generations (7 tokens; one run of 31); expert reuse is inferred from total
bytes read, not from routing logs; no quality benchmarks yet. See section 6 of the paper draft.

## Status and next steps

An expert-streaming engine (direct reads from both SSDs, an explicit expert cache in RAM, reads overlapped
with compute) is in progress; see section 7 of the paper draft.

## Related work

- ds4, glm-local branch: SSD expert streaming of GLM-5.2 on Linux — https://huggingface.co/giannisan/GLM-5.2-ds4-gguf
- Eliseev & Mazur, *Fast Inference of MoE Language Models with Offloading* — https://arxiv.org/abs/2312.17238
- Kamahori et al., *Fiddler* — https://arxiv.org/abs/2402.07033
- Chen et al., *KTransformers* (SOSP 2025)
- Alizadeh et al., *LLM in a flash* — https://arxiv.org/abs/2312.11514

## License

Code: MIT (see `LICENSE`). Model weights are not included; GLM-5.2 is MIT-licensed by Z.ai, and the GGUF
quantizations are published by Unsloth.
