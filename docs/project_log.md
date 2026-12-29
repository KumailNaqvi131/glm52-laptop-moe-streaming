# GLM-5.2 (744B) on One RTX 4060: Phased Plan and Results

Dec 10, 2026 · @SKAN

## Summary

GLM-5.2 (744B total, \~42B active) looks feasible on one RTX 4060 with a 2 TB NVMe: a 4-bit copy is about 430 GB, and each token needs about 13 GB of expert weights. On this laptop (RTX 4060 Laptop 8 GB, 32 GB RAM, Gen3 NVMe), measured disk speeds give an estimate of 2.2–2.6 s per token at 4-bit and 1.4–1.6 s at 2-bit, if the experts are split across both SSDs (4.6 GB/s together); about twice that on one drive.

- **Goal:** run GLM-5.2 inference on the 4060 machine, then optimize it phase by phase and publish the technique.
- **Carried over from the Kimi K3.1 Pro project:** the expert-streaming engine (pinned RAM cache, reader threads, keep-files-open), the cache simulator, and the per-phase timing breakdown.
- **What is new here:** an 8 GB laptop GPU and only 32 GB of RAM, so the always-on weights fit in neither alone and the expert cache is small. Experts are probably best computed on the CPU, next to the RAM cache, instead of being copied to the GPU.
- **Status:** Phase 0 (paper budget) and the glm-env setup are done. Phase 1, Stage A (4-bit: 18.0 s/token) and Stage B (2-bit: 4.2 s/token over 32 tokens) are done, all with llama.cpp. Stage C has started: mapping each expert's position in the GGUF files.

## Verified results (ground truth for the write-up)

Every figure below was recomputed on 15 Dec 2026 by `verify_results.py` from the raw result files (`runs\*\result.json`, `phase1_results_windows.json`; Phase 1b, expert-read and layout outputs transcribed from the shared output). 49 of 50 checks matched the values in this doc; the one mismatch is rounding (18.01 s written as 18.0 s).

| Result | Verified value | Source |
| --- | --- | --- |
| Model size | 743.8 B total, 41.7 B active per token (computed from config; published 744 B / 40 B) | config + script |
| D: (Lexar NM620), expert-sized reads, cache bypassed | 2.25 GB/s (2–16 threads, 22 MB); 2.22–2.24 GB/s over 3 min | Phase 1b |
| C: (KIOXIA BG5), same | 2.40 GB/s (2–8 threads); drops to \~1.6 GB/s at 8–16 threads on large reads | Phase 1b |
| Both drives together | 4.64 GB/s (8 + 8 threads), 2.05× one drive | Phase 1b |
| PCIe to GPU | 11.51 GB/s pinned, 9.66 GB/s pageable | Phase 1 |
| Expert bytes per token | 6.86 GB at 2-bit, 13.72 GB at 4-bit | GGUF headers |
| Always-on weights | 15.62 GB at 2-bit, 20.72 GB at 4-bit | GGUF headers |
| llama.cpp, 4-bit, `-ngl 14`, 7 tokens | 18.01 s/token, 21.8 GB read/token at 1.22 GB/s | run A4 |
| llama.cpp, 2-bit, `-ngl 14`, 7 tokens | 3.94 s/token, 5.4 GB read/token | run B1 |
| llama.cpp, 2-bit, `-ngl 20`, 31 tokens | 4.20 s/token, 3.9 GB read/token at 0.94 GB/s | run B2 |
| 2-bit vs 4-bit speed | 4.57× at identical settings (A4 vs B1); 4.29× against the longer run (A4 vs B2) | runs |
| Direct expert reads, 2-bit, D: only, 8 threads | 2.20 GB/s stored layout, 2.25 GB/s contiguous; 3.12 s to read one token's experts | expert-read bench |
| Direct reads vs llama.cpp's read rate | 2.34× (2.20 vs 0.94 GB/s) | bench vs run B2 |

**Precision of these numbers, to state in the paper:**

- **Single runs.** Each configuration was run once; there are no repeat runs and no error bars yet.
- **Short generations.** Runs A3, A4 and B1 cover 7 generated tokens; B2 covers 31. B2 is the most reliable per-token figure.
- **Phase boundaries** in the disk logs come from 2-second samples, so per-phase GB and GB/s are accurate to a few percent.
- **"Implied reuse" is a lower bound.** 1 − (GB read ÷ expert GB needed) counts every byte read as an expert byte; some reads are always-on weights, so true expert reuse in run B2 is at least 43%.
- **Untested inference:** that llama.cpp's non-mmap load modes cannot run this model in 32 GB rests on the help text and the model size, not on a run.
- **Estimates, not measurements:** all Stage C per-token figures (1.8 s, 0.9 s) are projections.

## The model

GLM-5.2 is an MIT-licensed MoE model with 78 layers: 3 dense, 75 MoE, 256 routed experts plus 1 shared expert per MoE layer, 8 routed experts per token. Attention is MLA-style with DSA sparse attention and IndexShare, built for contexts up to 1M tokens ([Hugging Face](https://huggingface.co/zai-org/GLM-5.2), [architecture summary](https://inferencex.semianalysis.com/zh/model/glm-5-2)).

Parameter counts below are computed from the config (hidden size 6144, expert width 2048, q\_lora 2048, kv\_lora 512, 64 heads). The total, 743.8B, matches the published 744B.

| Part | Parameters | Used per token |
| --- | --- | --- |
| One routed expert (gate, up, down) | 37.7 M | 8 per MoE layer |
| All routed experts (75 × 256) | 724.8 B | 600 experts = 22.6 B |
| Attention + DSA indexer (78 layers) | 13.6 B | all |
| Shared experts (75) + dense MLPs (3) | 3.5 B | all |
| Embedding + output head | 1.9 B | all |
| **Always-on total** | **19.0 B** | all |
| **Active per token** | **41.7 B** |  |

Compared with Kimi K3.1 Pro: about 1/4 the total size, 2.5× fewer active parameters, and the always-on part is 19 B instead of 57 B. The KV cache is small: about 110 KB per token across all layers in BF16 (latent 576 + indexer key 128 per layer).

**Weights to start from:** the official FP8 checkpoint (\~760 GB) or a community GGUF. Unsloth publishes GGUFs from 1-bit up to BF16, and reports that its dynamic 4- and 5-bit quants are close to lossless ([Unsloth](https://huggingface.co/unsloth/GLM-5.2-GGUF/discussions/3)).

## Phase 0: feasibility on paper

The NVMe read of experts that miss the RAM cache sets the speed; GPU and CPU work are small next to it. Every number here is an estimate to be replaced by Phase 1 measurements.

**Disk and bytes per token, by expert precision:**

| Expert precision | Whole model on disk | Expert bytes per token | Always-on weights |
| --- | --- | --- | --- |
| FP8 (official) | \~770 GB | 23.4 GB | 19.6 GB |
| 4-bit (\~4.6 bpw) | \~430 GB | 13.0 GB | 10.9 GB |
| 3-bit (\~3.6 bpw) | \~335 GB | 10.2 GB | 8.6 GB |
| 2-bit (\~2.6 bpw) | \~240 GB | 7.4 GB | 6.2 GB |

All of them fit on the 2 TB NVMe, with room for a second precision for comparisons. FP8 plus one 4-bit copy is about 1.2 TB.

**Estimated seconds per token on this laptop** (RTX 4060 Laptop 8 GB, 32 GB RAM, PCIe 3.0 x4 NVMe, Windows + WSL2):

| Expert precision | Cache hit 20% | Cache hit 35% |
| --- | --- | --- |
| FP8 (official) | 7.8 s | 6.4 s |
| 4-bit | 4.5 s | 3.7 s |
| 3-bit | 3.6 s | 3.0 s |
| 2-bit | 2.7 s | 2.3 s |
| 1-bit dynamic | 2.1 s | 1.8 s |

Model: time = missed expert bytes ÷ 2.5 GB/s (a Gen3 x4 drive on 12–40 MB reads), plus \~0.35 s for attention, CPU expert math and overhead. With 32 GB RAM, only \~10 GB is left for the expert cache (2–4% of the experts), so the hit rate is set at 20–35%. Kimi reached 37–40% with a cache of about 2% of its experts, so this may be conservative. Even the slowest row is about 3× faster per token than Kimi on the 5090 today (20.8 s).

**The constraints that shape the design on this laptop:**

- **VRAM, 8 GB:** the 4-bit always-on weights (10.9 GB) do not fit. About 6 GB of them go on the GPU (attention for most layers, shared experts); the rest run on the CPU.
- **RAM, 32 GB:** after Windows, WSL2 and \~5 GB of always-on weights, about 10 GB is left for the expert cache. The OS page cache cannot be relied on, so the engine manages its own pinned cache, as on Kimi.
- **NVMe, Gen3 x4:** about 3.5 GB/s at best, \~2.5 GB/s expected on expert-sized reads. This is the bottleneck in every row above, so fewer bytes per token (lower precision, better cache, speculative decoding) is where the gains are.
- **PCIe to the GPU:** copying 13 GB of experts per token over the laptop link would add over 1 s. Experts are computed on the CPU, next to the cache.
- **WSL2:** by default it gets only half the RAM (16 GB) and reads Windows drives through a slow file bridge. Either run natively on Windows, or raise the WSL2 memory limit and put the model in an ext4 virtual disk, as planned for Kimi Case 3. Phase 1 benchmarks both.
- **Laptop power and heat:** runs are done on mains power with the high-performance profile, and Phase 1 checks whether the NVMe slows down when hot over a 10-minute read.

## Setup: the glm conda env

Everything runs from one conda env, `glm` (Python 3.12), on native Windows. The same `requirements.txt` builds a matching env inside WSL2 for the Phase 1 comparison.

```
conda create -n glm-env python=3.12 -y
conda activate glm-env
pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132
pip install -r requirements.txt
python check_env.py
pip freeze > requirements.lock.txt
```

Torch is installed first, from the CUDA 13.2 index. On Windows a plain `pip install torch` gives a CPU-only build, and PyTorch 2.15 publishes no CUDA 12.x wheels. The first check on 10 Dec 2026 failed for exactly this reason (`torch 2.15.0+cpu`); everything else passed.

**Env check passed on 10 Dec 2026** (second run, `env_check.json`):

| Item | Value |
| --- | --- |
| Conda env | glm-env, Python 3.12.16 |
| OS | Windows 11, build 26300 |
| torch | 2.15.0+cu132 (CUDA 13.2) |
| GPU | NVIDIA GeForce RTX 4060 Laptop GPU, 8.0 GB, sm\_89 |
| NVIDIA driver | 610.91 |
| Key packages | transformers 5.27.0, huggingface\_hub 2.6.0, numpy 2.5.5, safetensors 0.8.0 |
| Project folder | D:\\glm\_5.2 |
| llama.cpp | not installed yet (Phase 2) |

`check_env.py` checks every package, runs a small matrix multiply on the GPU, looks for `nvidia-smi`, `hf` and `llama-cli`, and saves `env_check.json`. The lock file records exact versions for the published write-up.

**Requirements by phase:**

| Phase | Python packages | Outside pip |
| --- | --- | --- |
| 1 Benchmarks | psutil, numpy, torch 2.15 (CUDA 13.2 build) | NVIDIA driver (laptop has 610.91) |
| Download | huggingface\_hub (`hf download`) | \~240–470 GB free per quantization |
| 2 llama.cpp baseline | gguf | Latest llama.cpp Windows CUDA release (needs GLM-DSA support) |
| 3 Custom engine | transformers 5.4+, tokenizers, jinja2, safetensors | — |
| 4 Placement and cache | pandas, matplotlib | — |
| 5–6 Prefetch, MTP, precision | tqdm (metrics use torch) | — |
| WSL2 runs only | same requirements.txt | `.wslconfig` with a higher memory limit |

## Phase plan

Four stages, run in this order, each documented before the next starts. Free space on 10 Dec 2026: D: 1.70 TB, C: 150 GB.

**Order of work:** env ready and Phase 1 done (10 Dec 2026). Next: install llama.cpp, download 4-bit to D:, run Stage A.

**Download plan** (sizes from [Unsloth's GGUF page](https://huggingface.co/unsloth/GLM-5.2-GGUF)):

| Order | Weights | Size | Where | Used for |
| --- | --- | --- | --- | --- |
| 1 | UD-Q4\_K\_M (4-bit) | 466 GB | D:\\models\\GLM-5.2-GGUF | Stage A, then Stage C split |
| 2 | UD-IQ2\_M (2-bit) | 239 GB | D:\\models\\GLM-5.2-GGUF | Stage B, then Stage C split |
| — | Repacked experts for Stage C | up to \~110 GB | C: (part of each) | Built from the GGUFs, not downloaded |

Both downloads together use \~705 GB of D:'s 1.70 TB. The official FP8 checkpoint is not planned.

**Download log (reproducibility notes):**

| Date | Event | Detail |
| --- | --- | --- |
| 15 Dec 2026 | 2-bit UD-IQ2\_M complete | 6 files, 238.6 GB; first file finished 13:15, last 15:41 (start time not logged), to D:\\models\\GLM-5.2-GGUF\\UD-IQ2\_M; shard 1 is 9.4 MB, shards 2–6 are 41.9–49.2 GB; D: free afterwards 1.18 TB |
| 11 Dec 2026 | 4-bit UD-Q4\_K\_M complete | 11 files, 466 GB, 5 h 09 min, to D:\\models\\GLM-5.2-GGUF\\UD-Q4\_K\_M; llama.cpp b13145 (Windows CUDA 13.5) installed |
| 11 Dec 2026 | 3 read timeouts | shards 4, 10, 11; `hf` resumed each automatically |
| 10–11 Dec 2026 | First attempt failed after \~1 h | Xet storage token expired (HTTP 401 from cas-server.xethub.hf.co) at 140 of 438 GiB; unfinished files lost, restart needed |

- **Split GGUF layout:** shard 1 is \~10 MB (metadata); the weights are in shards 2–11.
- **Unfinished files are not where they look:** they sit in `<local-dir>\.cache\huggingface\download\` as `.incomplete` files, and Windows shows stale sizes for files still being written. Drive free space is the reliable progress measure.
- **Cleanup after a complete download:** delete `<local-dir>\.cache` (bookkeeping and leftover partial files from the failed attempt).

1. **Stage A — 4-bit on D: (UD-Q4\_K\_M, 466 GB).** Download to D:, run with llama.cpp (experts on CPU, as many layers' other weights on the GPU as fit in 8 GB), log every run with `phase2_llama.py`.
   - Exit: " Paris" for "The capital of France is"; seconds per token, prompt time, disk GB read, RAM and VRAM peaks.
2. **Stage B — 2-bit on D: (UD-IQ2\_M, 239 GB).** Same runs, same script, same prompts.
   - Exit: the same table as Stage A, plus whether the answers still agree with 4-bit.
3. **Stage C — split across C: and D:, for 2-bit and 4-bit.** Needs our own engine (`glm_run.py`, ported from `kimi_run.py`): llama.cpp reads one layer at a time through memory mapping, so it would never read both drives at once. Experts are repacked one block each and placed on both drives; each drive gets its own reader threads (2–4 on C:).
   - Space on C: about 110 GB for experts, keeping \~40 GB free for Windows. That is \~48% of the 2-bit experts (close to an even split, so up to \~1.9× on disk time) but only \~24% of the 4-bit experts. For 4-bit, the experts that miss the cache most often go on C:, chosen from Stage A's routing log, so C: carries more than its 24% share of reads.
   - Exit: same table, plus bytes and time per drive.
4. **Stage D — comparison and write-up.** One table across all runs: precision × placement (D: only, C: + D:) × engine (llama.cpp, ours), with speed, disk bytes per token, memory and answer agreement. Compared against published results for the same model on similar hardware (see Prior work).

Later, on the same engine: RAM cache tuning, router lookahead prefetch, MTP speculative decoding, and a precision-versus-quality study.

## Phase 1 results

PCIe (11.5 GB/s pinned) and RAM numbers are good, but the NVMe numbers from run 1 are inflated by the Windows file cache and cannot be used. Run 1b repeats the disk test with the cache bypassed, on both drives. D: is the Lexar 2 TB (disk 1), C: is the KIOXIA 1 TB (disk 0, the Windows drive).

**Machine inventory (10 Dec 2026, native Windows):**

| Part | Measured |
| --- | --- |
| CPU | Intel Core i9-13900HX, 24 cores (8 P + 16 E), 32 threads |
| RAM | 2 × 16 GB DDR5-5600 (31.7 GB usable), 14.6 GB free at start |
| GPU | RTX 4060 Laptop, 8 GB, PCIe 4.0 x8 link (showed Gen 1 at idle, which is normal power saving) |
| NVMe 1 | KIOXIA KBG50ZNV1T02, 1 TB, PCIe Gen4 x4 class (BG5) |
| NVMe 2 | Lexar NM620, 2 TB, PCIe Gen3 x4 (same model as C: on the 5090 machine) |
| OS | Windows 11, build 26300 |

**What this changes:**

- **A second NVMe is a second expert tier.** If part of the experts sits on the KIOXIA and part on the Lexar, both drives can read at once. That is the C:/D: tiering from Kimi, but with two SSDs, and could give roughly 1.5–2× the read speed of the Lexar alone. Phase 1 needs a second run on the KIOXIA to size this.
- **Free RAM is the tightest limit.** 17 GB was already in use before the model loaded. Every GB freed (closing apps, startup programs) becomes expert cache.
- **The Lexar NM620 is a known quantity:** it has been measured on the Kimi machine, so the two projects share one drive model for comparison.

**Run 1 measurements (10 Dec 2026, native Windows, `phase1_results_windows.json`):**

| Test | Result | Usable? |
| --- | --- | --- |
| PCIe host to GPU, pinned | 11.51 GB/s | Yes: a full PCIe 4.0 x8 link |
| PCIe host to GPU, pageable | 9.66 GB/s | Yes |
| RAM copy, one thread | 31.0 GB/s | Yes, as a lower bound |
| Sequential write, 48 GB file on D: | 1,177 MB/s | Yes (after the drive's fast write cache fills) |
| D: random reads, 1 thread, 6–40 MB | 1,118–1,374 MB/s | No: partly from the file cache |
| D: 22 MB reads, 2 / 4 / 8 threads | 2,412 / 4,066 / 4,875 MB/s | No: 4 and 8 threads exceed what the drive can deliver |
| D: 10-minute sustained, 4 threads | 6,065 MB/s average, no slowdown | No: above the PCIe 3.0 x4 limit of \~3.9 GB/s |

**Why the disk numbers are invalid:** the script read through the normal Windows file API. Right after writing the 48 GB file, Windows still held part of it in RAM, and repeated random reads kept hitting that cached part. A Gen3 x4 drive cannot exceed \~3.9 GB/s, so any reading above that is the cache. Lesson for the write-up: on Windows, disk benchmarks for expert streaming must use unbuffered reads (`FILE_FLAG_NO_BUFFERING`).

**Run 1b: true disk speed, cache bypassed (10 Dec 2026, `phase1b_results.json`):** each drive reads about 2.2–2.5 GB/s, and both together reach 4.64 GB/s, almost exactly double.

| Test (22 MB reads unless noted) | D: Lexar NM620 2 TB | C: KIOXIA BG5 1 TB |
| --- | --- | --- |
| 1 thread | 2,096 MB/s | 2,176 MB/s |
| Best thread count | 2,293 MB/s (16 threads; flat from 2) | 2,423 MB/s (2 threads) |
| 40 MB reads, best | 2,343 MB/s (8 threads) | 2,585 MB/s (4 threads) |
| 8–16 threads, 22–40 MB | no change | drops to \~1,600 MB/s |
| 3-minute sustained, 8 threads | 2,221–2,243 MB/s, no slowdown | 2,004–2,401 MB/s, no slowdown |

| Both drives at once, 22 MB reads | Total |
| --- | --- |
| 2 + 2 threads | 4,478 MB/s |
| 4 + 4 threads | 4,486 MB/s |
| **8 + 8 threads** | **4,644 MB/s** |
| 16 + 16 threads | 3,232 MB/s |

- **Neither drive reaches its rated speed** on expert-sized random reads: about 2.25 GB/s each. Two threads per drive are already enough.
- **The KIOXIA loses speed with too many threads** (8–16 on large reads), so its reader pool stays at 2–4 threads.
- **No heat slowdown** on either drive over 3 minutes.
- The script's per-drive split in the two-drive test is not meaningful (both get the same value, because it divides each drive's fixed byte count by the shared wall time); the total is correct and slightly conservative.

**Updated estimate per token, with the measured speeds** (cache hit 20% / 35%, plus 0.35 s for attention and overhead):

| Expert precision | Experts on D: only (2.25 GB/s) | Experts split D: + C: (4.6 GB/s) |
| --- | --- | --- |
| 4-bit (UD-Q4\_K\_M) | 5.0 / 4.1 s | 2.6 / 2.2 s |
| 3-bit | 4.0 / 3.3 s | 2.1 / 1.8 s |
| 2-bit (UD-IQ2\_M) | 3.0 / 2.5 s | 1.6 / 1.4 s |

Splitting experts across both SSDs is the biggest single gain found so far, about 1.9×. It needs free space on C: roughly equal to half the expert bytes (about 230 GB for 4-bit, 120 GB for 2-bit).

## Stage A results: 4-bit on D: with llama.cpp

GLM-5.2 UD-Q4\_K\_M produced the correct answer on the laptop on its first full run: "The capital of France is" → " Paris." Speed is not measured yet, because llama.cpp never printed its timings (see run 1 below).

| Run | Date | Settings | Model loaded after | Output | Timings | Outcome |
| --- | --- | --- | --- | --- | --- | --- |
| q4\_D\_ngl10\_run2 | 14–15 Dec 2026 | llama.cpp b13145, `-ngl 10`, experts on CPU (`-ot exps=CPU`), mmap, 16 threads, greedy, 8 new tokens | 2 min 15 s | " Paris." (correct) | not printed | Stuck waiting for keyboard input for \~18 h |

**Why it never finished:** GLM-5.2's GGUF carries a chat template, so `llama-completion` switched itself to interactive chat mode, answered, and then waited for the next user message. The runner now always passes `-no-cnv`, so llama.cpp exits and prints its timings. The RAM shown as full afterwards was the Windows cache of the memory-mapped model, not active use.

**Other facts from the load log:**

- **The MTP layer is skipped:** all `blk.78` tensors (the NextN/MTP layer, including \~5.8 GB of its experts) are reported as unused. Normal decoding does not need them; MTP is a later experiment.
- **llama.cpp warns about this setup:** "tensor overrides to CPU are used with mmap enabled — consider using --load-mode none". With 32 GB RAM and \~430 GB of experts, loading without mmap is not possible, so mmap stays; the warning is noted for the comparison with our engine.
- **CPU features seen:** AVX/AVX2 class, OpenMP, CUDA archs include sm\_89 (the 4060).

**Run 3: first timed baseline (15 Dec 2026, `runs\q4_D_ngl10_run3\result.json`):** 18.3 s per new token (0.055 tok/s), with the correct answer. That is about 4× slower than the Phase 0 estimate for D: alone (4.1–5.0 s), and the disk log shows why.

| Measure | Run 3 |
| --- | --- |
| Settings | `-ngl 10`, experts on CPU, mmap, 16 threads, `-no-cnv`, 8 new tokens |
| Load time | 120.7 s |
| Prompt (5 tokens) | 47.2 s |
| Per new token | **18.3 s** (7 tokens in 128.1 s) |
| Output | " Paris. Distance from Paris to Lyon is" (correct) |
| Read from D: during the whole run | 479.5 GB |
| Peak VRAM | 5.8 GB of 8 GB |
| Peak process memory / lowest free RAM | 24.7 GB / 0.05 GB |

| Phase (from the 2 s disk samples) | Read from D: | D: speed |
| --- | --- | --- |
| Load, before GPU upload (0–95 s) | 211.4 GB | 2.22 GB/s |
| Load, rest (95–120 s) | 36.6 GB | 1.47 GB/s |
| Prompt (120–168 s) | 67.6 GB | 1.41 GB/s |
| Generation (168–295 s) | 155.5 GB, **22.2 GB per token** | **1.22 GB/s** |

**Where the time goes:**

- **Too many bytes per token:** 22.2 GB read per generated token, against \~13 GB of 4-bit experts actually needed. RAM was full the whole time (0.15 GB free), so memory-mapped pages were evicted and read again, including the CPU-side attention weights of the 68 layers not on the GPU.
- **Disk at half speed:** 1.22 GB/s during generation, versus 2.25 GB/s measured with direct reads in Phase 1b. Page-fault reads through memory mapping do not keep the drive busy.
- **Wasted load reads:** 248 GB read while loading, at full drive speed, into 32 GB of RAM; almost none of it can still be cached when generation starts.
- **VRAM has room:** 2.2 GB unused, so more layers' attention weights can move to the GPU and out of the page cache.

These three effects (amplified reads, low drive use, wasted prefetch) are what a custom expert-streaming engine avoids, and they make the baseline case for Stage C.

**Run 4: more layers on the GPU makes almost no difference (15 Dec 2026).** Moving 4 more layers' attention weights to the GPU (`-ngl 14`) changed generation by less than 2%. The bottleneck is the memory-mapped disk path, not where attention runs.

| Measure | Run 3 (`-ngl 10`) | Run 4 (`-ngl 14`) | Change |
| --- | --- | --- | --- |
| Per new token | 18.3 s | 18.0 s | −2% |
| Prompt (5 tokens) | 47.2 s | 41.4 s | −12% |
| Load | 120.7 s | 129.9 s | +8% |
| Read from D: per generated token | 22.2 GB | 21.8 GB | −2% |
| D: speed while generating | 1.22 GB/s | 1.22 GB/s | same |
| Read from D: while loading | 248 GB | 272 GB |  |
| Peak VRAM | 5.8 GB | 6.7 GB |  |
| Output | " Paris. Distance from Paris to Lyon is" | same | identical |

**Conclusion for Stage A:** with llama.cpp, GLM-5.2 4-bit on this laptop runs at \~18 s per token, set by \~22 GB read per token at \~1.2 GB/s. Further `-ngl` tuning is not worth the time. The load modes in llama.cpp b13145 are `auto`, `mmap`, `mmap+mlock` and `dio` (DirectIO). Every mode other than memory mapping reads the CPU-side weights into RAM first, which cannot work with \~430 GB of experts and 32 GB of RAM, and mlock cannot pin 466 GB either. Memory mapping is therefore the only llama.cpp mode for this model on this laptop, and Stage A is complete.

## Stage B results: 2-bit on D: with llama.cpp

2-bit (UD-IQ2\_M) runs at 3.9 s per token on the same settings as the best 4-bit run: 4.6× faster at identical settings (4.3× against the steadier 32-token run below), not the \~1.8× its smaller size alone would give.

| Measure | 4-bit, run 4 (`-ngl 14`) | 2-bit, run 1 (`-ngl 14`) | Ratio |
| --- | --- | --- | --- |
| Model size on disk | 465.8 GB | 238.6 GB | 0.51× |
| Load | 129.9 s | 58.8 s | 0.45× |
| Prompt (5 tokens) | 41.4 s | 23.3 s | 0.56× |
| **Per new token** | **18.0 s** | **3.9 s** | **0.22×** |
| Read from D: per generated token | 21.8 GB | **5.4 GB** | 0.25× |
| D: speed while generating | 1.22 GB/s | 1.29 GB/s | \~same |
| Peak VRAM | 6.7 GB | 5.3 GB |  |
| Output after " Paris." | " Distance from Paris to Lyon is" | " Distance from Paris to Toulouse" | differs at token 6 |

**Why 2-bit gains far more than its size:** the 2-bit run read only 5.4 GB per token, less than the \~7.4 GB of 2-bit experts each token uses, so a good share of experts came from RAM. The 4-bit run read 21.8 GB per token, more than its \~13 GB of experts, so RAM was not helping at all. A likely explanation, still to be confirmed with a longer run, is a cache cliff: the 2-bit working set per token fits in the \~20 GB of RAM Windows can use as cache, so experts reused by consecutive tokens stay there; the 4-bit working set plus the CPU-side attention weights does not, so pages are evicted before they are reused. The disk speed was the same in both runs, so the gain is in bytes read, not in read speed.

**Quality:** both precisions answer " Paris." and continue with the same structure; the continuation differs at the 6th generated token (Lyon vs Toulouse). A proper quality comparison needs more prompts.

**Against prior work:** ds4 reported \~0.40 tok/s (\~2.5 s per token) at 2-bit with its own streaming engine on a 16 GB GPU, Gen4 NVMe and Linux. Stock llama.cpp on this 8 GB Windows laptop reaches 0.25 tok/s (3.9 s per token) at 2-bit. The quantizations differ (IQ2\_XXS variant vs UD-IQ2\_M), so this is indicative only.

**Run 2: 32 tokens confirm it (15 Dec 2026, `q2_D_ngl20_n32`).** Over 31 generated tokens the 2-bit model held 4.2 s per token, and read only 3.9 GB per token from D:, about half of the \~7.4 GB of experts each token uses. The cache effect is steady, not a warm-up artefact: the read rate was the same in the first and second half of generation (0.95 and 0.92 GB/s).

| Measure | 2-bit run 1 (`-ngl 14`, 8 tokens) | 2-bit run 2 (`-ngl 20`, 32 tokens) |
| --- | --- | --- |
| Per new token | 3.9 s | **4.2 s** (0.24 tok/s) |
| Read from D: per generated token | 5.4 GB | **3.9 GB** |
| D: speed while generating | 1.29 GB/s | **0.94 GB/s** |
| Load / prompt | 58.8 s / 23.3 s | 67.6 s / 20.9 s |
| Peak VRAM | 5.3 GB | 6.3 GB |

**Output (greedy, 32 tokens):** " Paris. Distance from Paris to Toulouse is approximately 588 kilometers and to Lyon is approximately 391 kilometers .There are some more cities like Bordeaux," — coherent, and both distances are close to the real straight-line figures.

**What limits 2-bit now:** not the disk's bandwidth. At 0.94 GB/s the drive is at \~40% of its measured 2.25 GB/s; reading 3.9 GB at full speed would take \~1.7 s, not 4.2 s. The rest is time spent waiting on page faults one at a time and on CPU work for IQ2 experts, without overlap between them. An engine that reads the next layer's experts while the CPU works on the current one attacks exactly this gap.

**Stage B conclusion:** with llama.cpp on this laptop, 2-bit runs at \~4 s per token against \~18 s for 4-bit. The difference is mostly a RAM cache effect: 2-bit's working set fits in the \~20 GB Windows can cache and gets reused across tokens; 4-bit's does not, and thrashes.

## Stage C: own engine, experts across C: and D:

**Step 1 — expert layout in the GGUF files (15 Dec 2026, `inspect_gguf.py`):** the experts are as large as estimated, but the always-on weights are 2–3× larger, because Unsloth's dynamic quants keep attention at high precision. Neither precision's always-on part fits in 8 GB of VRAM.

|  | 2-bit UD-IQ2\_M | 4-bit UD-Q4\_K\_M |
| --- | --- | --- |
| Files / tensors | 6 / 1,809 | 11 / 1,809 |
| Routed experts (incl. MTP layer) | 222.87 GB | 445.01 GB |
| Attention | 10.51 GB | 13.85 GB |
| Shared experts | 2.11 GB | 3.05 GB |
| Embedding + output | 1.19 GB | 1.79 GB |
| DSA indexer / dense FFN / router | 0.83 / 0.50 / 0.48 GB | 0.83 / 0.72 / 0.48 GB |
| **Always-on total (no experts, no MTP)** | **15.62 GB** (Phase 0 estimate: 6.2) | **20.73 GB** (estimate: 10.9) |
| One expert, gate + up + down | 11.3 / 13.2 / 14.7 MB (varies by layer) | 22.8 / 24.5 MB |
| **Expert bytes per token** (8 × 75 layers) | **6.86 GB** (estimate: 7.4) | **13.72 GB** (estimate: 13.0) |

**What this means for the engine budget (2-bit first):**

- **VRAM:** \~6.5 GB usable for weights holds the always-on part of roughly 35 of the 78 layers (\~0.19 GB per layer at 2-bit). The rest stays in RAM.
- **RAM:** of 31.7 GB, Windows and apps take \~7 GB and the CPU-side always-on weights \~9 GB, which leaves roughly 12–14 GB for an expert cache, about 6% of the 2-bit experts. llama.cpp's page cache already reached an implied reuse of at least 43% with a similar amount (3.9 of 6.86 GB read per token), so a cache that keeps frequently used experts should do at least as well.
- **Split across drives:** \~110 GB of experts fits on C:, which is about half of the 2-bit experts (close to an even split) and a quarter of the 4-bit ones.
- **Read pattern:** each expert is stored as three separate slices (gate, up, down) of \~4–5 MB at 2-bit, so a token needs 24 reads per layer. Phase 1b only measured 12–40 MB reads.

**Step 2 — reading real experts (15 Dec 2026, `expert_read_bench.py`, 2-bit, D: only, file cache bypassed, no expert cache):** the stored 3-slice layout reads almost as fast as one contiguous read per expert, so repacking is not needed for speed. Reading all 6.86 GB of a token's experts from D: takes 3.1 s.

| Threads | Stored layout (3 slices per expert) | One read per expert |
| --- | --- | --- |
| 4 | 1.91 GB/s, 3.59 s/token | 2.25 GB/s, 3.04 s/token |
| 8 | **2.20 GB/s, 3.12 s/token** | 2.25 GB/s, 3.04 s/token |
| 16 | 2.19 GB/s, 3.13 s/token | 2.25 GB/s, 3.05 s/token |
| 32 | 2.20 GB/s, 3.12 s/token | 2.23 GB/s, 3.07 s/token |

- **The drive is saturated:** 2.20 GB/s is the 2.25 GB/s Phase 1b measured with 22 MB reads, so 4–5 MB slices are big enough once 8 or more reads are in flight. Median 41 ms per layer.
- **Direct reads already beat llama.cpp's path:** llama.cpp moved data at 0.94 GB/s during 2-bit generation; direct reads move 2.2 GB/s from the same drive.
- **Decision:** experts on D: are read in place from the GGUF files, with 8 reader threads. Only the share placed on C: is copied, as one file of expert slices.

**Per-token estimate for 2-bit, reads only:** 3.1 s with no cache and D: alone; \~1.8 s if the RAM cache matches llama.cpp's \~43% hit rate; \~0.9 s with that cache and the experts split evenly across C: and D: (4.6 GB/s). CPU or GPU compute for the experts comes on top unless it overlaps with the reads, which is the next design question.

## Prior work to cite and beat

SSD expert streaming of GLM-5.2 on a single consumer GPU has already been published, so the write-up has to compare against it and state precisely what is new.

| Work | Hardware | Weights | Result | Method |
| --- | --- | --- | --- | --- |
| [ds4, glm-local branch](https://huggingface.co/giannisan/GLM-5.2-ds4-gguf) | RTX 4060 Ti 16 GB, 30 GB DDR5, one Gen4 x4 NVMe, Linux | UD-IQ2\_XXS variant, 196.6 GiB | \~0.40 tok/s generation (\~2.5 s per token), \~30% cache hit | Experts read per token with O\_DIRECT and io\_uring; \~20 GiB of attention and shared weights resident; popularity (LFU) RAM cache; MTP implemented, no published MTP speed |
| [llama.cpp](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b10174) | any | GGUF | baseline in Stages A–B | GLM-DSA support; NextN/MTP speculative decoding for GLM-5.2 added in release b10174 |

**What this project adds, if the measurements hold:**

- **Half the VRAM and a laptop:** 8 GB RTX 4060 Laptop, 32 GB RAM, Windows; ds4 used a 16 GB desktop card on Linux.
- **Two SSDs read at once:** measured 4.64 GB/s from two \~2.25 GB/s drives; expert placement across drives by how often each expert misses the cache.
- **Windows unbuffered I/O** in place of io\_uring, with the measured cost of not bypassing the file cache (Phase 1, run 1).
- **4-bit and 2-bit on the same machine and engine**, with speed and answer agreement side by side.
- **A target to beat:** ds4's \~2.5 s per token at 2-bit. The Stage C estimate for 2-bit across two drives is 1.4–1.6 s.

More related work (MoE offloading and expert caching papers) will be gathered for Stage D.

## Results log

One row per measured run, filled as each phase finishes. Same columns for every run so the write-up can compare them directly.

| Phase | Run | Expert precision | Experts computed on | RAM cache (GB) | Cache hit (%) | Disk read per token (s) | Total per token (s) | Prompt time (s) | Output correct? | Status |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 0 | Paper estimate | 4-bit | CPU | \~10 | 20–35 (guess) | 3.4–4.2 | 3.7–4.5 | — | — | Done |
| 1 | Disk bench (cache bypassed): D: 2.25, C: 2.4, both 4.64 GB/s; PCIe 11.5 GB/s | — | — | — | — |  |  |  |  | Done |
| 2 | llama.cpp baseline | 4-bit | CPU |  |  |  |  |  |  | Runs 3–4: 18.0–18.3 s/token, \~22 GB read/token at 1.22 GB/s, prompt 41–47 s, correct |
| 3 | glm\_run.py, CPU experts | 4-bit | CPU |  |  |  |  |  |  | Not started |
| 3 | glm\_run.py, GPU experts | 4-bit | GPU |  |  |  |  |  |  | Not started |

## Open questions

These decide the Phase 2–4 design and must be answered before Phase 1.

- [x] GPU: RTX 4060 Laptop, 8 GB.
- [x] RAM: 32 GB.
- [x] NVMe: 2 TB, PCIe 3.0 x4.
- [x] OS: Windows with WSL2.
- [ ] CPU model and core count, and the RAM type and speed?
- [ ] Free space on the NVMe, and is it also the OS drive? A 4-bit copy needs \~430 GB; adding the FP8 reference needs \~1.2 TB in total.
- [ ] Starting weights: no weights downloaded yet. Proposed: 2-bit UD-IQ2\_M first (239 GB), then 4-bit UD-Q4\_K\_M (466 GB); FP8 only if space allows.
- [ ] How will this chat reach the laptop: the Claude desktop app with a connected folder, or you running scripts and sending logs as on Kimi?
