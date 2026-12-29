# GLM-5.2 (744B) on an 8 GB Laptop GPU: Paper Draft

Dec 15, 2026 · @SKAN

## Abstract

We run GLM-5.2, a 743.8-billion-parameter Mixture-of-Experts model with about 42 billion active parameters per token, on a consumer laptop with an 8 GB RTX 4060 Laptop GPU, 32 GB of RAM and two PCIe NVMe SSDs, under Windows. With stock llama.cpp, the routed experts streamed from SSD through memory mapping, and greedy decoding, the 4-bit model (466 GB) generates at 18.0 s per token and the 2-bit model (239 GB) at 4.2 s per token over 31 tokens, both producing correct, coherent text.

The 2-bit model is 4.3–4.6× faster although it is only half the size. Disk counters explain the gap: at 4-bit, llama.cpp reads 21.8 GB per token against 13.7 GB of experts actually used, while at 2-bit it reads 3.9 GB against 6.9 GB used, an implied expert reuse of at least 43%. We describe this as a cache cliff: the 2-bit per-token working set fits in the operating system's page cache, and the 4-bit one does not.

At 2-bit, llama.cpp keeps the SSD at 42% of its measured bandwidth. Direct, cache-bypassing reads of the real expert slices reach 2.20 GB/s from one drive (2.34× llama.cpp's rate), and two drives together reach 4.64 GB/s. We also show that buffered benchmarks overstate SSD speed for this workload by up to 2.7×. All measurements, scripts and raw logs are released. This is a preliminary measurement study; the expert-streaming engine these results motivate is work in progress.

## 1. Introduction

Open-weight frontier models now exceed the memory of any single consumer machine by an order of magnitude. GLM-5.2 has 743.8 B parameters; even at 2 bits per weight it occupies 239 GB, against 8 GB of VRAM and 32 GB of RAM on the laptop studied here. Mixture-of-Experts (MoE) sparsity is what makes such a model runnable at all: each token uses 8 of 256 routed experts per layer, so only 6.9 GB (2-bit) or 13.7 GB (4-bit) of expert weights are needed per token. Those bytes must come from SSD, and how quickly and how often they are read sets the speed.

This paper measures that path end to end on one consumer laptop, without new hardware, and reports what limits it. The contributions are:

1. **Feasibility on an 8 GB laptop GPU.** GLM-5.2 runs at 4-bit and 2-bit with stock llama.cpp, giving correct and coherent output at 18.0 and 4.2 s per token.
2. **A read-level account of llama.cpp's memory-mapped path on Windows.** At 4-bit it reads 1.6× more than the experts it needs; at 2-bit it reads less than it needs but uses only 42% of the drive's bandwidth; loading reads 248–272 GB that the 32 GB of RAM cannot keep.
3. **A cache cliff between precisions.** Halving the bytes per weight cuts the time per token by 4.3–4.6×, because the smaller working set fits in the page cache and is reused across tokens.
4. **A storage characterisation for expert streaming.** Buffered benchmarks overstate SSD speed by up to 2.7×; with the cache bypassed, the 4–5 MB expert slices as stored in GGUF saturate the drive at 8 concurrent reads, within 2.5% of contiguous reads; two SSDs read in parallel give 2.05× one drive.
5. **Open measurement tools and raw data**, including per-run disk, memory and VRAM logs, and a GGUF expert-layout inspector.

These results define the target for an expert-streaming engine that reads experts directly from both SSDs and overlaps reads with compute; Section 7 describes it.

## 2. Background and related work

**GLM-5.2.** GLM-5.2 is an MIT-licensed MoE model from Z.ai \[1, 2\]. It has 78 transformer layers: 3 with dense feed-forward blocks and 75 MoE layers, each with 256 routed experts and one shared expert, of which 8 routed experts are selected per token by sigmoid scores. Attention uses multi-head latent attention with low-rank query and key/value projections (q rank 2048, kv rank 512, 64 heads) and DeepSeek-style sparse attention (DSA) with an indexer. A further NextN layer supports multi-token prediction (MTP). From the configuration we compute 743.8 B parameters in total and 41.7 B active per token, matching the published 744 B / 40 B. One routed expert has 37.7 M parameters.

**Expert offloading.** Running MoE models beyond accelerator memory by moving experts on demand is an established line of work. Eliseev and Mazur \[3\] offload Mixtral experts with an LRU expert cache and speculative expert loading, and observe that experts are reused between adjacent tokens. Fiddler \[4\] shows that, at small batch sizes, executing experts on the CPU beats copying their weights to the GPU. KTransformers \[5\] builds a CPU/GPU hybrid system for very large MoE models such as the 671 B DeepSeek-V3, with optimized CPU kernels and asynchronous scheduling. These systems assume the weights fit in host RAM. LLM in a flash \[6\] addresses models larger than DRAM by reading parameters from flash, reducing the bytes read and making reads larger and more sequential.

**SSD streaming of GLM-5.2.** The closest prior work is the glm-local branch of the ds4 engine \[7\], which streams GLM-5.2 experts from SSD with direct I/O through io\_uring and a popularity-based host expert cache. It reports about 0.40 tokens/s (\~2.5 s per token) at 2 bits on an RTX 4060 Ti 16 GB with 30 GB DDR5 and one Gen4 NVMe under Linux, with a \~30% cache hit rate. Our setup has half the VRAM, a laptop, Windows, a Gen3 SSD and a different 2-bit quantization, so the figures are indicative, not a controlled comparison.

**llama.cpp.** llama.cpp \[8\] runs GGUF models on CPU and GPU, supports GLM-5.2's architecture (GLM-DSA), and can keep routed-expert tensors on the CPU while placing other layers on the GPU. By default it memory-maps the model files and lets the operating system page weights in on demand; we use it as the baseline.

## 3. Experimental setup

All experiments ran on one laptop, unmodified, between 10 and 15 December 2026.

| Component | Specification |
| --- | --- |
| CPU | Intel Core i9-13900HX, 24 cores (8 P + 16 E), 32 threads |
| RAM | 2 × 16 GB DDR5-5600 (31.7 GB usable) |
| GPU | NVIDIA RTX 4060 Laptop, 8 GB (8188 MiB), PCIe 4.0 x8, driver 610.91 |
| SSD "D:" (model drive) | Lexar NM620 2 TB, PCIe 3.0 x4 |
| SSD "C:" (system drive) | KIOXIA BG5 (KBG50ZNV1T02) 1 TB |
| OS | Windows 11, build 26300 |
| Software | llama.cpp build b13145 (Windows CUDA 13.5); Python 3.12.16; PyTorch 2.15.0 (CUDA 13.2) for the PCIe test |

**Weights.** Unsloth's dynamic GGUF quantizations of GLM-5.2 \[9\]: UD-Q4\_K\_M ("4-bit", 465.8 GB in 11 files) and UD-IQ2\_M ("2-bit", 238.6 GB in 6 files), both stored on D:. We parsed the GGUF headers to size each tensor group (Table 1). In both files the attention weights are kept at higher precision than the experts, so the non-expert ("always-on") weights are 15.6 GB and 20.7 GB, more than the 8 GB of VRAM.

*Table 1. Bytes per tensor group, from the GGUF headers.*

|  | 2-bit (UD-IQ2\_M) | 4-bit (UD-Q4\_K\_M) |
| --- | --- | --- |
| Routed experts, all layers incl. MTP | 222.87 GB | 445.01 GB |
| Always-on weights (excl. MTP) | 15.62 GB | 20.72 GB |
| of which attention | 10.51 GB | 13.85 GB |
| One expert (gate + up + down) | 11.3–14.7 MB | 22.8–24.5 MB |
| Expert bytes per token (8 × 75 layers) | 6.86 GB | 13.72 GB |

**llama.cpp runs.** Prompt "The capital of France is", greedy decoding, seed 0, context 4096, 16 CPU threads, non-interactive mode (`-no-cnv`). All routed-expert tensors are kept on the CPU (`-ot ...exps=CPU`); the other weights of the first N layers go on the GPU (`-ngl N`). Model files are memory-mapped, llama.cpp's default. A wrapper script records llama.cpp's own timings and samples, every \~2 s, the bytes read from each physical disk, free RAM, the process's resident memory and GPU memory. We split disk reads into load, prompt and generation phases using llama.cpp's phase durations; with 2 s sampling, per-phase figures are accurate to a few percent.

**Storage measurements.** All reported SSD speeds use unbuffered reads (`FILE_FLAG_NO_BUFFERING`), one file handle per thread, and random sector-aligned offsets, over a 48 GB test file on D: and a 16 GB one on C:. The expert-read benchmark reads the real expert slices at the offsets found in the GGUF headers: per simulated token, 8 random experts in each of the 75 MoE layers, one layer at a time, over 6 tokens.

**Repetitions.** Each configuration was run once. Generation runs cover 7 tokens, except one 2-bit run of 31 tokens. We report this as a limitation (Section 6).

## 4. Results

### 4.1 Storage: what the drives can deliver

With the OS cache bypassed, each SSD delivers about 2.2–2.4 GB/s on expert-sized random reads, and the two together deliver 4.64 GB/s.

*Table 2. Unbuffered random reads.*

|  | D: Lexar NM620 | C: KIOXIA BG5 | Both at once |
| --- | --- | --- | --- |
| 22 MB reads, 1 thread | 2.10 GB/s | 2.18 GB/s |  |
| 22 MB reads, best | 2.29 GB/s (16 threads) | 2.42 GB/s (2 threads) | 4.64 GB/s (8 + 8 threads) |
| 3-minute sustained, 8 threads | 2.22–2.24 GB/s | 2.00–2.40 GB/s |  |
| Large reads at 8–16 threads | unchanged | falls to \~1.6 GB/s | 3.23 GB/s (16 + 16) |

Neither drive slowed down over the sustained runs. The KIOXIA drive loses about a third of its speed when 8–16 large reads are in flight, so its reader pool must stay small.

**Buffered benchmarks mislead.** Our first benchmark read through the normal Windows file API right after writing its 48 GB test file. Four threads then appeared to sustain 6.06 GB/s for 10 minutes on D:, above the \~3.9 GB/s a PCIe 3.0 x4 link can carry, because part of the file stayed in the page cache. Against the true 2.22–2.24 GB/s, that overstates the drive by 2.7×. Storage results for weight streaming must therefore be measured with the cache bypassed.

**Real expert slices read as fast as large blocks.** In GGUF each expert is stored as three slices (gate, up, down), 4–5 MB each at 2-bit, in separate tensors. Reading one token's 6.86 GB of experts as stored, with 8 or more reads in flight, reaches 2.20 GB/s (3.12 s per token), within 2.5% of reading the same bytes as one contiguous block per expert (2.25 GB/s, 3.04 s). Repacking experts is therefore not needed for read speed on this drive.

*Table 3. Reading one token's 2-bit experts from D: (8 per layer × 75 layers, layer by layer, no expert cache).*

| Concurrent reads | As stored (3 slices per expert) | Contiguous (1 read per expert) |
| --- | --- | --- |
| 4 | 1.91 GB/s, 3.59 s | 2.25 GB/s, 3.04 s |
| 8 | 2.20 GB/s, 3.12 s | 2.25 GB/s, 3.04 s |
| 16 | 2.19 GB/s, 3.13 s | 2.25 GB/s, 3.05 s |
| 32 | 2.20 GB/s, 3.12 s | 2.23 GB/s, 3.07 s |

### 4.2 llama.cpp baselines

Stock llama.cpp runs both precisions correctly. The 4-bit model takes 18.0 s per token; the 2-bit model 3.9–4.2 s.

*Table 4. llama.cpp generation on D:, experts on the CPU.*

| Run | Precision | `-ngl` | Tokens | Load | Prompt (5 tok.) | Per token | Read from D: per token | D: rate in generation | Peak GPU memory (MiB) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| A3 | 4-bit | 10 | 7 | 120.7 s | 47.2 s | 18.30 s | 22.2 GB | 1.22 GB/s | 5,812 |
| A4 | 4-bit | 14 | 7 | 129.9 s | 41.4 s | 18.01 s | 21.8 GB | 1.22 GB/s | 6,736 |
| B1 | 2-bit | 14 | 7 | 58.8 s | 23.3 s | 3.94 s | 5.4 GB | 1.29 GB/s | 5,269 |
| B2 | 2-bit | 20 | 31 | 67.6 s | 20.9 s | 4.20 s | 3.9 GB | 0.94 GB/s | 6,313 |

GPU memory is the whole-device figure from nvidia-smi and includes 436–728 MiB already in use by the desktop before each run.

All four runs answer " Paris." Both 4-bit runs continue " Distance from Paris to Lyon is"; both 2-bit runs continue " Distance from Paris to Toulouse", and the 31-token run gives 588 km to Toulouse and 391 km to Lyon, which equal the great-circle distances. Placing more layers' attention on the GPU barely matters: going from `-ngl 10` to 14 at 4-bit changes the per-token time by −1.6% and the prompt time by −12%.

**Loading wastes reads.** During loading, before any token is computed, llama.cpp read 248 GB (A3) and 272 GB (A4) from D: at up to 2.2 GB/s, into 32 GB of RAM. Little of it can still be cached when generation begins.

### 4.3 The cache cliff

At identical settings (A4 vs B1), halving the bytes per weight makes generation 4.57× faster; against the longer 2-bit run (B2) the ratio is 4.29×. A size-proportional model would predict about 2×. The difference is in bytes read, not in read speed: the drive ran at 1.22–1.29 GB/s in all of A3, A4 and B1.

*Table 5. Bytes read per generated token against expert bytes needed.*

|  | 4-bit (A4) | 2-bit (B2) |
| --- | --- | --- |
| Expert bytes needed per token | 13.72 GB | 6.86 GB |
| Bytes read from D: per token | 21.8 GB | 3.9 GB |
| Read ÷ needed | 1.59 | 0.57 |

At 4-bit, llama.cpp reads more than the experts it uses: with RAM full (minimum free memory 0.0–0.05 GB), pages are evicted before reuse, including the CPU-side attention weights of layers not on the GPU. At 2-bit it reads less than it uses, so at least 43% of each token's expert bytes came from RAM. The 2-bit read rate was the same in the first and second half of the 31-token run (0.95 and 0.92 GB/s), so the reuse is steady, not a warm-up effect. We interpret this as a cliff: the 2-bit per-token working set fits in the 18–23 GB of RAM that was free before each run and that the OS can use as cache, and the 4-bit one, with the always-on weights competing for the same RAM, does not. Locating the cliff precisely needs runs at intermediate cache sizes.

### 4.4 What limits the 2-bit run

In run B2 the drive delivered 0.94 GB/s during generation, 42% of its measured 2.25 GB/s. Reading the 3.9 GB per token at full speed would take 1.7 s, not 4.2 s. The remaining time is spent on page faults served one at a time and on CPU work for the IQ2 experts, with little overlap between the two. Direct reads of the same expert slices reach 2.20 GB/s, 2.34× the rate llama.cpp achieved, which bounds what a streaming engine can gain from I/O alone on one drive.

## 5. Discussion

**Precision choice is a memory-hierarchy decision.** On this machine the 2-bit model is not just smaller but in a different regime: its working set is partly served from RAM. When the hardware is fixed, the useful question is which precision fits the cache, not only which precision preserves quality. Unsloth reports its dynamic 4- and 5-bit quantizations of this model to be close to lossless \[9\]; we have not measured the quality cost of 2-bit beyond agreement on short outputs.

**Memory mapping is the wrong interface for this workload on Windows.** It made a 466 GB model run in 32 GB of RAM with no extra code, which is valuable. But it issues reads one page fault at a time, cannot be told which pages matter, reads large amounts while loading that are evicted before use, and lets always-on weights and experts evict each other. The 2.34× gap between llama.cpp's read rate and direct reads of the same expert slices is the cost of that interface on one drive. llama.cpp b13145 offers other load modes (DirectIO, no mmap, mlock), but by their description they load the CPU-side weights into RAM, which 32 GB cannot hold; we did not test them.

**Two drives help only an engine that uses them.** The second SSD doubles available read bandwidth (4.64 GB/s), but a page-fault-driven reader working through one layer at a time would rarely keep both busy. Splitting experts across drives therefore belongs in an engine with its own reader threads per drive.

**Placement of attention matters little.** Moving four more layers' attention to the GPU changed the 4-bit per-token time by 1.6%. As long as experts dominate the bytes read, VRAM is better spent on whatever reduces expert reads.

## 6. Limitations

- **Single runs, short generations.** Each configuration ran once; three of four generation runs cover 7 tokens. Run-to-run variance is unknown.
- **One prompt.** All runs use one short factual prompt. Expert reuse, and so the cache effect, may differ for longer or more varied text, and for longer contexts where the DSA sparse attention matters.
- **Implied, not measured, reuse.** Expert reuse is inferred from total bytes read; reads of always-on weights are counted as expert reads, so the 43% figure is a lower bound. Direct measurement needs routing logs.
- **Quality.** Only greedy agreement on a short continuation was checked; no perplexity or task benchmarks.
- **Different quantizations.** The 2-bit and 4-bit files are separate Unsloth recipes with different per-layer precisions, not one recipe at two bit widths.
- **Comparison with ds4.** Hardware, OS and 2-bit quantization all differ, so the comparison is indicative only.
- **Projections.** Speeds given for the planned engine are estimates from measured components, not measurements.

## 7. Planned work: an expert-streaming engine

The measurements point to an engine with four properties, now under construction:

1. **Direct expert reads.** Each expert's three slices are read with unbuffered I/O at the offsets recorded from the GGUF headers, 8 reads in flight per drive (2–4 on the KIOXIA drive). No repacking is needed on D:.
2. **Two-drive placement.** About 110 GB of experts fit on C:, close to half of the 2-bit experts and a quarter of the 4-bit ones. The experts that miss the cache most often go to C:, chosen from routing logs, so both drives stay busy.
3. **An explicit expert cache in RAM.** After the always-on weights that do not fit in VRAM (about 9 GB at 2-bit), roughly 12–14 GB of RAM remains for experts. Unlike the OS page cache, it holds only experts and can use a frequency-based policy.
4. **Overlap.** The next layer's experts are read while the current layer computes, so I/O and compute run in parallel instead of in turn.

**Projected per-token read time at 2-bit**, from the measured components: 3.1 s with no cache on D: alone; about 1.8 s if the cache matches llama.cpp's implied reuse; about 0.9 s with that cache and experts split across both drives. Whether compute can be hidden under these reads is the open question; the IQ2 expert arithmetic will run either on the CPU or on the GPU after a PCIe copy (about 0.6 s per token at the measured 11.5 GB/s), and both options will be measured.

**Further experiments planned:** repeat runs for variance; more and longer prompts; routing logs to measure expert reuse directly; quality metrics (next-token agreement, KL divergence and perplexity against a higher-precision reference); and MTP speculative decoding, which llama.cpp now supports for GLM-5.2 \[8\].

## 8. Reproducibility

All scripts are single Python files with no dependencies beyond the listed packages; each writes a JSON result.

| Script | Purpose | Output |
| --- | --- | --- |
| `check_env.py` | Verifies packages, CUDA and tools | `env_check.json` |
| `phase1_bench.py` | Inventory, PCIe and RAM bandwidth (its disk figures are buffered and not used) | `phase1_results_windows.json` |
| `phase1b_disk.py` | Unbuffered SSD reads, per drive and both at once | `phase1b_results.json` |
| `phase2_llama.py` | Runs llama.cpp and logs timings, per-disk reads, RAM and GPU memory | `runs/<tag>/result.json` |
| `inspect_gguf.py` | Tensor and per-expert byte layout from GGUF headers | `layout/<model>/` |
| `expert_read_bench.py` | Unbuffered reads of real expert slices, as stored vs contiguous | `bench/expert_read_<model>.json` |
| `verify_results.py` | Recomputes every number in this paper from the raw files | `verified.json` |

**Environment:** conda env, Python 3.12.16; PyTorch 2.15.0 installed from the CUDA 13.2 wheel index (`pip install torch==2.15.0 --index-url https://download.pytorch.org/whl/cu132`; a plain `pip install` on Windows gives a CPU-only build); exact package versions in `requirements.lock.txt`. llama.cpp release b13145, Windows CUDA 13.5 build plus its CUDA runtime archive.

**Example run** (Table 4, B2):

```
python phase2_llama.py --tag q2_D_ngl20_n32 --llama-dir <llama.cpp> --model <UD-IQ2_M>/GLM-5.2-UD-IQ2_M-00001-of-00006.gguf --ngl 20 --n-predict 32
```

**Pitfalls met, for anyone repeating this:**

- GLM-5.2's GGUF carries a chat template, so llama.cpp enters interactive chat mode, answers once and waits for input indefinitely unless `-no-cnv` is passed.
- Hugging Face's Xet download backend failed after about an hour with an expired storage token (HTTP 401); `HF_HUB_DISABLE_XET=1` and a retry loop completed both downloads.
- While `hf` downloads, unfinished files live under `<local-dir>/.cache/huggingface/download/` and Windows shows stale sizes for files still being written; drive free space is the reliable progress measure.
- Buffered disk benchmarks overstate SSD speed for this workload (Section 4.1).

## References

1. Z.ai. [GLM-5.2 model card and weights](https://huggingface.co/zai-org/GLM-5.2). Hugging Face, 2026.
2. SemiAnalysis InferenceX. [GLM-5.2 / GLM-5.3 architecture summary from the released config](https://inferencex.semianalysis.com/zh/model/glm-5-2). 2026.
3. A. Eliseev and D. Mazur. [Fast Inference of Mixture-of-Experts Language Models with Offloading](https://arxiv.org/abs/2312.17238). arXiv:2312.17238, 2023.
4. K. Kamahori, T. Tang, Y. Gu, K. Zhu and B. Kasikci. [Fiddler: CPU-GPU Orchestration for Fast Inference of Mixture-of-Experts Models](https://arxiv.org/abs/2402.07033). ICLR 2025; arXiv:2402.07033.
5. H. Chen, W. Xie, B. Zhang et al. [KTransformers: Unleashing the Full Potential of CPU/GPU Hybrid Inference for MoE Models](https://madsys.cs.tsinghua.edu.cn/publication/ktransformers-unleashing-the-full-potential-of-cpu/gpu-hybrid-inference-for-moe-models/). SOSP 2025.
6. K. Alizadeh, I. Mirzadeh, D. Belenko et al. [LLM in a flash: Efficient Large Language Model Inference with Limited Memory](https://arxiv.org/abs/2312.11514). ACL 2024; arXiv:2312.11514.
7. [GLM-5.2 GGUF for ds4, with notes on the glm-local branch (CUDA, SSD expert streaming)](https://huggingface.co/giannisan/GLM-5.2-ds4-gguf). Hugging Face, 2026.
8. ggml-org. llama.cpp; [release b10174 adding NextN/MTP speculative decoding for GLM-5.2](https://newreleases.io/project/github/ggml-org/llama.cpp/release/b10174). 2026.
9. Unsloth. [GLM-5.2 GGUF quantizations](https://huggingface.co/unsloth/GLM-5.2-GGUF) and [quantization KL-divergence notes](https://huggingface.co/unsloth/GLM-5.2-GGUF/discussions/3). Hugging Face, 2026.
