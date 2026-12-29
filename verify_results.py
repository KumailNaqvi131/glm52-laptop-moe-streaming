"""
Recompute every reported number from the raw result files and check it against the
value written in the project doc. Prints PASS / FIX per claim and writes verified.json.
"""
import json, math, os, statistics as st

R = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "raw")
J = lambda f: json.load(open(os.path.join(R, f)))
checks, verified = [], {}


def check(name, value, claimed, tol, unit=""):
    ok = abs(value - claimed) <= tol
    checks.append((ok, name, value, claimed, unit))
    return value


# ---------------- Phase 1 run 1 (buffered; disk numbers invalid by design) ----------------
p1 = J("phase1_results_windows.json")
s = [v for _, v in p1["sustained_22MB_4thr"]]
check("P1 sustained 4-thr mean MB/s", st.mean(s), 6065, 1)
check("P1 PCIe pinned GB/s", p1["pcie"]["h2d_pinned_gbs"], 11.51, 0)
check("P1 PCIe pageable GB/s", p1["pcie"]["h2d_pageable_gbs"], 9.66, 0)
check("P1 RAM copy GB/s", p1["ram_copy_gbs"], 31.0, 0)
check("P1 seq write MB/s", p1["seq_write_mbs"], 1177, 0)
check("P1 threaded 8 MB/s", p1["threaded_22MB_mbs"]["8"], 4875, 0)
verified["phase1"] = {"pcie_pinned_gbs": 11.51, "pcie_pageable_gbs": 9.66, "ram_copy_1thr_gbs": 31.0,
                      "seq_write_D_mbs": 1177, "buffered_sustained_mean_mbs": round(st.mean(s)),
                      "gpu": "RTX 4060 Laptop 8188 MiB, PCIe gen4 x8 max",
                      "cpu": p1["inventory"]["cpu_name"], "ram_gb": p1["inventory"]["ram_total_gb"]}

# ---------------- Phase 1b (unbuffered) ----------------
b = J("phase1b_results.json")
check("P1b D 22MB best", max(b["single"]["D"]["22MB"].values()), 2293, 0)
check("P1b C 22MB best", max(b["single"]["C"]["22MB"].values()), 2423, 0)
check("P1b C 40MB best", max(b["single"]["C"]["40MB"].values()), 2585, 0)
check("P1b both best", max(b["both"].values()), 4644, 0)
dS, cS = b["sustained"]["D"], b["sustained"]["C"]
check("P1b D sustained min", min(dS), 2219, 0)
check("P1b D sustained max", max(dS), 2243, 0)
check("P1b C sustained min", min(cS), 2004, 0)
check("P1b C sustained max", max(cS), 2401, 0)
d_typ = st.mean([b["single"]["D"]["22MB"][k] for k in ("2", "4", "8", "16")])
c_typ = st.mean([b["single"]["C"]["22MB"][k] for k in ("2", "4", "8")])
check("P1b both / D-alone ratio", 4644 / d_typ, 2.05, 0.1)
verified["phase1b"] = {"D_22MB_2to16thr_mean_mbs": round(d_typ), "C_22MB_2to8thr_mean_mbs": round(c_typ),
                       "both_8plus8_mbs": 4644, "both_16plus16_mbs": 3232,
                       "C_drop_8to16thr_large_reads_mbs": [1657, 1606, 1595],
                       "D_sustained_3min_mbs": [min(dS), max(dS)], "C_sustained_3min_mbs": [min(cS), max(cS)]}

# ---------------- llama.cpp runs ----------------
def phases(r, gpu_jump_t=None):
    s = r["samples"]; t = [x["t"] for x in s]
    D = lambda i: s[i]["disk_read_bytes"]["D_lexar"] / 1e9
    at = lambda ts: min(range(len(t)), key=lambda k: abs(t[k] - ts))
    T = r["timings"]; L, P, E = T["load_ms"] / 1e3, T["prompt_ms"] / 1e3, T["eval_ms"] / 1e3
    out = {}
    for n, a, bb in [("load", 0, L), ("prompt", L, L + P), ("gen", L + P, L + P + E)]:
        i, j = at(a), at(bb)
        out[n] = {"gb": round(D(j) - D(i), 1), "gbs": round((D(j) - D(i)) / (t[j] - t[i]), 2)}
    out["gen"]["gb_per_token"] = round(out["gen"]["gb"] / T["eval_tokens"], 2)
    return out


runs = {}
for f, tag in [("q4_D_ngl10_run3.json", "A3"), ("q4_D_ngl14.json", "A4"),
               ("q2_D_ngl14.json", "B1"), ("q2_D_ngl20_n32.json", "B2")]:
    r = J(f); T = r["timings"]
    spt = T["eval_ms"] / 1e3 / T["eval_tokens"]
    ph = phases(r)
    runs[tag] = {"file": f, "ngl": r["settings"]["ngl"], "n_predict": r["settings"]["n_predict"],
                 "eval_tokens": T["eval_tokens"], "s_per_token": round(spt, 2), "tok_per_s": round(1 / spt, 4),
                 "load_s": round(T["load_ms"] / 1e3, 1), "prompt_s": round(T["prompt_ms"] / 1e3, 1),
                 "model_gb": r["model_gb"], "vram_peak_gb": round(r["peaks"]["gpu_mem_mb_max"] / 1024, 2),
                 "ram_free_min_gb": r["peaks"]["ram_available_gb_min"], "rss_peak_gb": r["peaks"]["proc_rss_gb"],
                 "D_read_total_gb": r["disk_read_gb"]["D_lexar"], "phases": ph,
                 "output": r["generated_head"].split("\n")[0].strip(), "paris": r["paris_check"]}

check("A3 s/token", runs["A3"]["s_per_token"], 18.3, 0.01)
check("A4 s/token", runs["A4"]["s_per_token"], 18.01, 0.005)
check("B1 s/token", runs["B1"]["s_per_token"], 3.9, 0.05)
check("B2 s/token", runs["B2"]["s_per_token"], 4.2, 0.01)
check("A3 gen GB/token", runs["A3"]["phases"]["gen"]["gb_per_token"], 22.2, 0.1)
check("A4 gen GB/token", runs["A4"]["phases"]["gen"]["gb_per_token"], 21.8, 0.1)
check("B1 gen GB/token", runs["B1"]["phases"]["gen"]["gb_per_token"], 5.4, 0.1)
check("B2 gen GB/token", runs["B2"]["phases"]["gen"]["gb_per_token"], 3.9, 0.1)
check("A3 gen GB/s", runs["A3"]["phases"]["gen"]["gbs"], 1.22, 0.02)
check("A4 gen GB/s", runs["A4"]["phases"]["gen"]["gbs"], 1.22, 0.02)
check("B1 gen GB/s", runs["B1"]["phases"]["gen"]["gbs"], 1.29, 0.02)
check("B2 gen GB/s", runs["B2"]["phases"]["gen"]["gbs"], 0.94, 0.02)
check("A3 load reads GB", runs["A3"]["phases"]["load"]["gb"], 248, 1)
check("A4 load reads GB", runs["A4"]["phases"]["load"]["gb"], 272, 1)
check("A4 vs A3 per-token change %", 100 * (runs["A4"]["s_per_token"] / runs["A3"]["s_per_token"] - 1), -2, 0.5)
check("A4 vs A3 prompt change %", 100 * (runs["A4"]["prompt_s"] / runs["A3"]["prompt_s"] - 1), -12, 0.5)
check("speed ratio A4/B1 (doc: 4.6x)", runs["A4"]["s_per_token"] / runs["B1"]["s_per_token"], 4.6, 0.05)
check("speed ratio A4/B2 (32-token run)", runs["A4"]["s_per_token"] / runs["B2"]["s_per_token"], 4.3, 0.05)
check("B2 drive utilisation vs 2.25 GB/s %", 100 * runs["B2"]["phases"]["gen"]["gbs"] / 2.25, 42, 1)
check("B2 time to read 3.9 GB at 2.25 GB/s", runs["B2"]["phases"]["gen"]["gb_per_token"] / 2.25, 1.7, 0.05)

# implied hit rates (all reads counted as expert reads, so these are lower bounds on expert reuse)
need = {"A": 13.72, "B": 6.86}
for tag in runs:
    gpt = runs[tag]["phases"]["gen"]["gb_per_token"]
    runs[tag]["read_vs_expert_need"] = round(gpt / need[tag[0]], 2)
check("B2 implied reuse 1 - read/need", 1 - runs["B2"]["phases"]["gen"]["gb_per_token"] / 6.86, 0.43, 0.01)
verified["llama_cpp_runs"] = runs

# ---------------- GGUF layout ----------------
ins = J("inspect_summary.json")
for m in ("UD-IQ2_M", "UD-Q4_K_M"):
    c = ins[m]["cat"]
    on = sum(v for k, v in c.items() if k not in ("routed_experts", "mtp_nextn"))
    check(f"{m} always-on = sum of categories", on, ins[m]["always_on"], 0.02)
verified["layout"] = ins

# ---------------- expert reads ----------------
e = J("expert_read_UD-IQ2_M.json")
for pat, thr, spt, gbs in e["runs"]:
    check(f"expert read {pat} {thr}thr GB/s = useful/s", e["useful_gb_per_token"] / spt, gbs, 0.01)
g8 = [x for x in e["runs"] if x[0] == "gguf" and x[1] == 8][0]
c8 = [x for x in e["runs"] if x[0] == "contig" and x[1] == 8][0]
check("contig vs gguf 8thr speedup %", 100 * (g8[2] / c8[2] - 1), 2.5, 0.2)
check("direct read vs llama.cpp B2 rate", g8[3] / runs["B2"]["phases"]["gen"]["gbs"], 2.34, 0.02)
verified["expert_reads"] = e

# ---------------- architecture ----------------
H, L, moe, E, k, mi, di, V = 6144, 78, 75, 256, 8, 2048, 12288, 154880
exp = 3 * H * mi
attn = H * 2048 + 2048 * 64 * 256 + H * (512 + 64) + 512 * 64 * (192 + 256) + 64 * 256 * H
idx = 2048 * 32 * 128 + H * 128 + H * 32
alw = L * (attn + idx) + moe * exp + 3 * 3 * H * di + 2 * V * H
check("total params B", (alw + moe * E * exp) / 1e9, 743.8, 0.1)
check("active params B", (alw + moe * k * exp) / 1e9, 41.7, 0.1)

# ---------------- output facts (2-bit continuation) ----------------
def hav(a, b):
    R_ = 6371.0
    la1, lo1, la2, lo2 = map(math.radians, (*a, *b))
    h = math.sin((la2 - la1) / 2) ** 2 + math.cos(la1) * math.cos(la2) * math.sin((lo2 - lo1) / 2) ** 2
    return 2 * R_ * math.asin(math.sqrt(h))
paris, toulouse, lyon = (48.8566, 2.3522), (43.6047, 1.4442), (45.7640, 4.8357)
verified["fact_check"] = {"paris_toulouse_km": round(hav(paris, toulouse)), "paris_lyon_km": round(hav(paris, lyon)),
                          "model_said": {"toulouse": 588, "lyon": 391}}

# ---------------- report ----------------
bad = [c for c in checks if not c[0]]
for ok, n, v, cl, u in checks:
    print(f"{'PASS' if ok else 'FIX '}  {n:45s} computed {v:10.3f}  doc {cl}")
print(f"\n{len(checks) - len(bad)}/{len(checks)} claims match the raw data")
print("fact check:", verified["fact_check"])
json.dump(verified, open(os.path.join(os.path.dirname(R), "verified.json"), "w"), indent=2)
