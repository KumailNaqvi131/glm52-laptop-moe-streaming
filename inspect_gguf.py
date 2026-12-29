"""
Stage C, step 1: map where every tensor, and every single expert, sits inside a split GGUF.

Reads only the GGUF headers (a few MB per file), never the weights, so it runs in seconds
and does not disturb the page cache. No dependencies beyond the standard library.

For each model folder it writes, next to this script, under layout/<folder name>/:
  tensors.csv        every tensor: file, name, layer, category, type, shape, absolute offset, bytes
  experts.csv        per layer and projection (gate/up/down): file, offset of expert 0,
                     bytes per expert (expert e starts at offset + e * bytes_per_expert)
  summary.json       totals by category, per-layer expert bytes, bytes per token, type histogram

Usage (glm-env, from D:\\glm_5.2):
  python inspect_gguf.py D:\\models\\GLM-5.2-GGUF\\UD-IQ2_M D:\\models\\GLM-5.2-GGUF\\UD-Q4_K_M
"""
import csv, json, os, re, struct, sys
from collections import Counter, defaultdict

# ggml type id -> (name, elements per block, bytes per block)
GGML = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 9: ("Q8_1", 32, 36),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
    16: ("IQ2_XXS", 256, 66), 17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98),
    19: ("IQ1_S", 256, 50), 20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110),
    22: ("IQ2_S", 256, 82), 23: ("IQ4_XS", 256, 136), 24: ("I8", 1, 1), 25: ("I16", 1, 2),
    26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8), 29: ("IQ1_M", 256, 56),
    30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66), 39: ("MXFP4", 32, 17),
}
VSIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
VFMT = {0: "<B", 1: "<b", 2: "<H", 3: "<h", 4: "<I", 5: "<i", 6: "<f", 7: "<?", 10: "<Q", 11: "<q", 12: "<d"}


class Reader:
    def __init__(self, f):
        self.f = f

    def take(self, fmt):
        n = struct.calcsize(fmt)
        return struct.unpack(fmt, self.f.read(n))[0]

    def string(self):
        n = self.take("<Q")
        return self.f.read(n).decode("utf-8", "replace")

    def value(self, vtype):
        if vtype == 8:
            return self.string()
        if vtype == 9:
            etype, n = self.take("<I"), self.take("<Q")
            if etype in VSIZE and n > 64:          # long numeric arrays (e.g. token scores): skip
                self.f.seek(VSIZE[etype] * n, 1)
                return f"<array of {n}>"
            if etype == 8 and n > 64:              # long string arrays (vocabulary): skip
                for _ in range(n):
                    self.f.seek(self.take("<Q"), 1)
                return f"<array of {n} strings>"
            return [self.value(etype) for _ in range(n)]
        return self.take(VFMT[vtype])


def read_header(path):
    with open(path, "rb") as f:
        r = Reader(f)
        if f.read(4) != b"GGUF":
            raise ValueError(f"{path} is not a GGUF file")
        version, n_tensors, n_kv = r.take("<I"), r.take("<Q"), r.take("<Q")
        kv = {}
        for _ in range(n_kv):
            key = r.string()
            kv[key] = r.value(r.take("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = r.string()
            dims = [r.take("<Q") for _ in range(r.take("<I"))]
            ttype, off = r.take("<I"), r.take("<Q")
            tensors.append({"name": name, "dims": dims, "type_id": ttype, "rel_offset": off})
        align = int(kv.get("general.alignment", 32))
        pos = f.tell()
        data_start = (pos + align - 1) // align * align
        size = os.fstat(f.fileno()).st_size
    return {"version": version, "kv": kv, "tensors": tensors, "data_start": data_start, "file_size": size}


def tensor_bytes(t):
    n = 1
    for d in t["dims"]:
        n *= d
    info = GGML.get(t["type_id"])
    if not info:
        return None
    _, blk, bpb = info
    return n // blk * bpb


def categorize(name):
    m = re.match(r"blk\.(\d+)\.(.+)", name)
    layer = int(m.group(1)) if m else None
    rest = m.group(2) if m else name
    if "_exps" in rest:
        cat = "routed_experts"
    elif "_shexp" in rest:
        cat = "shared_expert"
    elif rest.startswith("indexer"):
        cat = "dsa_indexer"
    elif rest.startswith("attn") and "norm" not in rest:
        cat = "attention"
    elif rest.startswith("ffn_gate_inp") or rest.startswith("exp_probs"):
        cat = "router"
    elif rest.startswith("ffn_") and m:
        cat = "dense_ffn"
    elif "norm" in rest:
        cat = "norms"
    elif rest.startswith("nextn"):
        cat = "mtp_nextn"
    elif name in ("token_embd.weight", "output.weight"):
        cat = "embed_output"
    else:
        cat = "other"
    return layer, cat


def inspect(folder):
    files = sorted(f for f in os.listdir(folder) if f.endswith(".gguf"))
    if not files:
        sys.exit(f"No .gguf files in {folder}")
    rows, warnings, meta = [], [], {}
    for fname in files:
        path = os.path.join(folder, fname)
        h = read_header(path)
        if not meta:
            meta = {k: v for k, v in h["kv"].items() if not str(v).startswith("<array")}
        ts = sorted(h["tensors"], key=lambda t: t["rel_offset"])
        data_len = h["file_size"] - h["data_start"]
        for i, t in enumerate(ts):
            nxt = ts[i + 1]["rel_offset"] if i + 1 < len(ts) else data_len
            gap = nxt - t["rel_offset"]                  # bytes up to the next tensor (includes padding)
            nb = tensor_bytes(t)
            if nb is None:
                nb = gap
                warnings.append(f"{t['name']}: unknown type id {t['type_id']}, size taken from offsets")
            elif nb > gap:
                warnings.append(f"{t['name']}: computed {nb} bytes > space {gap} bytes")
            layer, cat = categorize(t["name"])
            rows.append({"file": fname, "name": t["name"], "layer": layer, "category": cat,
                         "type": GGML.get(t["type_id"], (f"id{t['type_id']}",))[0],
                         "shape": "x".join(map(str, t["dims"])),
                         "abs_offset": h["data_start"] + t["rel_offset"], "bytes": nb})

    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "layout", os.path.basename(folder.rstrip("\\/")))
    os.makedirs(out, exist_ok=True)
    with open(os.path.join(out, "tensors.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(rows)

    experts, per_layer = [], defaultdict(int)
    n_expert_used = None
    for k, v in meta.items():
        if k.endswith(".expert_used_count"):
            n_expert_used = int(v)
    for r in rows:
        if r["category"] != "routed_experts":
            continue
        dims = [int(d) for d in r["shape"].split("x")]
        n_exp = dims[-1]                                  # experts are the slowest dimension
        proj = re.search(r"ffn_(gate_up|gate|up|down)_exps", r["name"]).group(1)
        experts.append({"layer": r["layer"], "proj": proj, "type": r["type"], "file": r["file"],
                        "expert0_offset": r["abs_offset"], "bytes_per_expert": r["bytes"] // n_exp,
                        "n_expert": n_exp})
        per_layer[r["layer"]] += r["bytes"] // n_exp
    with open(os.path.join(out, "experts.csv"), "w", newline="") as f:
        if experts:
            w = csv.DictWriter(f, fieldnames=list(experts[0].keys())); w.writeheader(); w.writerows(experts)

    by_cat = Counter()
    for r in rows:
        by_cat[r["category"]] += r["bytes"]
    types = Counter((r["category"], r["type"]) for r in rows)
    k = n_expert_used or 8
    mtp_layers = {r["layer"] for r in rows if r["category"] == "mtp_nextn"}
    main_layers = {l: b for l, b in per_layer.items() if l not in mtp_layers}
    always_on = sum(b for c, b in by_cat.items() if c not in ("routed_experts", "mtp_nextn"))
    summary = {
        "folder": folder, "files": files, "tensors": len(rows),
        "metadata": {k2: v for k2, v in meta.items() if any(s in k2 for s in (
            "architecture", "block_count", "expert", "embedding_length", "file_type", "split", "nextn"))},
        "gb_by_category": {c: round(b / 1e9, 3) for c, b in by_cat.most_common()},
        "always_on_gb_excluding_mtp": round(always_on / 1e9, 2),
        "experts_used_per_token": k,
        "moe_layers_in_main_model": len(main_layers),
        "mtp_layers_skipped": sorted(mtp_layers),
        "bytes_per_expert_triple_by_layer_mb": {l: round(b / 1e6, 2) for l, b in sorted(main_layers.items())},
        "expert_gb_per_token": round(k * sum(main_layers.values()) / 1e9, 2),
        "types": [{"category": c, "type": t, "tensors": n} for (c, t), n in types.most_common()],
        "warnings": warnings[:50],
    }
    with open(os.path.join(out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print(f"\n== {folder}")
    print(f"{len(files)} files, {len(rows)} tensors -> {out}")
    for c, b in by_cat.most_common():
        print(f"  {c:16s} {b / 1e9:8.2f} GB")
    print(f"  always-on (no routed experts, no MTP): {summary['always_on_gb_excluding_mtp']} GB")
    sizes = sorted(set(round(b / 1e6, 1) for b in main_layers.values()))
    print(f"  MoE layers: {len(main_layers)}, one expert (gate+up+down): {sizes} MB")
    print(f"  expert bytes per token ({k} experts x {len(main_layers)} layers): {summary['expert_gb_per_token']} GB")
    if warnings:
        print(f"  {len(warnings)} warnings (see summary.json)")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    for folder in sys.argv[1:]:
        inspect(folder)
