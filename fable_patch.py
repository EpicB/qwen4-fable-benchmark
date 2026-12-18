"""Splice a LoRA fine-tune of Qwen4-35B-A3B into the published one-copy NVFP4 pack.

    python -I fable_patch.py BASE.basalt CKPT_DIR OUT.basalt [CONVERT_DIR]

CKPT_DIR: config.json, adapter_config.json and only the BF16 shards that hold the LoRA's target tensors. Every
dense_i8 / hc_fp8 / dense-pool tensor those shards hold is re-rounded with the converter's own code. A tensor the
LoRA did not target must come out byte-identical to BASE's (that is the check); if one does not, nothing is written.
Experts, n-gram table, embedding, head, drafters and vision stay BASE's bytes (the LoRA never touched them).
"""
import hashlib, json, re, shutil, sys
from pathlib import Path

base, ckdir, out = sys.argv[1:4]
conv = Path(sys.argv[4] if len(sys.argv) > 4 else Path.home() / "basalt/src-v0.7.3/tools/convert")
sys.path[:0] = [str(conv), str(conv.parent)]
import numpy as np                                    # noqa: E402
import checkpoint as C                                # noqa: E402
import model_sections as S                            # noqa: E402
from model_file import ModelFile, HEADER, ENTRY, COPY_CHUNK   # noqa: E402

m = ModelFile(base)
meta = json.loads(m.read("meta"))
target = re.compile(json.loads((Path(ckdir) / "adapter_config.json").read_text())["target_modules"])
ck = C.Checkpoint(ckdir)
dense = C.CheckpointDense(ck, require_complete=False)
di8 = C.DenseInt8(dense, meta["dense_i8"]["scale"])


def hc_source(g):
    """hc_fp8 name -> checkpoint name (HcFp8's mapping, inverted)."""
    if x := re.fullmatch(r"blk\.(\d+)\.hc_(attn|ffn)_(down|up)\.weight", g):
        hf = "attn" if x[2] == "attn" else "mlp"
        return f"model.language_model.layers.{x[1]}.{hf}_hyper_connection.input_mix_weight_{x[3]}.weight"
    if x := re.fullmatch(r"output_hc_(down|up)\.weight", g):
        return f"model.language_model.hyper_connection_mixer.input_mix_weight_{x[1]}.weight"
    if g.startswith("mtp.hyper_connection_mixer."):
        return g
    return "mtp.layers.0." + g[len("mtp."):]


def plan():
    """(section, checkpoint source, [(offset in section, new bytes)]) for every tensor the shards can rebuild."""
    scale_t = np.dtype(C.I8_SCALE_TYPES[meta["dense_i8"]["scale"]]).newbyteorder("<")
    for name, rec in meta["dense_i8"]["tensors"].items():
        if name not in di8.tensors:
            continue
        mine = di8.tensors[name]
        assert (mine["in"], mine["out"]) == (rec["in"], rec["out"]), name
        parts = [C._i8_job(j) for j in di8.jobs(rec["in"], rec["out"], ("gguf", name))]
        codes = b"".join(p[0] for p in parts)
        sc = np.concatenate([p[1] for p in parts]).astype(scale_t).tobytes()
        yield "dense_i8", dense.tensors[name].src, [(rec["offset"], codes), (rec["scales_offset"], sc)]
    for g, rec in meta["hc_fp8"]["tensors"].items():
        src = hc_source(g)
        if src not in ck.t:
            continue
        p, o, dt, shape, _ = ck.t[src]
        assert dt == "BF16" and shape == [rec["rows"], rec["cols"]], g
        s = {"kind": "bf16", "path": str(p), "off": o}
        parts = [C._fp8_job((s, rec["cols"], rec["rows"], r, min(4096, rec["rows"] - r)))
                 for r in range(0, rec["rows"], 4096)]
        sc = np.concatenate([x[1] for x in parts]).astype("<u2").tobytes()
        yield "hc_fp8", src, [(rec["codes"], b"".join(x[0] for x in parts)), (rec["scales"], sc)]
    for line in m.read("dense.index").decode().splitlines():
        r = line.split()
        if not r or r[0].startswith("#") or r[0] not in dense.tensors or int(r[4]) == 0:
            continue
        if dense.tensors[r[0]].type_name not in ("F32", "F16", "BF16"):
            continue
        b = dense.bytes(r[0]).tobytes()
        assert len(b) == int(r[4]), r[0]
        yield "dense", dense.tensors[r[0]].src, [(int(r[3]), b)]


patches, seen, changed, same = [], set(), [], []
with open(base, "rb") as f:
    for sec, src, parts in plan():
        off0 = m.section(sec)[0]
        diff = False
        for off, new in parts:
            f.seek(off0 + off)
            if f.read(len(new)) != new:
                diff = True
                patches.append((off0 + off, new))
        seen.add(src)
        (changed if diff else same).append((sec, src))

is_target = lambda src: bool(target.fullmatch(src.removesuffix(".weight")))
bad = [(s, n) for s, n in changed if not is_target(n)]
print(f"rebuilt {len(changed) + len(same)} tensors: {len(changed)} changed, {len(same)} byte-identical")
for sec in ("dense_i8", "hc_fp8", "dense"):
    print(f"  {sec:9} changed {sum(s == sec for s, _ in changed):4}  identical {sum(s == sec for s, _ in same):4}")
missed = sorted(n for n in ck.t if is_target(n.removesuffix(".weight")) and n not in seen)
unchanged_targets = sorted(n for s, n in same if is_target(n))
print("LoRA targets not found in any section:", missed or "none")
print("LoRA targets that came out identical:", unchanged_targets or "none")
if bad or missed:
    sys.exit(f"ABORT: non-target tensors changed: {bad[:5]}" if bad else "ABORT: a target has no place in the pack")

print(f"copying {base} -> {out}", flush=True)
shutil.copyfile(base, out)
with open(out, "r+b") as f:
    for off, new in patches:
        f.seek(off)
        f.write(new)
    f.seek(0)
    head = bytearray(f.read(HEADER.size + ENTRY.size * len(m.sections)))
    for i, (name, (off, size, _)) in enumerate(m.sections.items()):
        if name not in ("dense_i8", "hc_fp8", "dense"):
            continue
        h, left = hashlib.sha256(), size
        f.seek(off)
        while left:
            b = f.read(min(COPY_CHUNK, left))
            h.update(b)
            left -= len(b)
        at = HEADER.size + i * ENTRY.size
        n, o, s, _, pad = ENTRY.unpack_from(head, at)
        assert n.rstrip(b"\0").decode() == name and (o, s) == (off, size)
        ENTRY.pack_into(head, at, n, o, s, h.digest(), pad)
    f.seek(0)
    f.write(head)
m2 = ModelFile(out)
assert list(m2.sections) == list(m.sections)
for name in ("dense_i8", "hc_fp8", "dense", "meta"):
    assert m2.verify(name), name
print(f"done: {len(patches)} byte ranges patched -> {out}")
