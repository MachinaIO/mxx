#!/usr/bin/env bash
# CUDA 13.1 V13.1.80 emits PTX 9.1. The RTX 4080 SUPER driver 580.178.04
# (CUDA 13.0) accepts 9.0. Assemble the normalized text before publishing.
set -euo pipefail
cd "$(dirname "$0")/.."
python3 - <<'PY'
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

cuda = Path("/usr/local/cuda/bin")
root = Path("irs/lattice-ir/cuda")
sources = [root / "lattice_ir_abi_v1.cu",
           Path("implementations/fhe/tfhe/cuda/tfhe_blind_rotation_abi_v1.cu")]
ops = {f"mxx.{name}": f"mxx_{name}_rns64" for name in
       ("bgv_ct_mul", "bgv_ks_mul", "bgv_decrypt_phase")}
ops.update({f"mxx.{name}": f"mxx_{name}" for name in
            ("matrix_add_rns64", "matrix_sub_rns64", "matrix_neg_rns64",
             "tfhe_nand_setup", "tfhe_extract_modswitch", "tfhe_key_switch", "tfhe_decrypt_lwe")})
for direction in ("up", "down"):
    for suffix in ("", "_p1", "_p2", "_p3", "_p4"):
        name = f"rns_mod_{direction}{suffix}"
        ops[f"mxx.{name}"] = f"mxx_{name}_64"
ops["mxx.block_mod_switch"] = ops["mxx.rns_mod_down"]
ops["tfhe.blind_rotation"] = "mxx_tfhe_blind_rotation_abi_v1"
for phase in ("phase1", "phase2", "finish"):
    ops[f"mxx.tfhe_br_{phase}"] = f"mxx_tfhe_br_{phase}_abi_v1"

artifacts = {}
entries = {}
with tempfile.TemporaryDirectory() as tmp:
    for seed, source in enumerate(sources, 1):
        target = source.parent / "ptx" / (source.stem + ".ptx")
        temp = Path(tmp) / target.name
        subprocess.run([cuda / "nvcc", "-ptx", "-arch=sm_89", "-O3", "--std=c++17",
                        f"-frandom-seed={seed}", source, "-o", temp], check=True)
        text = temp.read_text().replace(".version 9.1\n", ".version 9.0\n")
        if not re.search(r"^\.version 9\.0$", text, re.M):
            raise SystemExit(f"{source}: unsupported PTX version")
        if re.search(r"(?<!\S)\.global\b|%envreg|prefetch\.global|\btrap\b|\.cc\.", text):
            raise SystemExit(f"{source}: forbidden global declaration, prefetch, envreg, trap or .cc op")
        temp.write_text(text)
        subprocess.run([cuda / "ptxas", "-arch=sm_89", temp, "-o", os.devnull], check=True)
        artifacts[target] = temp.read_bytes()
        digest = hashlib.sha256(artifacts[target]).hexdigest()
        for symbol, params in re.findall(r"\.entry\s+(\w+)\s*\(([^)]*)\)", text):
            args = params.split(",")
            if symbol in entries or len(args) != 6 or not all(
                    re.fullmatch(r"\s*\.param\s+\.u64\s+\w+\s*", a) for a in args):
                raise SystemExit(f"duplicate symbol or invalid ABI: {symbol}")
            entries[symbol] = dict(backend="ptx", path=os.path.relpath(target, root),
                                   symbol=symbol, sha256=digest)
        print(f"{digest}  {target}")
if set(entries) != set(ops.values()):
    raise SystemExit(f"unexpected symbol set: {set(entries) ^ set(ops.values())}")
for path, data in artifacts.items():
    path.write_bytes(data)
manifest = dict(opcodes=[dict(opId=k, **entries[v]) for k, v in sorted(ops.items())])
(root / "kernels.json").write_text(json.dumps(manifest, indent=2) + "\n")
print(f"{len(entries)} ABI v1 kernels, {len(ops)} opIds, no globals, envregs or traps")
PY
