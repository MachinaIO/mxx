#!/usr/bin/env bash
set -uo pipefail
R=/root/run/lwr-prf-n131072-20261022
ATTEMPT=${ATTEMPT:-run}
cd "$R/source"
export RUSTUP_HOME=/tmp/mxx-pr174-tools/rustup CARGO_HOME=/tmp/mxx-pr174-tools/cargo
export PATH="$CARGO_HOME/bin:$PATH"
export MXX_GPU_BACKEND=hip HIP_ARCH=gfx942 ROCM_PATH=/opt/rocm HIPCC=/usr/bin/hipcc CARGO_BUILD_JOBS=16
export LD_LIBRARY_PATH=/opt/rocm/core-7.14/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
mkdir -p "$R/$ATTEMPT"
BIN=$R/source/target/release/deps/lwr_prf-cdb2a504aa273207
sha256sum "$BIN" > "$R/$ATTEMPT/binary.sha256"
rm -rf "$R/lwr-store"
export RUST_LOG=info,mxx_backends::gpu_runtime=debug RUST_BACKTRACE=1
# The runtime defaults now match the DIO2 runs on this host (DEBUG_HIP_MEM_POOL_VMHEAP=0, W <= 1,
# memory fraction 0.95, 0 warmups, 1 iteration, no host backing); C is not capped.
export MXX_GPU_MEMORY_FRACTION=${MXX_GPU_MEMORY_FRACTION:-0.95}
export MXX_EXPONENT_LUT_ESTIMATE_ONLY=1 MXX_EXPONENT_LUT_PLAN_HTML_DIR=$R/$ATTEMPT/plans MXX_GPU_PROFILE_NODES=1
# The PRF as DIO2 evaluates it: the complete 43-prime basis at every level (no drops) and the
# 38-level DIO2 chain.
export MXX_EXPONENT_LUT_LWR_PRF_SELECTED_PARAMETERS=131072,43,0 MXX_EXPONENT_LUT_LWR_PRF_LEVELS=38
export MXX_EXPONENT_LUT_LWR_PRF_MAX_CRT_DEPTH=43 MXX_EXPONENT_LUT_LWR_PRF_OUTPUTS=1 MXX_EXPONENT_LUT_LWR_PRF_ERROR_SIGMA=4
export MXX_EXPONENT_LUT_LWR_PRF_SUPPORT_WEIGHT=31 MXX_EXPONENT_LUT_LWR_PRF_LWR_DIMENSION=1024
export MXX_EXPONENT_LUT_LWR_PRF_INPUT_MODULUS=256 MXX_EXPONENT_LUT_LWR_PRF_OUTPUT_MODULUS=32
export MXX_EXPONENT_LUT_LWR_PRF_CRT_BITS=60 MXX_EXPONENT_LUT_LWR_PRF_BASE_BITS=30
export MXX_EXPONENT_LUT_LWR_PRF_NOISE_MODEL=average MXX_EXPONENT_LUT_LWR_PRF_SECURITY_BITS=100
export MXX_EXPONENT_LUT_LWR_PRF_KEY_SEED=5859788532880946301 MXX_EXPONENT_LUT_LWR_PRF_STORAGE=file:$R/lwr-store
env | grep -E '^(MXX_|HIP_ARCH=|RUST_LOG=|DEBUG_HIP)' | sort > "$R/$ATTEMPT/env.txt"
python3 -u -c 'import glob,time,pathlib; paths=glob.glob("/sys/class/drm/card*/device/mem_info_vram_used")
print("timestamp,device,vram_used_bytes,host_mem_available_kib",flush=True)
while True:
 a=next(x.split()[1] for x in pathlib.Path("/proc/meminfo").read_text().splitlines() if x.startswith("MemAvailable:"))
 for p in paths: print(f"{time.time()},{p},{pathlib.Path(p).read_text().strip()},{a}",flush=True)
 time.sleep(3)' > "$R/$ATTEMPT/vram.csv" & mon=$!
/usr/bin/time -f 'wall_seconds=%e peak_rss_kib=%M' "$BIN" --exact lwr_prf_end_to_end --nocapture > "$R/$ATTEMPT/estimate.log" 2>&1
echo $? > "$R/$ATTEMPT/estimate.exit"
kill $mon
