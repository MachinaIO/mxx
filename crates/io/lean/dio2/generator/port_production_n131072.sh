#!/bin/sh
# Port the unfinished n = 2^16 production correctness proof to the n = 2^17 label-hash export and
# kernel-check it. See crates/io/lean/dio2/production-average-n131072-110-100/proof/README.md.
#
# Environment (the map, port and gate-groups steps require OLD_GENERATED and OLD_PROOFS):
#   OLD_GENERATED  old claim export the old proof imports (n = 2^16, Claim.lean sha256 dc2b4e03...)
#   OLD_PROOFS     old proof directories, newest first (first one containing a module wins)
#   LEAN_ENVIRONMENT  Lake package with built Mathlib and mxx-ir-core (default crates/ir-core/lean)
#   JOBS           parallel Lean processes (default 8)
# Steps (pass any subset as arguments, default all): map port build-generated build gates
# gate-groups
set -eu
ROOT=$(cd "$(dirname "$0")/../../../../.." && pwd)
GEN="$ROOT/crates/io/lean/dio2/generator"
PKG="$ROOT/crates/io/lean/dio2/production-average-n131072-110-100"
OLD_GENERATED=${OLD_GENERATED:-}
OLD_PROOFS=${OLD_PROOFS:-}
LEAN_ENVIRONMENT=${LEAN_ENVIRONMENT:-$ROOT/crates/ir-core/lean}
JOBS=${JOBS:-8}
BUILD="$PKG/.lake/build/lib/lean"
STEPS=${*:-"map port build-generated build gates gate-groups"}

need_old() {
  if [ -z "$OLD_GENERATED" ] || [ -z "$OLD_PROOFS" ]; then
    echo "step $1 requires OLD_GENERATED and OLD_PROOFS" >&2; exit 2
  fi
}

roots() {
  echo --root "$PKG/proof" --root "$PKG/generated" --root "$ROOT/crates/ir-core/lean" \
    --root "$ROOT/crates/exponent-lut/lean"
}

for step in $STEPS; do
  case $step in
    map)
      need_old map
      proofs=""
      for p in $OLD_PROOFS; do proofs="$proofs --proof $p"; done
      # shellcheck disable=SC2086
      python3 "$GEN/map_claim_scopes.py" "$OLD_GENERATED" "$PKG/generated" \
        "$PKG/proof/claim-scope-map.json" $proofs ;;
    port)
      need_old port
      # shellcheck disable=SC2086
      python3 "$GEN/port_claim_proof.py" "$PKG/proof/claim-scope-map.json" "$OLD_GENERATED" \
        "$PKG/generated" "$PKG/proof" $OLD_PROOFS ;;
    build-generated)
      # shellcheck disable=SC2046
      python3 "$GEN/lean_build.py" --environment "$LEAN_ENVIRONMENT" --build "$BUILD" $(roots) \
        --jobs "$JOBS" --keep-going --timeout 86400 --log "$PKG/validation/generated-build.jsonl" \
        $(cd "$PKG/generated" && ls *.lean | sed 's/\.lean$//') ;;
    build)
      # Every ported module; failures are logged and their importers skipped.
      # shellcheck disable=SC2046
      python3 "$GEN/lean_build.py" --environment "$LEAN_ENVIRONMENT" --build "$BUILD" $(roots) \
        --jobs "$JOBS" --keep-going --log "$PKG/validation/proof-build.jsonl" \
        $(python3 -c "import json,sys; m=json.load(open(sys.argv[1]))['modules']; print(' '.join(k for k,v in m.items() if v['status']!='excluded'))" "$PKG/proof/port-manifest.json") || true ;;
    gates)
      # shellcheck disable=SC2046
      python3 "$GEN/proof_gates.py" --environment "$LEAN_ENVIRONMENT" --build "$BUILD" $(roots) \
        --claim "$PKG/generated/Claim.lean" --log-dir "$PKG/validation" \
        --scope "Ported modules of the unfinished n=2^16 proof that compile against the n=2^17 label-hash export. Lemma groups only; global carry, the final CorrectnessClaim and the probability claim remain unproved." \
        --modules-from "$PKG/validation/proof-build.jsonl" --only-root "$PKG/proof" \
        --output "$PKG/ported-proof-gates.json" ;;
    gate-groups)
      need_old gate-groups
      # The old proof's gate groups whose modules all compile, re-gated one record per group.
      # shellcheck disable=SC2046,SC2086
      python3 "$GEN/port_gate_groups.py" "$(dirname "$(echo $OLD_PROOFS | cut -d' ' -f1)")" \
        "$PKG/validation/proof-build.jsonl" "$PKG/proof/port-manifest.json" "$PKG/gates" -- \
        --environment "$LEAN_ENVIRONMENT" --build "$BUILD" $(roots) \
        --claim "$PKG/generated/Claim.lean" --log-dir "$PKG/validation" ;;
    *) echo "unknown step $step" >&2; exit 2 ;;
  esac
done
