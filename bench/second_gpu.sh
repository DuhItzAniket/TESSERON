#!/usr/bin/env bash
# Second GPU check. The plan is in bench/preregistration/second_gpu.md.
# usage: second_gpu.sh fetch | golden | smoke | run     (W = work folder holding acar/, TESSERON/ and v216/)
set -u
W=${W:-/content/w}; LLS=$W/acar/simulators/lls; PY=$W/v216/bin/python; LOCKED=$LLS/.venv/bin/python
OUT=$W/out; JOBS=${JOBS:-6}; mkdir -p "$OUT"

fetch() {  # the model weights and reference cases, each checked against the hash in NVIDIA's repository
  cd "$W/acar" || exit 2
  base=https://media.githubusercontent.com/media/NVIDIA/aerial-cuda-accelerated-ran/$(git rev-parse HEAD)
  git ls-files simulators/lls/ml simulators/lls/tests/fixtures/ml_chest cuPHY/src/cuphy/ml_chest/model/weights/qat_bucket |
  while read -r f; do
    head -c 40 "$f" | grep -aq git-lfs.github.com || continue
    want=$(sed -n 's/^oid sha256://p' "$f")
    curl -fsSL --retry 3 -o "$f.part" "$base/$f" && [ "$(sha256sum < "$f.part" | cut -d' ' -f1)" = "$want" ] \
      && mv "$f.part" "$f" && echo "ok $f" || echo "FAILED $f"
  done
}

golden() {
  cd "$LLS" || exit 2
  for p in "$LOCKED" "$PY"; do "$p" - <<'EOF'
import sys
from dataclasses import replace
import torch
sys.path[:0] = ["src", "."]
from ml.chest.airan import MlChannelEstimator
cases = torch.load("tests/fixtures/ml_chest/golden.pt", weights_only=True, map_location="cpu")["cases"]
est = MlChannelEstimator(device="cuda")
for tf32 in (None, False):
    if tf32 is not None:
        torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = tf32
    err = {}
    for name, c in cases.items():
        p = est.network_input(c["pilots"], ports=tuple(c["ports"].tolist()))
        p = replace(p, x=c["x"].cuda(), vlo=c["vlo"].cuda(), vhi=c["vhi"].cuda())
        with torch.no_grad():
            y = est.forward(p).cpu().float()
        r = c["y"].float()
        err[name] = float((y - r).square().mean().sqrt() / r.square().mean().sqrt())
    bad = {k: round(v, 4) for k, v in err.items() if v >= 5e-3}
    print("GOLDEN", torch.__version__, torch.cuda.get_device_name(0), "tf32", "default" if tf32 is None else "off",
          f"over limit {len(bad)}/{len(err)}", bad, "worst", round(max(err.values()), 5))
EOF
  done
}

one() {  # point block phase first_seed seeds
  case $1 in
    A) a="--case 7912 --mcs 19 --prb 100 --offsets=7.5" ;;
    B) a="--case 7914 --mcs 19 --prb 100 --offsets=7.5" ;;
    C) a="--case 7914 --mcs 19 --prb 100 --offsets=8.5 --delay-scale 3" ;;
    D) a="--case 7914 --mcs 27 --prb 100 --offsets=15" ;;
    E) a="--case 7914 --mcs 4 --prb 4 --offsets=-4" ;;
    F) a="--case 7913 --mcs 19 --prb 100 --offsets=7.5" ;;
  esac
  f=$OUT/$3_$1_b$2.json; [ -f "$f" ] && return
  cd "$W/TESSERON" || exit 2; t0=$(date +%s)
  # shellcheck disable=SC2086
  "$PY" -m bench.run --lls-dir "$LLS" --python "$PY" --phase "$3" --out "$f" -- $a \
    --arms mmse,rkhs,dft,ml,genie --seeds "$5" --slots 2 --seed0 "$4" --precision fp32 > "$f.log" 2>&1
  echo "$(date +%H:%M:%S) $1 block $2 exit $? $(($(date +%s) - t0))s"  # no error rates: nothing is compared early
}
export -f one; export W LLS PY OUT

case ${1:-} in
  fetch) fetch ;;
  golden) golden ;;
  smoke) printf '%s\n' "A 0" "B 0" "C 0" "D 0" "E 0" "F 0" | xargs -P "$JOBS" -L1 bash -c 'one $0 $1 exploration 5000 6' ;;
  run) for b in 0 1 2 3; do for p in A B C D E F; do echo "$p $b $((100000 + 150 * b))"; done; done |
         xargs -P "$JOBS" -L1 bash -c 'one $0 $1 confirmation $2 150'
       echo "blocks complete: $(ls "$OUT"/confirmation_*.json | wc -l)/24" ;;
  *) echo "usage: $0 fetch | golden | smoke | run"; exit 2 ;;
esac
