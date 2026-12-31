#!/usr/bin/env bash
# Linux loopback only. Run at the project root. First two layer-0 positions.
set -euo pipefail
if [[ $# != 6 ]]; then
    echo "usage: bash optional/pair_four.sh OUTPUT NV_SLICE MX_SLICE NV_RUN MX_RUN LIBRARY" >&2
    exit 2
fi
dest=$1
mkdir -m 700 "$dest"
port=${LOCAL_PORT:-18868}
export OPENMAIX_Q4_LIB=$6 OPENMAIX_THREADS=4 NPU_SERVER=127.0.0.1:$port
taskset -c "${SERVER_CPUS:-0-3}" python3 client/stand_in.py --port "$port" --with "$PWD/optional/qwen_backend.py" >"$dest/server.log" 2>&1 &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for i in {1..100}; do
    if grep -q '^ready on ' "$dest/server.log"; then break; fi
    kill -0 "$server"
    sleep .1
done
grep '^ready on ' "$dest/server.log"
for i in {0..6}; do
    modes=(fp4 mx4)
    if ((i%2)); then modes=(mx4 fp4); fi
    for v in "${modes[@]}"; do
        kit=$2
        ref=$4
        if [[ $v == mx4 ]]; then kit=$3; ref=$5; fi
        root="$dest/$v-$i"
        taskset -c "${CLIENT_CPUS:-4}" ./g4client "$kit" "$root" layer2 >"$root.log" 2>&1
        python3 -m optional.check_qwen_client "$ref" "$root" layer2
    done
done
python3 -m optional.four_timing "$dest" "$4" "$5" "$dest/paired.json"
