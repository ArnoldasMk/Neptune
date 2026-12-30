#!/bin/bash
# usage: bench/mem.sh <tag> <tree> [K=V ...] -- [server args]   Starts the server, sends one short request, prints what uses the VRAM.
cd "$(dirname "$0")/.." || exit 1
tag=$1 tree=$2; shift 2; envs=(); while [ $# -gt 0 ] && [ "$1" != "--" ]; do envs+=("$1"); shift; done; shift
M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
cat > /tmp/mem_$tag.sh <<S
env ${envs[*]} numactl --cpunodebind=0,2 --interleave=0,2 $tree/build/bin/llama-server -m $M -ngl 99 -cmoe -fa on -np 1 --jinja -t 12 --numa numactl -lm none -lv 5 --host 127.0.0.1 --port 8911 $* & S=\$!
for i in \$(seq 240); do curl -sf http://127.0.0.1:8911/health >/dev/null && break; kill -0 \$S || exit 2; sleep 1; done
echo "VRAM_IDLE \$((\$(python3 -c "import sys; sys.path.insert(0,\"bench\"); import bench; print(open(bench.CARD+\"/mem_info_vram_used\").read())")/1048576)) MiB"
curl -s http://127.0.0.1:8911/completion -d '{"prompt":"The three largest planets are","n_predict":32,"temperature":0}' | grep -o '"predicted_per_second":[0-9.]*'
echo "VRAM_USED \$((\$(python3 -c "import sys; sys.path.insert(0,\"bench\"); import bench; print(open(bench.CARD+\"/mem_info_vram_used\").read())")/1048576)) MiB"
kill -INT \$S; wait \$S
S
bench/gpurun.sh 400 mem-$tag bash /tmp/mem_$tag.sh; echo "== $tag rc $?"
grep -aE 'VRAM_|buffer size|KV self|size = +[0-9.]+ MiB|predicted_per|cache.*(slots|MiB)|breakdown|Vulkan0 +\(|Host +\|' logs/mem-$tag.log | sed -E 's/^[0-9.]+ [A-Z] +//' | cut -c1-175 | sort -u | head -50
