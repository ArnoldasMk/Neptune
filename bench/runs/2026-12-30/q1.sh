cd /home/armol/projektai/Neptune; M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf; P="numactl --cpunodebind=0,2 --interleave=0,2"
C="-m $M -ngl 99 -cmoe -fa on -ctk q8_0 -ctv q8_0 -t 12 --numa numactl -lm none"
bench/gpurun.sh 1200 quality-fused python3 bench/quality.py save fused --env LLAMA_MOE_CACHE_FUSED=1 --env LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -- $P wt/next/build/bin/llama-server $C -ub 1024 -c 32768 -np 1 --jinja --moe-cache-mib 1024 --moe-cache-cpu-share 0.75
bench/gpurun.sh 1200 quality-p2 python3 bench/quality.py save p2-s0 -- $P wt/p2/build/bin/llama-server $C -ub 256 -c 32768 -np 1 --jinja --moe-cache-mib 1536
bench/gpurun.sh 1200 quality-none python3 bench/quality.py save main-pinned -- $P ./build/bin/llama-server $C -ub 256 -c 32768 -np 1 --jinja
bench/gpurun.sh 1200 kld-next $P wt/next/build/bin/llama-perplexity $C -ub 512 -c 512 -b 512 --chunks 8 --kl-divergence --kl-divergence-base bench/raw/kld-base.dat
echo ALLDONE
