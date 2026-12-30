cd /home/armol/projektai/Neptune; M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf; P="numactl --cpunodebind=0,2 --interleave=0,2"
C="-m $M -ngl 99 -cmoe -fa on -ctk q8_0 -ctv q8_0 -t 16 --numa numactl -lm none -c 512 -b 512 --chunks 8"
bench/gpurun.sh 900 kld32-ref $P env GGML_VK_DISABLE_F16=1 ./build/bin/llama-perplexity $C -ub 256 -f bench/data/long.txt --kl-divergence-base bench/raw/kld-ref32.dat
bench/gpurun.sh 900 kld32-gpu16 $P ./build/bin/llama-perplexity $C -ub 256 --kl-divergence --kl-divergence-base bench/raw/kld-ref32.dat
bench/gpurun.sh 900 kld32-cpu $P ./build/bin/llama-perplexity $C -ub 256 --no-op-offload --kl-divergence --kl-divergence-base bench/raw/kld-ref32.dat
bench/gpurun.sh 900 kld32-next $P wt/next/build/bin/llama-perplexity $C -ub 512 --kl-divergence --kl-divergence-base bench/raw/kld-ref32.dat
C="-m $M -ngl 99 -cmoe -fa on -ctk q8_0 -ctv q8_0 -t 12 --numa numactl -lm none"
bench/gpurun.sh 1200 quality-fused python3 bench/quality.py save fused --env LLAMA_MOE_CACHE_FUSED=1 --env LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -- $P wt/next/build/bin/llama-server $C -ub 1024 -c 32768 -np 1 --jinja --moe-cache-mib 1024 --moe-cache-cpu-share 0.75
bench/gpurun.sh 1200 quality-fused-noskip python3 bench/quality.py save fused-noskip --env GGML_VK_DISABLE_SLOT_SKIP=1 --env LLAMA_MOE_CACHE_FUSED=1 --env LLAMA_MOE_CACHE_NODE_SPLIT=0.42 -- $P wt/next/build/bin/llama-server $C -ub 1024 -c 32768 -np 1 --jinja --moe-cache-mib 1024 --moe-cache-cpu-share 0.75
echo ALLDONE
