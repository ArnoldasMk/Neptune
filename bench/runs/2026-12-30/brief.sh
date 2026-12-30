cd /home/armol/projektai/Neptune; bench/preload.sh > /dev/null 2>&1
M=models-local/NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-00001-of-00002.gguf
for r in 1 2; do rm -f logs/sk-brief.log
bench/gpurun.sh 2400 sk-brief python3 bench/deep.py --tag sk-brief --load next-120k --depths 120000 --runs 2 --new 1024 --gen 96 -- numactl --cpunodebind=0,2 --interleave=0,2 ./build/bin/llama-server -m $M -ngl 99 -cmoe -fa on -c 131072 -ctk q8_0 -ctv q8_0 -np 1 --jinja -t 16 --numa numactl -ub 256 > /dev/null 2>&1
echo "$(date +%H:%M) brief | $(grep -E ' gen | prompt |exited' logs/sk-brief.log | grep -v '^###' | sed -E 's/ +sclk.*other/ other/;s/ sha.*//' | tr -s ' ' | tr '\n' '|')"; done; echo ALLDONE
