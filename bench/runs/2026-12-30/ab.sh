cd /home/armol/projektai/Neptune
for r in 1 2 3 4; do for t in old:wt/c128 new:wt/bin-serve; do n=ab-${t%%:*}; rm -f logs/$n.log
UB=2048 MIB=1634 SHARE=0.85 TMO=300 bench/drun.sh $n ${t#*:} --load next-120k --depths 120000 --runs 5 --tests gen --gen 96 LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512 > /dev/null 2>&1
echo "$n $(grep ' gen ' logs/$n.log | cut -c1-60)"; done; done
