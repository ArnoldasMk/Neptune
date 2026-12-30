cd /home/armol/projektai/Neptune
while ! grep -q ALLDONE logs/needles.out; do sleep 3; done
E="LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512"
t(){ n=$1; shift; echo "$(date +%H:%M) $(UB=2048 MIB=1634 RUNS=4 bench/tl.sh $n wt/bin-g $E "$@" 2>&1 | sed 's/sclk.*sha/sha/;s/wait_cpu.*between/between/')"; grep -aE 'ASSERT|alloc_fast' logs/server-$n.log | sed -E 's/^[0-9.]+ . //' | cut -c1-200; }
SHARE=0.85 t g-base -- -lv 4
SHARE=0.85 t g-pick LLAMA_MOE_CACHE_NODE_PICK=20 -- -lv 4
SHARE=0.85 t g-bor LLAMA_MOE_CACHE_BORROW=2,900 -- -lv 4
SHARE=0.85 t g-both LLAMA_MOE_CACHE_BORROW=2,900 LLAMA_MOE_CACHE_NODE_PICK=20 -- -lv 4
SHARE=0.85 t g-base -- -lv 4
SHARE=0.85 t g-pick LLAMA_MOE_CACHE_NODE_PICK=20 -- -lv 4
echo GENDONE
