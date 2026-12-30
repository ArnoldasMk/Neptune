# stock = unmodified llama.cpp b13638 (main folder). brief: command of the brief with 128K. best: its best settings. ours: wt/bin-s
cd /home/armol/projektai/Neptune
one(){ rm -f logs/$1.log; tag=$1; shift; "$@" > /dev/null 2>&1; echo "$(date +%H:%M) $tag | $(grep -E ' gen | prompt ' logs/$tag.log | grep -v '^###' | sed -E 's/ +sclk.*other/ other/;s/ sha.*//' | tr -s ' ' | tr '\n' '|')"; }
S="--load next-120k --depths 120000 --runs 2 --new 2048 --gen 96"
best(){ STOCK=1 KEEP=0 T=16 UB=$1 MIB=$2 SHARE=$3 TMO=1500 one $4 bench/drun.sh $4 . $S; }
if [ "$1" = sweep ]; then best 1024 1000 0 sk-a; best 1024 1000 0.5 sk-b; best 512 1500 0 sk-c; best 1024 1000 0.75 sk-d; echo SWEPT; exit; fi
for r in 1 2 3 4 5; do best $2 $3 $4 sk-best; UB=2048 MIB=1634 SHARE=0.85 TMO=900 one sk-ours bench/drun.sh sk-ours wt/bin-serve $S LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512; done; echo ALLDONE
