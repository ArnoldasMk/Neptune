cd /home/armol/projektai/Neptune
KV=q8_0 UB=1024 bench/needle.sh q8 wt/bin-q; KV=f16 UB=1024 bench/needle.sh f16 wt/bin-q; python3 bench/needle.py compare f16 q8; echo ALLDONE
