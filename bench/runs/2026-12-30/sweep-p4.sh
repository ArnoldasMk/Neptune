cd /home/armol/projektai/Neptune; export NC=0,2
T=16 bench/run.sh p4-mmap-off gen 3 wt/p4 GGML_NEPTUNE_MXFP4=0 --
T=16 bench/run.sh p4-mmap-on gen 3 wt/p4 --
T=24 bench/run.sh p4-mmap-on-t24 gen 3 wt/p4 --
echo ALLDONE
