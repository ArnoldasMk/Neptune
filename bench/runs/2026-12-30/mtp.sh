cd /home/armol/projektai/Neptune
E="LLAMA_MOE_CACHE_STREAM=256 LLAMA_NEMOCHONK_ATTN_CHUNK=512"
MT="-md models-local/mtp-NemoChonk-Nano-95B-A7B-Preview-Q8_0.gguf --spec-type draft-mtp -cmoed -ngld 99 -ctkd q8_0 -ctvd q8_0"
export UB=1024 N=256
MIB=1634 SHARE=0.85 bench/spec.sh nodraft wt/bin-g $E --
export REF=nodraft
for sh in 0.85 0.7; do MIB=1634 SHARE=$sh bench/spec.sh mtp1 wt/bin-g $E LLAMA_MTP_SHARE_EMBD=1 LLAMA_SPEC_DRAFT_MOE_CACHE_MIB=100 -- $MT --spec-draft-n-max 1; done
MIB=1634 SHARE=0.85 bench/spec.sh mtp2 wt/bin-g $E LLAMA_MTP_SHARE_EMBD=1 LLAMA_SPEC_DRAFT_MOE_CACHE_MIB=100 -- $MT --spec-draft-n-max 2
MIB=1634 SHARE=0.85 bench/spec.sh ngram3 wt/bin-g $E -- --spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 3
MIB=1634 SHARE=0.85 bench/spec.sh ngram7 wt/bin-g $E -- --spec-type ngram-simple --spec-ngram-simple-size-n 8 --spec-ngram-simple-size-m 7
echo ALLDONE
