#!/bin/sh
cd /home/armol/projektai/Neptune/models-local
for i in 1 2; do f=NemoChonk-Nano-95B-A7B-Preview-UD-Q4_K_XL-0000$i-of-00002.gguf
curl -sSfL --retry 20 --retry-delay 5 --retry-all-errors -C - -o $f https://huggingface.co/unsloth/NemoChonk-Nano-95B-A7B-Preview-GGUF/resolve/230bd63684ec5070de38c6feecec8ce2767de429/UD-Q4_K_XL/$f || echo "FAIL $f"; done; echo DONE $(date)
