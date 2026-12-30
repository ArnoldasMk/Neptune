#!/bin/bash
# usage: bench/vk_peak/run.sh    peak rate of the instructions that matrix products can use
cd "$(dirname "$0")/../.." || exit 1; O=/tmp/vkpeak; mkdir -p $O; g++ -O2 bench/vk_peak/b.cpp -o $O/peak -lvulkan 2>/dev/null || exit 1
C(){ n=$1; shift; glslc -O --target-env=vulkan1.2 "$@" bench/vk_peak/p.comp -o $O/$n.spv || exit 1; }
C pk_fma_f16 -DT=f16vec2 '-DOP(a,b,c)=fma(a,b,c)'; C fma_f32_x2 -DT=vec2 '-DOP(a,b,c)=fma(a,b,c)'; C mad_f32_x2 -DT=vec2 '-DOP(a,b,c)=(a*b+c)'
C pk_mad_i16 -DT=i16vec2 '-DOP(a,b,c)=(a*b+c)'; C pk_muladd_f16 -DT=f16vec2 '-DOP(a,b,c)=(a*b+c)'; C pk_add_f16 -DT=f16vec2 '-DOP(a,b,c)=(a+b)'
C lds_own_row -DLDS -DLANE=gl_LocalInvocationIndex -DT=f16vec2 '-DOP(a,b,c)=(a+c)'; C lds_shared_row '-DLANE=gl_LocalInvocationIndex/8' -DLDS -DT=f16vec2 '-DOP(a,b,c)=(a+c)'
for n in pk_fma_f16 pk_muladd_f16 pk_mad_i16 pk_add_f16 fma_f32_x2 mad_f32_x2; do printf '%-14s' $n; $O/peak $O/$n.spv 100 $([[ $n == *x2 ]] && echo 1024 || echo 512); done
for n in lds_own_row lds_shared_row; do printf '%-14s' $n; $O/peak $O/$n.spv 200 128; done
