#!/bin/bash
# usage: bench/polystrata/build.sh     PolyStrata for NemoChonk on the Vega (gfx900), for benchmarks only. Takes about 30 minutes.
# Base 3a85be5f4 in refs/PolyStrata-new with gfx900.patch (commit 026f32e8f of the user, some names, stubs). Parts of Qwen4 do not
# compile for this card: they are left out and their symbols stay unresolved. NemoChonk does not call them. Do not use it for other models.
cd "$(dirname "$0")/../../refs/PolyStrata-new" || exit 1
R=${ROCM:-/mnt/SamsungSSD/therock/10.4.0a20261208}
cmake -S engine -B build-gfx900 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_HIP_GFX906=ON -DCMAKE_HIP_ARCHITECTURES=gfx900 -DGPU_TARGETS=gfx900 \
  -DCMAKE_HIP_COMPILER=$R/llvm/bin/clang++ -DCMAKE_HIP_COMPILER_ROCM_ROOT=$R -DCMAKE_PREFIX_PATH=$R -Dhip_DIR=$R/lib/cmake/hip -DSTRATA_BUILD_POLY=ON \
  -DSTRATA_NATIVE_EXPERTS=ON -DSTRATA_POLY_MMQ=OFF -DSTRATA_BUILD_TESTS=OFF -DSTRATA_BUILD_SPLIT=OFF -DSTRATA_BUILD_HY4=OFF \
  -DCMAKE_CXX_FLAGS="-include strata/platform/hip_compat/neptune_alias.h" -DCMAKE_HIP_FLAGS="-include cuda_runtime.h" > build-gfx900.cfg.log 2>&1 || exit 1
nice -n 19 ninja -C build-gfx900 -k 0 strata-poly > build-gfx900.log 2>&1   # some files fail, that is expected
cd build-gfx900 && $R/llvm/bin/clang++ -x hip --offload-arch=gfx900 --rocm-path=$R -O2 -I../engine/include -I../engine/include/strata/platform/hip_compat \
  -c ../engine/src/poly/neptune_stubs.cu -o neptune_stubs.o && python3 ../../../bench/polystrata/link.py
