// Neptune: read bandwidth of each 1 GiB piece of a large allocation on one node, 8 local threads.
// Shows whether part of a node is served by fewer memory channels.
// build: gcc -O2 -march=native -fopenmp bench/numa_map.c -o bench/raw/numa_map -lnuma
// usage: numa_map <node> <GiB> <first cpu>
#define _GNU_SOURCE
#include <immintrin.h>
#include <numaif.h>
#include <omp.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
int main(int c, char **v) {
    int node = atoi(v[1]), n = atoi(v[2]), cpu = atoi(v[3]); size_t G = 1ull << 30, len = n * G; unsigned long mask = 1ul << node;
    char *p = mmap(0, len, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED || mbind(p, len, MPOL_BIND, &mask, 64, 0)) { perror("map"); return 1; }
    long long s = 0; omp_set_num_threads(8);
    #pragma omp parallel
    { cpu_set_t m; CPU_ZERO(&m); CPU_SET(cpu + omp_get_thread_num(), &m); sched_setaffinity(0, sizeof m, &m); }
    #pragma omp parallel for schedule(static)
    for (size_t i = 0; i < len; i += 4096) p[i] = 1;
    for (int g = 0; g < n; g++) {
        double best = 0;
        for (int r = 0; r < 4; r++) {
            double t = omp_get_wtime();
            #pragma omp parallel reduction(+ : s)
            { __m256i a = _mm256_setzero_si256(); size_t sl = G / 8; char *q = p + g * G + sl * omp_get_thread_num();
              for (size_t i = 0; i < sl; i += 64) { a = _mm256_xor_si256(a, _mm256_load_si256((void *)(q + i))); a = _mm256_xor_si256(a, _mm256_load_si256((void *)(q + i + 32))); }
              s += _mm256_extract_epi64(a, 0); }
            double b = G / (omp_get_wtime() - t) / 1e9; if (b > best) best = b;
        }
        printf("%d %.1f\n", g, best); fflush(stdout);
    }
    return s == 42;
}
