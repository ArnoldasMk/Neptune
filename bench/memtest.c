// Neptune: memory test without root. build: gcc -O2 -march=znver1 -pthread bench/memtest.c -o bench/raw/memtest -lnuma
// usage: memtest <node> <GiB> <rounds> <threads>   Fills the whole buffer, then reads it back, so the data comes from RAM and not from a cache.
// Patterns per round: address, inverted address, random, inverted random, 0x55/0xAA. Exit code 1 if a word differs.
#define _GNU_SOURCE
#include <numa.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/mman.h>
#include <time.h>
static uint64_t * buf; static size_t n; static int T, rounds, node; static pthread_barrier_t bar; static _Atomic long errs;
static inline uint64_t mix(uint64_t x) { x ^= x >> 30; x *= 0xbf58476d1ce4e5b9ull; x ^= x >> 27; x *= 0x94d049bb133111ebull; return x ^ (x >> 31); }
static inline uint64_t val(int p, int r, size_t i) {
    switch (p) { case 0: return i * 8 + r; case 1: return ~(i * 8 + r); case 2: return mix(i + ((uint64_t) r << 40)); case 3: return ~mix(i + ((uint64_t) r << 40)); default: return ((i + r) & 1) ? 0x5555555555555555ull : 0xAAAAAAAAAAAAAAAAull; }
}
static void * run(void * a) {
    const int t = (int) (intptr_t) a; numa_run_on_node(node); const size_t b = n / T * t, e = t == T - 1 ? n : n / T * (t + 1);
    for (int r = 0; r < rounds; r++) for (int p = 0; p < 5; p++) {
        for (size_t i = b; i < e; i++) buf[i] = val(p, r, i);
        pthread_barrier_wait(&bar);
        for (size_t i = b; i < e; i++) { const uint64_t w = val(p, r, i), g = buf[i]; if (g != w) { const uint64_t again = *(volatile uint64_t *) &buf[i];
            if (errs++ < 20) printf("ERROR node %d round %d pattern %d word %zu: wrote %016lx read %016lx, bits %016lx, second read %s\n", node, r, p, i, w, g, w ^ g, again == w ? "correct" : "wrong"); } }
        pthread_barrier_wait(&bar);
        if (!t) { printf("node %d round %d pattern %d done, errors %ld\n", node, r, p, (long) errs); fflush(stdout); }
    }
    return 0;
}
int main(int c, char ** v) {
    node = atoi(v[1]); n = (size_t) (atof(v[2]) * (1ull << 27)); rounds = atoi(v[3]); T = atoi(v[4]); pthread_t th[128]; pthread_barrier_init(&bar, 0, T);
    buf = mmap(0, n * 8, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0); numa_tonode_memory(buf, n * 8, node); struct timespec a, b; clock_gettime(CLOCK_MONOTONIC, &a);
    for (int i = 0; i < T; i++) pthread_create(&th[i], 0, run, (void *) (intptr_t) i); for (int i = 0; i < T; i++) pthread_join(th[i], 0);
    clock_gettime(CLOCK_MONOTONIC, &b); printf("node %d: %.0f GiB, %d rounds x 5 patterns, %ld errors, %ld s\n", node, n / 134217728.0, rounds, (long) errs, b.tv_sec - a.tv_sec); return errs != 0;
}
