// Neptune: NUMA read bandwidth, latency and scattered expert reads.
// build: gcc -O2 -march=native -pthread bench/numa_bw.c -o bench/raw/numa_bw -lnuma
// usage: numa_bw bw   <cpulist> <nodelist> [GiB] [reps]      sequential read, each thread its own slice
//        numa_bw exp  <cpulist> <nodelist> [GiB] [reps]      28 layers x 10 experts x 2 tensors per "token",
//                                                            every block split over all threads, barrier per block pair
//        numa_bw lat  <cpu>     <node>                       pointer chase, 1 GiB, 4 KiB random stride
// nodelist: "0", "2" or "0,2" (page interleave)
#define _GNU_SOURCE
#include <immintrin.h>
#include <numa.h>
#include <numaif.h>
#include <pthread.h>
#include <sched.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <time.h>
#include <stdatomic.h>

#define LAYERS 28
#define USED   10
#define EXPERTS 512
#define BLOCK  ((size_t)4096*768*17/32)   // one expert, one tensor, MXFP4

static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9; }

static uint8_t *buf; static size_t len; static int T; static int cpus[256]; static int reps; static int mode;
static pthread_barrier_t bar; static double t0,t1; static double samples[256];
static uint32_t (*ids)[LAYERS][USED];
static _Atomic int spin_n, spin_phase;

static void spin_wait(int *ph){            // spinning barrier, like the ggml thread pool
    int p=++*ph; if(atomic_fetch_add(&spin_n,1)==T-1){ atomic_store(&spin_n,0); atomic_store(&spin_phase,p);} else while(atomic_load_explicit(&spin_phase,memory_order_acquire)<p) _mm_pause();
}
static __attribute__((noinline)) __m256i rd(const uint8_t*p,size_t n){
    __m256i a=_mm256_setzero_si256(),b=a,c=a,d=a;
    for(size_t i=0;i+128<=n;i+=128){ a=_mm256_xor_si256(a,_mm256_loadu_si256((void*)(p+i))); b=_mm256_xor_si256(b,_mm256_loadu_si256((void*)(p+i+32)));
        c=_mm256_xor_si256(c,_mm256_loadu_si256((void*)(p+i+64))); d=_mm256_xor_si256(d,_mm256_loadu_si256((void*)(p+i+96))); }
    return _mm256_xor_si256(_mm256_xor_si256(a,b),_mm256_xor_si256(c,d));
}
static volatile long long sink;
static void *work(void*arg){
    int id=(int)(intptr_t)arg; cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[id],&s); pthread_setaffinity_np(pthread_self(),sizeof s,&s);
    __m256i acc=_mm256_setzero_si256(); int ph=0;
    for(int r=0;r<reps;r++){
        pthread_barrier_wait(&bar); if(id==0) t0=now(); 
        if(mode==0){ size_t sl=len/T&~(size_t)4095; acc=_mm256_xor_si256(acc,rd(buf+sl*id,sl)); }
        else {
            size_t rows=4096/T;     // split a block by rows over the threads, as ggml does
            for(int l=0;l<LAYERS;l++) for(int k=0;k<2;k++){
                for(int e=0;e<USED;e++){ size_t off=((size_t)l*2+k)*EXPERTS*BLOCK+(size_t)ids[r][l][e]*BLOCK; size_t rb=BLOCK/4096;
                    acc=_mm256_xor_si256(acc,rd(buf+off+rb*rows*id,rb*rows)); }
                spin_wait(&ph);
            }
        }
        pthread_barrier_wait(&bar); if(id==0){ t1=now(); samples[r]=t1-t0; }
    }
    sink+=_mm256_extract_epi64(acc,0); return 0;
}
static int cmp(const void*a,const void*b){ double x=*(double*)a,y=*(double*)b; return x<y?-1:x>y; }
static int parse(const char*s,int*o){ int n=0; char*d=strdup(s); for(char*t=strtok(d,",");t;t=strtok(0,",")){ int a,b; if(sscanf(t,"%d-%d",&a,&b)==2) for(;a<=b;a++)o[n++]=a; else o[n++]=atoi(t);} free(d); return n; }

int main(int c,char**v){
    if(c<4){ fprintf(stderr,"see header\n"); return 1; }
    int nodes[8],nn=parse(v[3],nodes); T=parse(v[2],cpus); mode=!strcmp(v[1],"exp");
    int lat=!strcmp(v[1],"lat"); double gib=c>4?atof(v[4]):8; reps=c>5?atoi(v[5]):5; if(lat) gib=1;
    if(mode){ len=(size_t)LAYERS*2*EXPERTS*BLOCK; if(gib<44.7) {} }
    else len=(size_t)(gib*(1ull<<30));
    buf=mmap(0,len,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0); if(buf==MAP_FAILED){perror("mmap");return 1;}
    unsigned long mask=0; for(int i=0;i<nn;i++) mask|=1ul<<nodes[i];
    if(mbind(buf,len,nn>1?MPOL_INTERLEAVE:MPOL_BIND,&mask,64,0)){perror("mbind");return 1;}
    if(getenv("THP")) madvise(buf,len,MADV_HUGEPAGE);
    #pragma omp parallel for num_threads(16) schedule(static)
    for(size_t i=0;i<len;i+=4096) buf[i]=(uint8_t)(i>>12)|1;
    if(lat){
        cpu_set_t s; CPU_ZERO(&s); CPU_SET(cpus[0],&s); sched_setaffinity(0,sizeof s,&s);
        size_t n=len/4096; uint32_t*p=malloc(n*4); for(size_t i=0;i<n;i++)p[i]=i; srand48(1);
        for(size_t i=n-1;i>0;i--){ size_t j=lrand48()%i; uint32_t t=p[i];p[i]=p[j];p[j]=t; }
        for(size_t i=0;i<n;i++) *(uint32_t*)(buf+(size_t)i*4096+(i*64&4032))=p[i];
        uint32_t x=0; size_t N=2000000; double a=now(); for(size_t i=0;i<N;i++) x=*(volatile uint32_t*)(buf+(size_t)x*4096+((size_t)x*64&4032)); double b=now();
        printf("lat,cpu%d,node%s,%.1f ns (THP=%s)%s\n",cpus[0],v[3],(b-a)/N*1e9,getenv("THP")?"on":"off",x==0xffffffff?"!":""); return 0;
    }
    ids=malloc(sizeof(*ids)*reps); srand48(7); for(int r=0;r<reps;r++)for(int l=0;l<LAYERS;l++)for(int e=0;e<USED;e++) ids[r][l][e]=lrand48()%EXPERTS;
    pthread_barrier_init(&bar,0,T); pthread_t th[256]; for(int i=0;i<T;i++)pthread_create(&th[i],0,work,(void*)(intptr_t)i); for(int i=0;i<T;i++)pthread_join(th[i],0);
    qsort(samples,reps,8,cmp); double m=samples[reps/2]; size_t bytes=mode?(size_t)LAYERS*2*USED*BLOCK:(len/T&~(size_t)4095)*T;
    printf("%s,T=%d,cpus=%s,nodes=%s,median %.2f GB/s (min %.2f max %.2f),%.2f ms\n",v[1],T,v[2],v[3],bytes/m/1e9,bytes/samples[reps-1]/1e9,bytes/samples[0]/1e9,m*1e3);
}
