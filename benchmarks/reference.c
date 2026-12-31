#include <stdio.h>
#include <time.h>
#define N (1<<20)
static double d[N], l[N], c[N], p[N], q[N], s[N];

__attribute__((noinline)) static double portfolio(void) {
    double lanes[8] = {0};
    for (int k=0; k<N; k+=8) for (int i=k; i<k+8; ++i)
        lanes[i%8] += (d[i]+(l[i]-d[i])*c[i])*p[i]*(1-q[i])*s[i];
    double sum=0;
    for (int j=0; j<8; ++j) sum+=lanes[j];
    return sum;
}
int main(void) {
    for (int i=0; i<N; ++i) {
        d[i]=i&1023;
        l[i]=d[i]+(i>>10)+1;
        c[i]=((i>>2)&31)/32.;
        p[i]=((i>>7)&31)/512.;
        q[i]=((i>>12)&31)/32.;
        s[i]=((i>>15)&31)/32.;
    }
    for (int i=0; i<14; ++i) {
        struct timespec a,b;
        clock_gettime(CLOCK_MONOTONIC,&a);
        __asm__ volatile("" ::: "memory");
        double sum=portfolio();
        __asm__ volatile("" : : "m"(sum) : "memory");
        clock_gettime(CLOCK_MONOTONIC,&b);
        if (i>=3) printf("%lld %.17f\n",(long long)(b.tv_sec-a.tv_sec)*1000000000+b.tv_nsec-a.tv_nsec,sum);
    }
}
