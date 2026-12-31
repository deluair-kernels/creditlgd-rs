#include <stdio.h>
#include <stdlib.h>
#include <time.h>
#include <math.h>

static void replay(size_t n, size_t m, const double *restrict l, const double *restrict b,
                   const double *restrict rates, double *restrict out) {
    for (size_t t=0; t<m; ++t) {
        if (!isfinite(rates[t])) abort();
        double lanes[8]={0};
        size_t i=0;
        for (; i+8<=n; i+=8) {
            for (size_t j=0; j<8; ++j) {
                double gap=l[i+j]*rates[t]-b[i+j];
                lanes[j]+=gap>0 ? gap : 0;
            }
        }
        double sum=0;
        for (int j=0; j<8; ++j) sum+=lanes[j];
        for (; i<n; ++i) {
            double gap=l[i]*rates[t]-b[i];
            sum+=gap>0 ? gap : 0;
        }
        if (!isfinite(sum)) abort();
        out[t]=sum;
    }
}

#define BINS 65536
typedef struct {double k,l,b;} Point;
static int compare(const void *a,const void *b) {
    const Point *x=a, *y=b;
    return (x->k>y->k)-(x->k<y->k);
}
typedef struct { double l,b,next; size_t start; } Bucket;
static void indexed(const Point *p,size_t n,const Bucket *bins,
                    const double *rates,size_t m,double *out) {
    for (size_t t=0;t<m;++t) {
        double r=rates[t];
        size_t i=r<=0 ? 0 : (r>=1 ? BINS-1 : (size_t)(r*BINS));
        Bucket slot=bins[i];
        double v=slot.l*r-slot.b;
        if (r>slot.next) {
            size_t lo=slot.start+1,hi=i+1<BINS ? bins[i+1].start : n;
            while (lo<hi) {
                size_t mid=(lo+hi)/2;
                if (p[mid+1].k<r) lo=mid+1;
                else hi=mid;
            }
            v=p[lo].l*r-p[lo].b;
        }
        if (!isfinite(v)) abort();
        out[t]=v>0 ? v : 0;
    }
}

int main(int argc,char **argv) {
    if (argc!=3) return 1;
    size_t n=strtoul(argv[1],NULL,10), m=strtoul(argv[2],NULL,10);
    if (!n || !m || n>10000000 || m>10000000) return 1;
    double *data=malloc((3*n+m)*sizeof(double)), *out=malloc(m*sizeof(double));
    FILE *file=fopen("target/stress.bin","rb");
    if (!data || !out || !file || fread(data,sizeof(double),3*n+m,file)!=3*n+m) return 1;
    fclose(file);
    for (size_t i=0;i<n;++i) data[n+i]-=0.08*data[2*n+i];
    Point *points=calloc(n+1,sizeof(Point));
    if (!points) return 1;
    size_t count=0, j=0;
    Bucket *bins=malloc(BINS*sizeof(Bucket));
    if (!bins) return 1;
    for (size_t i=0;i<n;++i) {
        double l=data[i], b=data[n+i];
        if (l==0) points[0].b+=fmin(0,b);
        else points[++count]=(Point){b/l,l,b};
    }
    qsort(points+1,count,sizeof(Point),compare);
    for (size_t i=1;i<=count;++i) {
        points[i].l+=points[i-1].l;
        points[i].b+=points[i-1].b;
    }
    for (size_t i=0;i<BINS;++i) {
        while (i && j<count && points[j+1].k<(double)i/BINS) ++j;
        bins[i]=(Bucket){points[j].l,points[j].b,j<count ? points[j+1].k : INFINITY,j};
    }
    for (int mode=0;mode<2;++mode) for (int i=0; i<12; ++i) {
        int repeats=mode ? 10000 : 10;
        struct timespec a,b;
        clock_gettime(CLOCK_MONOTONIC,&a);
        for (int k=0;k<repeats;++k) {
            __asm__ volatile("" ::: "memory");
            if (mode) indexed(points,count,bins,data+3*n,m,out);
            else replay(n,m,data,data+n,data+3*n,out);
            __asm__ volatile("" ::: "memory");
        }
        clock_gettime(CLOCK_MONOTONIC,&b);
        if (i>=3) {
            printf("%.17g", ((b.tv_sec-a.tv_sec)*1e9+b.tv_nsec-a.tv_nsec)/repeats);
            for (size_t t=0;t<m;++t) printf(" %.17g",out[t]);
            puts("");
        }
    }
    free(bins);
    free(points);
    free(data);
    free(out);
}
