#define _POSIX_C_SOURCE 200809L
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <limits.h>
#include <math.h>
#include <omp.h>

typedef struct { double x, y; } Point;
typedef struct { Point *v; size_t n; } Hull;

static void die(const char *message) { fprintf(stderr, "Error: %s\n", message); exit(EXIT_FAILURE); }
static Point *alloc_points(size_t n) {
    if (n > SIZE_MAX / sizeof(Point)) die("array size overflow");
    Point *p = malloc((n ? n : 1) * sizeof(Point));
    if (!p) die("out of memory");
    return p;
}
static int cmp_point(const void *a, const void *b) {
    const Point *p = a, *q = b;
    if (p->x < q->x) return -1;
    if (p->x > q->x) return 1;
    return (p->y > q->y) - (p->y < q->y);
}
static long double cross(Point a, Point b, Point c) {
    return ((long double)b.x-a.x)*((long double)c.y-a.y)
         - ((long double)b.y-a.y)*((long double)c.x-a.x);
}
static long double dist2(Point a, Point b) {
    long double x=(long double)a.x-b.x, y=(long double)a.y-b.y;
    return x*x+y*y;
}
static size_t next(size_t i, size_t n) { return (i+1 == n) ? 0 : i+1; }
static size_t prev(size_t i, size_t n) { return i ? i-1 : n-1; }


static Hull base_hull(const Point *p, size_t n) {
    Point *v=alloc_points(2*n);
    size_t k=0;
    for (size_t i=0;i<n;++i) {
        while (k>=2 && cross(v[k-2],v[k-1],p[i])<=0) --k;
        v[k++]=p[i];
    }
    size_t lower=k;
    if (n>1) {
        for (size_t i=n-1;i-- > 0;) {
            while (k>lower && cross(v[k-2],v[k-1],p[i])<=0) --k;
            v[k++]=p[i];
        }
        --k;
    }
    Hull h={v,k};
    return h;
}
static size_t rightmost(const Hull *h) {
    size_t best=0;
    for (size_t i=1;i<h->n;++i)
        if (h->v[i].x > h->v[best].x ||
            (h->v[i].x == h->v[best].x && h->v[i].y < h->v[best].y)) best=i;
    return best;
}
static size_t leftmost(const Hull *h) {
    size_t best=0;
    for (size_t i=1;i<h->n;++i)
        if (h->v[i].x < h->v[best].x ||
            (h->v[i].x == h->v[best].x && h->v[i].y < h->v[best].y)) best=i;
    return best;
}

// Поиск общей верхней или нижней касательной двух выпуклых оболочек.
static void find_tangent(const Hull *l, const Hull *r, int upper, 
                         size_t *li, size_t *rj) {
    size_t i=rightmost(l), j=leftmost(r);
    size_t steps=0, maxsteps=4*(l->n+r->n)+16;
    for (;;) {
        int moved=0;
        if (l->n>1) {
            size_t ni=upper ? next(i,l->n) : prev(i,l->n);
            long double c=cross(l->v[i],r->v[j],l->v[ni]);
            if ((upper && c>0) || (!upper && c<0) ||
                (c==0 && dist2(r->v[j],l->v[ni])>dist2(r->v[j],l->v[i]))) {
                i=ni; moved=1;
            }
        }
        if (r->n>1) {
            size_t nj=upper ? prev(j,r->n) : next(j,r->n);
            long double c=cross(l->v[i],r->v[j],r->v[nj]);
            if ((upper && c>0) || (!upper && c<0) ||
                (c==0 && dist2(l->v[i],r->v[nj])>dist2(l->v[i],r->v[j]))) {
                j=nj; moved=1;
            }
        }
        if (!moved) break;
        if (++steps>maxsteps) die("tangent search failed to converge");
    }
    *li=i; *rj=j;
}
// Объединение двух оболочек по найденным касательным.
static Hull merge_hulls(Hull l, Hull r) {
    if (l.n==1 && r.n==1) {
        Hull h={alloc_points(2),2};
        h.v[0]=l.v[0]; h.v[1]=r.v[0];
        free(l.v); free(r.v);
        return h;
    }
    size_t lu,ru,ld,rd;
    find_tangent(&l,&r,1,&lu,&ru);
    find_tangent(&l,&r,0,&ld,&rd);
    Point *v=alloc_points(l.n+r.n);
    size_t k=0;
    size_t i=rd; 
    for (;;) {
        v[k++]=r.v[i];
        if (i==ru) break;
        i=next(i,r.n);
    }

    i=lu; 
    for (;;) {
        v[k++]=l.v[i];
        if (i==ld) break;
        i=next(i,l.n);
    }
    size_t out=0;
    for (size_t t=0;t<k;++t) {
        if (out && cmp_point(&v[out-1],&v[t])==0) continue;
        v[out++]=v[t];
    }
    if (out>1 && cmp_point(&v[0],&v[out-1])==0) --out;
    if (out>2) {
        size_t m=out, write=0;
        Point *clean=alloc_points(m);
        for (size_t t=0;t<m;++t) {
            Point a=v[(t+m-1)%m], b=v[t], c=v[(t+1)%m];
            if (cross(a,b,c)>0) clean[write++]=b;
        }
        if (write) { free(v); v=clean; out=write; }
        else free(clean);
    }
    free(l.v); free(r.v);
    Hull h={v,out};
    return h;
}
static Hull build_hull(const Point *p, size_t n, size_t cutoff) {
    if (n<=2) return base_hull(p,n); 
    size_t mid=n/2;
    if (p[mid-1].x == p[mid].x) {
        size_t a=mid,b=mid;
        while (a>0 && p[a-1].x==p[mid].x) --a;
        while (b<n && p[b].x==p[mid].x) ++b;
        if (a==0 && b==n) return base_hull(p,n);
        if (a==0) mid=b;
        else if (b==n) mid=a;
        else mid=(mid-a <= b-mid) ? a : b;
    }
    Hull l,r;
    if (n>=cutoff) {
    // Порог ограничивает создание новых задач OpenMP для небольших подзадач.
    #pragma omp task shared(l) firstprivate(p,mid,cutoff)
    l=build_hull(p,mid,cutoff);

    r=build_hull(p+mid,n-mid,cutoff);

    #pragma omp taskwait
} else {
    l=build_hull(p,mid,cutoff);
    r=build_hull(p+mid,n-mid,cutoff);
}
    return merge_hulls(l,r);
}

int main(int argc,char **argv) {
    if (argc<2 || argc>4) {
        fprintf(stderr,"Usage: %s input.txt [threads] [task_cutoff]\n",argv[0]);
        return EXIT_FAILURE;
    }
    int threads=omp_get_max_threads();
    if (argc>=3) {
        char *end; long t=strtol(argv[2],&end,10);
        if (*end || t<1 || t>INT_MAX) die("invalid thread count");
        threads=(int)t;
    }
    size_t cutoff=32768;
    if (argc==4) {
        char *end; unsigned long long t=strtoull(argv[3],&end,10);
        if (*end || t<128 || t>SIZE_MAX) die("invalid task cutoff");
        cutoff=(size_t)t;
    }
    FILE *in=fopen(argv[1],"r");
    if (!in) { perror(argv[1]); return EXIT_FAILURE; }
    size_t n;
    if (fscanf(in,"%zu",&n)!=1 || n<1 || n>100000000) die("N must be 1..100000000");
    Point *p=alloc_points(n);
    double start=omp_get_wtime();
    for (size_t i=0;i<n;++i) {
        if (fscanf(in,"%lf %lf",&p[i].x,&p[i].y)!=2 ||
            !isfinite(p[i].x) || !isfinite(p[i].y)) die("invalid coordinates");
    }
    fclose(in);
    double read_time=omp_get_wtime()-start;
    start=omp_get_wtime();

    qsort(p,n,sizeof(Point),cmp_point);
    size_t unique=0;
    for (size_t i=0;i<n;++i)
        if (!unique || cmp_point(&p[i],&p[unique-1])) p[unique++]=p[i];
    double sort_time=omp_get_wtime()-start;
    start=omp_get_wtime();
    Hull h;
    // Один поток запускает рекурсию, остальные выполняют доступные задачи OpenMP.
    #pragma omp parallel num_threads(threads) 
    {
        #pragma omp single
        h=build_hull(p,unique,cutoff);
    }
    double hull_time=omp_get_wtime()-start;
    printf("%zu\n",h.n);
    for (size_t i=0;i<h.n;++i) printf("%.17g %.17g\n",h.v[i].x,h.v[i].y);
    fprintf(stderr,"METRICS n=%zu unique=%zu vertices=%zu threads=%d read=%.9f sort=%.9f hull=%.9f compute=%.9f\n",
            n,unique,h.n,threads,read_time,sort_time,hull_time,sort_time+hull_time);
    free(h.v); free(p);
    return EXIT_SUCCESS;
}
