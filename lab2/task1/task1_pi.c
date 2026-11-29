#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>

int main(int argc, char **argv) {
    if (argc < 2) {
        fprintf(stderr, "usage: %s N [threads]\n", argv[0]);
        return 1;
    }
    long long n = atoll(argv[1]);
    if (argc >= 3) omp_set_num_threads(atoi(argv[2]));

    long long hits = 0;
    int threads = 1;

    double t0 = omp_get_wtime();
    #pragma omp parallel reduction(+ : hits)
    {
        #pragma omp single
        threads = omp_get_num_threads();

        /* У каждого потока своё состояние генератора: общий rand()
           не потокобезопасен и не даёт ускорения. */
        unsigned int seed = 12345u + 7919u * (unsigned int)omp_get_thread_num();

        #pragma omp for schedule(static)
        for (long long i = 0; i < n; i++) {
            double x = 2.0 * rand_r(&seed) / RAND_MAX - 1.0;
            double y = 2.0 * rand_r(&seed) / RAND_MAX - 1.0;
            if (x * x + y * y <= 1.0) hits++;
        }
    }
    double t1 = omp_get_wtime();

    double pi = 4.0 * (double)hits / (double)n;
    printf("%lld %d %.10f %.3e %.6f\n", n, threads, pi, fabs(pi - M_PI), t1 - t0);
    return 0;
}
