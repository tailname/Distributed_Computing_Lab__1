#include <math.h>
#include <omp.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static const double C = 1.0;  /* температура на границе */
static int max_iters = 1000000;  /* ограничение на число итераций */

static int N;      /* число внутренних узлов по каждой оси */
static double h2;  /* h^2 */
static double *f;  /* правая часть f(x_i, y_j) */

#define IDX(i, j) ((size_t)(i) * (N + 2) + (j))

static double *new_grid(void) {
    double *u = malloc((size_t)(N + 2) * (N + 2) * sizeof(double));
    for (size_t k = 0; k < (size_t)(N + 2) * (N + 2); k++) u[k] = C;
    return u;
}

/* Один шаг Гаусса–Зейделя по прямоугольнику строк [i0, i1) и столбцов [j0, j1).
   Возвращает максимальное изменение значения в этом прямоугольнике. */
static double sweep(double *u, int i0, int i1, int j0, int j1) {
    double dmax = 0.0;
    for (int i = i0; i < i1; i++)
        for (int j = j0; j < j1; j++) {
            double old = u[IDX(i, j)];
            double nw = 0.25 * (u[IDX(i - 1, j)] + u[IDX(i + 1, j)] +
                                u[IDX(i, j - 1)] + u[IDX(i, j + 1)] - h2 * f[IDX(i, j)]);
            u[IDX(i, j)] = nw;
            double d = fabs(nw - old);
            if (d > dmax) dmax = d;
        }
    return dmax;
}

/* Последовательный Гаусс–Зейдель: обход всей сетки по строкам. */
static int solve_seq(double *u, double eps, double *dmax_out) {
    int iters = 0;
    double dmax;
    do {
        dmax = sweep(u, 1, N + 1, 1, N + 1);
        iters++;
    } while (dmax >= eps && iters < max_iters);
    *dmax_out = dmax;
    return iters;
}

/* Волновая схема. Сетка делится на NB x NB блоков размера B x B.
   За одну итерацию метода блоки обрабатываются по побочным диагоналям
   (волнам) k = bi + bj = 0, 1, ..., 2NB-2. Блоки одной волны независимы
   (соседи по шаблону — блоки предыдущей и следующей волны), поэтому
   обрабатываются параллельно. Порядок вычислений для каждого узла тот же,
   что и в последовательном методе, так что результат совпадает точно. */
static int solve_wave(double *u, int B, double eps, double *dmax_out) {
    int NB = (N + B - 1) / B;
    int iters = 0;
    double dmax;
    do {
        dmax = 0.0;
        for (int k = 0; k <= 2 * NB - 2; k++) {
            int lo = k < NB ? 0 : k - NB + 1;
            int hi = k < NB ? k : NB - 1;
            #pragma omp parallel for schedule(static) reduction(max : dmax)
            for (int bi = lo; bi <= hi; bi++) {
                int bj = k - bi;
                int i0 = 1 + bi * B, i1 = i0 + B < N + 1 ? i0 + B : N + 1;
                int j0 = 1 + bj * B, j1 = j0 + B < N + 1 ? j0 + B : N + 1;
                double d = sweep(u, i0, i1, j0, j1);
                if (d > dmax) dmax = d;
            }
        }
        iters++;
    } while (dmax >= eps && iters < max_iters);
    *dmax_out = dmax;
    return iters;
}

static double exact_error(const double *u) {
    double h = 1.0 / (N + 1), err = 0.0;
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= N; j++) {
            double e = fabs(u[IDX(i, j)] - (C + sin(M_PI * i * h) * sin(M_PI * j * h)));
            if (e > err) err = e;
        }
    return err;
}

int main(int argc, char **argv) {
    if (argc < 3) {
        fprintf(stderr, "usage: %s seq|wave|check N [threads] [block] [eps] [max_iters]\n", argv[0]);
        return 1;
    }
    const char *mode = argv[1];
    N = atoi(argv[2]);
    if (argc >= 4) omp_set_num_threads(atoi(argv[3]));
    int B = argc >= 5 ? atoi(argv[4]) : 64;
    double eps = argc >= 6 ? atof(argv[5]) : 1e-6;
    if (argc >= 7) max_iters = atoi(argv[6]);

    double h = 1.0 / (N + 1);
    h2 = h * h;
    f = calloc((size_t)(N + 2) * (N + 2), sizeof(double));
    for (int i = 1; i <= N; i++)
        for (int j = 1; j <= N; j++)
            f[IDX(i, j)] = -2.0 * M_PI * M_PI * sin(M_PI * i * h) * sin(M_PI * j * h);

    int threads = omp_get_max_threads();
    double dmax;

    if (strcmp(mode, "check") == 0) {
        double *a = new_grid(), *b = new_grid();
        int ia = solve_seq(a, eps, &dmax);
        int ib = solve_wave(b, B, eps, &dmax);
        double diff = 0.0;
        for (size_t k = 0; k < (size_t)(N + 2) * (N + 2); k++)
            if (fabs(a[k] - b[k]) > diff) diff = fabs(a[k] - b[k]);
        printf("iters_seq=%d iters_wave=%d max_diff=%.3e\n", ia, ib, diff);
        return 0;
    }

    double *u = new_grid();
    double t0 = omp_get_wtime();
    int iters;
    if (strcmp(mode, "seq") == 0) {
        iters = solve_seq(u, eps, &dmax);
        threads = 1;
        B = N;
    } else {
        iters = solve_wave(u, B, eps, &dmax);
    }
    double t1 = omp_get_wtime();

    printf("%s %d %d %d %d %.6f %.3e %.3e\n", mode, N, threads, B, iters, t1 - t0, dmax,
           exact_error(u));
    return 0;
}
