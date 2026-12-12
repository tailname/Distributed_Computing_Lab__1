#include <mpi.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <limits.h>
#include <errno.h>

// Размер части: остаток распределяется между первыми процессами
static int part_size(int total, int parts, int index) {
    return total / parts + (index < total % parts);
}

// Смещение начала части
static int part_offset(int total, int parts, int index) {
    int rest = total % parts;
    return index * (total / parts) + (index < rest ? index : rest);
}

// Выделяем память, в том числе для процессов с пустыми частями
static double *allocate_doubles(size_t count, int zero) {
    if (count == 0) {
        count = 1;
    }

    double *ptr = zero ? calloc(count, sizeof(double))
                       : malloc(count * sizeof(double));
    if (ptr == NULL) {
        fprintf(stderr, "Memory allocation failed.\n");
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }
    return ptr;
}

// Чтение положительного целого аргумента
static int parse_positive(const char *arg) {
    char *end;
    errno = 0;
    long value = strtol(arg, &end, 10);
    if (errno || end == arg || *end || value <= 0 || value > INT_MAX) {
        return 0;
    }
    return (int)value;
}

// Последовательное умножение для проверки корректности
void matvec_serial(const double *A, const double *x,
                   double *y, int m, int n) {
    for (int i = 0; i < m; i++) {
        y[i] = 0.0;

        for (int j = 0; j < n; j++) {
            y[i] += A[i * n + j] * x[j];
        }
    }
}

// 1. Разбиение по строкам
void matvec_rows(const double *A, double *x,
                 double *y, int m, int n, int rank, int size) {

    int rows = part_size(m, size, rank);

    int row_counts[size], row_displs[size];
    int counts[size], displs[size];

    for (int p = 0; p < size; p++) {
        row_counts[p] = part_size(m, size, p);
        row_displs[p] = part_offset(m, size, p);
        counts[p] = row_counts[p] * n;
        displs[p] = row_displs[p] * n;
    }

    double *local_A = allocate_doubles((size_t)rows * n, 0);
    double *local_y = allocate_doubles(rows, 1);

    // Передаём полный вектор всем процессам
    MPI_Bcast(x, n, MPI_DOUBLE, 0, MPI_COMM_WORLD);

    // Распределяем строки матрицы
    if (m % size == 0) {
        MPI_Scatter(A, rows * n, MPI_DOUBLE,
                    local_A, rows * n, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(A, counts, displs, MPI_DOUBLE,
                     local_A, rows * n, MPI_DOUBLE,
                     0, MPI_COMM_WORLD);
    }

    // Каждый процесс вычисляет свою часть результата
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < n; j++) {
            local_y[i] += local_A[i * n + j] * x[j];
        }
    }

    // Собираем итоговый вектор
    if (m % size == 0) {
        MPI_Gather(local_y, rows, MPI_DOUBLE,
                   y, rows, MPI_DOUBLE,
                   0, MPI_COMM_WORLD);
    } else {
        MPI_Gatherv(local_y, rows, MPI_DOUBLE,
                    y, row_counts, row_displs, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    }

    free(local_A);
    free(local_y);
}

// 2. Разбиение по столбцам
void matvec_cols(const double *A, const double *x,
                 double *y, int m, int n, int rank, int size) {

    int cols = part_size(n, size, rank);

    int col_counts[size], col_displs[size];
    int counts[size], displs[size];

    for (int p = 0; p < size; p++) {
        col_counts[p] = part_size(n, size, p);
        col_displs[p] = part_offset(n, size, p);
        counts[p] = m * col_counts[p];
        displs[p] = m * col_displs[p];
    }

    double *packed_A = NULL;

    double *local_A = allocate_doubles((size_t)m * cols, 0);
    double *local_x = allocate_doubles(cols, 0);
    double *local_y = allocate_doubles(m, 1);

    // Упаковываем столбцы для распределения
    if (rank == 0) {
        packed_A = allocate_doubles((size_t)m * n, 0);

        for (int p = 0; p < size; p++) {
            int p_cols = col_counts[p];

            for (int i = 0; i < m; i++) {
                for (int j = 0; j < p_cols; j++) {
                    packed_A[displs[p] + i * p_cols + j] =
                        A[i * n + col_displs[p] + j];
                }
            }
        }
    }

    // Распределяем столбцы матрицы
    if (n % size == 0) {
        MPI_Scatter(packed_A, m * cols, MPI_DOUBLE,
                    local_A, m * cols, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(packed_A, counts, displs, MPI_DOUBLE,
                     local_A, m * cols, MPI_DOUBLE,
                     0, MPI_COMM_WORLD);
    }

    // Распределяем соответствующие части вектора
    if (n % size == 0) {
        MPI_Scatter(x, cols, MPI_DOUBLE,
                    local_x, cols, MPI_DOUBLE,
                    0, MPI_COMM_WORLD);
    } else {
        MPI_Scatterv(x, col_counts, col_displs, MPI_DOUBLE,
                     local_x, cols, MPI_DOUBLE,
                     0, MPI_COMM_WORLD);
    }

    // Вычисляем частичные результаты
    for (int i = 0; i < m; i++) {
        for (int j = 0; j < cols; j++) {
            local_y[i] += local_A[i * cols + j] * local_x[j];
        }
    }

    // Складываем частичные векторы
    MPI_Reduce(local_y, y, m, MPI_DOUBLE,
               MPI_SUM, 0, MPI_COMM_WORLD);

    free(packed_A);
    free(local_A);
    free(local_x);
    free(local_y);
}

// 3. Разбиение по блокам
void matvec_blocks(const double *A, const double *x,
                   double *y, int m, int n, int rank, int size) {

    // Определяем размеры двумерной сетки процессов
    int dims[2] = {0, 0};
    MPI_Dims_create(size, 2, dims);

    int grid_rows = dims[0];
    int grid_cols = dims[1];

    int process_row = rank / grid_cols;
    int process_col = rank % grid_cols;

    int block_rows = part_size(m, grid_rows, process_row);
    int block_cols = part_size(n, grid_cols, process_col);

    // Смещения MPI_Scatterv должны помещаться в int
    if ((long long)grid_rows * n > INT_MAX) {
        if (rank == 0) {
            fprintf(stderr, "Packed vector is too large for MPI counts.\n");
        }
        MPI_Abort(MPI_COMM_WORLD, 1);
        exit(1);
    }

    int row_counts[grid_rows], row_displs[grid_rows];
    int col_counts[grid_cols], col_displs[grid_cols];

    for (int r = 0; r < grid_rows; r++) {
        row_counts[r] = part_size(m, grid_rows, r);
        row_displs[r] = part_offset(m, grid_rows, r);
    }

    for (int c = 0; c < grid_cols; c++) {
        col_counts[c] = part_size(n, grid_cols, c);
        col_displs[c] = part_offset(n, grid_cols, c);
    }

    int counts[size], displs[size];
    int x_counts[size], x_displs[size];

    int offset = 0;
    for (int p = 0; p < size; p++) {
        int pr = p / grid_cols;
        int pc = p % grid_cols;

        counts[p] = row_counts[pr] * col_counts[pc];
        displs[p] = offset;
        offset += counts[p];

        x_counts[p] = col_counts[pc];
        x_displs[p] = pr * n + col_displs[pc];
    }

    double *packed_A = NULL;
    double *packed_x = NULL;

    double *local_A = allocate_doubles(
        (size_t)block_rows * block_cols, 0
    );

    double *local_x = allocate_doubles(block_cols, 0);
    double *local_y = allocate_doubles(block_rows, 1);

    // Упаковываем блоки матрицы и части вектора
    if (rank == 0) {
        packed_A = allocate_doubles((size_t)m * n, 0);

        packed_x = allocate_doubles(
            (size_t)grid_rows * n, 0
        );

        for (int p = 0; p < size; p++) {
            int pr = p / grid_cols;
            int pc = p % grid_cols;

            int p_rows = row_counts[pr];
            int p_cols = col_counts[pc];

            for (int i = 0; i < p_rows; i++) {
                for (int j = 0; j < p_cols; j++) {
                    packed_A[
                        displs[p] + i * p_cols + j
                    ] = A[
                        (row_displs[pr] + i) * n
                        + col_displs[pc] + j
                    ];
                }
            }

            for (int j = 0; j < p_cols; j++) {
                packed_x[x_displs[p] + j] =
                    x[col_displs[pc] + j];
            }
        }
    }

    // Распределяем блоки матрицы
    if (m % grid_rows == 0 && n % grid_cols == 0) {
        MPI_Scatter(
            packed_A, block_rows * block_cols, MPI_DOUBLE,
            local_A, block_rows * block_cols, MPI_DOUBLE,
            0, MPI_COMM_WORLD
        );
    } else {
        MPI_Scatterv(
            packed_A, counts, displs, MPI_DOUBLE,
            local_A, block_rows * block_cols, MPI_DOUBLE,
            0, MPI_COMM_WORLD
        );
    }

    // Распределяем части вектора
    if (n % grid_cols == 0) {
        MPI_Scatter(
            packed_x, block_cols, MPI_DOUBLE,
            local_x, block_cols, MPI_DOUBLE,
            0, MPI_COMM_WORLD
        );
    } else {
        MPI_Scatterv(
            packed_x, x_counts, x_displs, MPI_DOUBLE,
            local_x, block_cols, MPI_DOUBLE,
            0, MPI_COMM_WORLD
        );
    }

    // Умножаем локальный блок на часть вектора
    for (int i = 0; i < block_rows; i++) {
        for (int j = 0; j < block_cols; j++) {
            local_y[i] += local_A[i * block_cols + j] * local_x[j];
        }
    }

    // Создаём коммуникаторы для строк сетки
    MPI_Comm row_comm;

    MPI_Comm_split(
        MPI_COMM_WORLD,
        process_row,
        process_col,
        &row_comm
    );

    double *row_y = allocate_doubles(block_rows, 1);

    // Складываем результаты по горизонтали
    MPI_Reduce(
        local_y, row_y, block_rows,
        MPI_DOUBLE, MPI_SUM, 0, row_comm
    );

    // Создаём коммуникатор из первых процессов каждой строки
    MPI_Comm leaders_comm;

    MPI_Comm_split(
        MPI_COMM_WORLD,
        process_col == 0 ? 0 : MPI_UNDEFINED,
        process_row,
        &leaders_comm
    );

    // Собираем части итогового вектора
    if (process_col == 0) {
        if (m % grid_rows == 0) {
            MPI_Gather(
                row_y, block_rows, MPI_DOUBLE,
                y, block_rows, MPI_DOUBLE,
                0, leaders_comm
            );
        } else {
            MPI_Gatherv(
                row_y, block_rows, MPI_DOUBLE,
                y, row_counts, row_displs, MPI_DOUBLE,
                0, leaders_comm
            );
        }

        MPI_Comm_free(&leaders_comm);
    }

    MPI_Comm_free(&row_comm);

    free(packed_A);
    free(packed_x);
    free(local_A);
    free(local_x);
    free(local_y);
    free(row_y);
}

// Максимальная абсолютная ошибка
double max_error(const double *y, const double *reference, int n) {
    double error = 0.0;

    for (int i = 0; i < n; i++) {
        double diff = fabs(y[i] - reference[i]);

        if (diff > error) {
            error = diff;
        }
    }

    return error;
}

int main(int argc, char **argv) {

    MPI_Init(&argc, &argv);

    int rank, size;

    MPI_Comm_rank(MPI_COMM_WORLD, &rank);
    MPI_Comm_size(MPI_COMM_WORLD, &size);

    if (argc != 4 && argc != 5) {
        if (rank == 0) {
            printf("Usage: %s <n> <rows|cols|blocks> <repeats>\n", argv[0]);
            printf("       %s <m> <n> <rows|cols|blocks> <repeats>\n", argv[0]);
        }

        MPI_Finalize();
        return 1;
    }

    int rectangular_format = (argc == 5);
    int m = parse_positive(argv[1]);
    int n = rectangular_format ? parse_positive(argv[2]) : m;
    const char *method = argv[argc - 2];
    int repeats = parse_positive(argv[argc - 1]);

    if (m <= 0 || n <= 0 || repeats <= 0 ||
        (long long)m * n > INT_MAX) {
        if (rank == 0) {
            printf("Invalid matrix size or number of repetitions.\n");
            printf("Dimensions must be positive and m*n must not exceed INT_MAX.\n");
        }

        MPI_Finalize();
        return 1;
    }

    if (strcmp(method, "rows") != 0 &&
        strcmp(method, "cols") != 0 &&
        strcmp(method, "blocks") != 0) {

        if (rank == 0) {
            printf("Unknown method: %s\n", method);
        }

        MPI_Finalize();
        return 1;
    }

    double *A = NULL;
    double *x = allocate_doubles(n, 0);
    double *y = NULL;
    double *reference = NULL;

    // Исходные данные создаются на нулевом процессе
    if (rank == 0) {
        A = allocate_doubles((size_t)m * n, 0);
        y = allocate_doubles(m, 1);
        reference = allocate_doubles(m, 1);

        srand(42);

        for (size_t i = 0; i < (size_t)m * n; i++) {
            A[i] = (double)rand() / RAND_MAX;
        }

        for (int i = 0; i < n; i++) {
            x[i] = (double)rand() / RAND_MAX;
        }

        // Эталонный результат для проверки
        matvec_serial(A, x, reference, m, n);
    }

    double total_time = 0.0;

    // Первый запуск используется для прогрева
    for (int r = -1; r < repeats; r++) {

        MPI_Barrier(MPI_COMM_WORLD);

        double start = MPI_Wtime(); // Начало измерения времени
        // в замер входят: вычисления, распределение данных, упаковка матрицы и сбор результатов

        if (strcmp(method, "rows") == 0) {
            matvec_rows(A, x, y, m, n, rank, size);
        }
        else if (strcmp(method, "cols") == 0) {
            matvec_cols(A, x, y, m, n, rank, size);
        }
        else {
            matvec_blocks(A, x, y, m, n, rank, size);
        }

        double local_time = MPI_Wtime() - start; // Записываем локальное время выполнения
        double elapsed = 0.0;

        // Время самого медленного процесса
        MPI_Reduce(
            &local_time, &elapsed, 1,
            MPI_DOUBLE, MPI_MAX, 0, MPI_COMM_WORLD
        );

        if (rank == 0 && r >= 0) {
            total_time += elapsed;
        }
    }

    int valid = 1;

    if (rank == 0) {
        double error = max_error(y, reference, m);
        double avg_time = total_time / repeats;

        valid = error < 1e-8;

        if (rectangular_format) {
            fprintf(stderr,
                    "Method: %s | Matrix: %d x %d | Processes: %d | "
                    "Time: %.9f s | Error: %.3e | %s\n",
                    method, m, n, size, avg_time, error,
                    valid ? "OK" : "FAIL");
        } else {
            fprintf(stderr,
                    "Method: %s | N: %d | Processes: %d | "
                    "Time: %.9f s | Error: %.3e | %s\n",
                    method, n, size, avg_time, error,
                    valid ? "OK" : "FAIL");
        }

        // Результат в формате CSV
        if (rectangular_format) {
            printf("%s,%d,%d,%d,%.9f,%.12e\n",
                   method, m, n, size, avg_time, error);
        } else {
            printf("%s,%d,%d,%.9f,%.12e\n",
                   method, n, size, avg_time, error);
        }
    }

    MPI_Bcast(&valid, 1, MPI_INT, 0, MPI_COMM_WORLD);

    free(A);
    free(x);
    free(y);
    free(reference);

    MPI_Finalize();

    return valid ? 0 : 2;
}
