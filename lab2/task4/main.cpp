#include <mkl_vsl.h>
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <numbers>
#include <string>
#include <vector>

double normal_cdf(double x) {
    return 0.5 * std::erfc(-x / std::numbers::sqrt2);
}

double monte_carlo_sum(int brng, int seed, int begin, int count,
                       double S0, double K, double T, double r, double sigma) {
    VSLStreamStatePtr stream = nullptr;
    vslNewStream(&stream, brng, brng == VSL_BRNG_SOBOL ? 1 : seed);
    vslSkipAheadStream(stream, begin + (brng == VSL_BRNG_SOBOL ? 1 : 0));

    const double mu = (r - 0.5 * sigma * sigma) * T;
    const double sd = sigma * std::sqrt(T);
    std::vector<double> values(count);
    vdRngGaussian(VSL_RNG_METHOD_GAUSSIAN_ICDF,
                  stream, count, values.data(), mu, sd);

    double sum = 0.0;
    for (double x : values) {
        sum += std::max(S0 * std::exp(x) - K, 0.0);
    }
    vslDeleteStream(&stream);
    return sum;
}

double parallel_price(int brng, int seed, int N, int num_threads,
                      double S0, double K, double T, double r, double sigma,
                      double& seconds) {
    double sum = 0.0;
    const double start = omp_get_wtime();
#pragma omp parallel num_threads(num_threads) reduction(+:sum)
    {
        const int id = omp_get_thread_num();
        const int p = omp_get_num_threads();
        const int base = N / p;
        const int extra = N % p;
        const int count = base + (id < extra ? 1 : 0);
        const int begin = id * base + std::min(id, extra);
        if (count > 0) {
            sum = monte_carlo_sum(brng, seed, begin, count, S0, K, T, r, sigma);
        }
    }
    seconds = omp_get_wtime() - start;
    return sum / N * std::exp(-r * T);
}

int main(int argc, char* argv[]) {
    int N = 1000;
    int num_threads = 8;
    int seed = 42;
    double T = 1.0;
    double S0 = 100.0;
    double K = 120.0;
    double r = 0.0;
    double sigma = 0.1;

    const std::vector<std::string> args(argv + 1, argv + argc);
    for (size_t i = 0; i < args.size(); ++i) {
        if (args[i] == "-N") N = std::stoi(args[++i]);
        else if (args[i] == "-num_threads") num_threads = std::stoi(args[++i]);
        else if (args[i] == "-seed") seed = std::stoi(args[++i]);
        else if (args[i] == "-T") T = std::stod(args[++i]);
        else if (args[i] == "-S0") S0 = std::stod(args[++i]);
        else if (args[i] == "-K") K = std::stod(args[++i]);
        else if (args[i] == "-r") r = std::stod(args[++i]);
        else if (args[i] == "-msd") sigma = std::stod(args[++i]);
    }

    const double d1 = (std::log(S0 / K) + (r + 0.5 * sigma * sigma) * T)
                    / (sigma * std::sqrt(T));
    const double d2 = d1 - sigma * std::sqrt(T);
    const double exact = S0 * normal_cdf(d1)
                       - K * std::exp(-r * T) * normal_cdf(d2);

    double mcg_seconds = 0.0;
    double sobol_seconds = 0.0;
    const double mcg = parallel_price(VSL_BRNG_MCG59, seed, N, num_threads,
                                      S0, K, T, r, sigma, mcg_seconds);
    const double sobol = parallel_price(VSL_BRNG_SOBOL, seed, N, num_threads,
                                        S0, K, T, r, sigma, sobol_seconds);

    std::cout << std::setprecision(17);
    std::cout << "method,N,threads,seed,S0,K,T,r,sigma,price,exact,abs_error,seconds\n";
    const auto print_row = [&](const char* method, double price, double seconds) {
        std::cout << method << ',' << N << ',' << num_threads << ',' << seed << ','
                  << S0 << ',' << K << ',' << T << ',' << r << ',' << sigma << ','
                  << price << ',' << exact << ',' << std::abs(price - exact)
                  << ',' << seconds << '\n';
    };
    print_row("MCG59", mcg, mcg_seconds);
    print_row("Sobol", sobol, sobol_seconds);
    return 0;
}
