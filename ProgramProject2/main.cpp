/*
 * Compiler: MSVC (Visual Studio 2022) / GCC / Clang
 * Standard: C++20
 * Configuration: Release
 * Task: Benchmark std::merge operations
 */

#define NOMINMAX 

#include <iostream>
#include <vector>
#include <algorithm>
#include <execution> 
#include <chrono>
#include <random>
#include <thread>
#include <future>
#include <iomanip>
#include <string>
#include <cmath>
#include <limits>

using namespace std::chrono;

// Клас для вимірювання часу виконання
class Timer {
    std::string name;
    high_resolution_clock::time_point start;
public:
    Timer(const std::string& n) : name(n), start(high_resolution_clock::now()) {}

    double stop() {
        auto end = high_resolution_clock::now();
        duration<double, std::milli> diff = end - start;
        return diff.count();
    }
};

// Генерація та сортування вхідних даних
void generate_sorted_data(std::vector<int>& vec, size_t size) {
    vec.resize(size);
    std::mt19937 gen(42);
    std::uniform_int_distribution<int> dist(0, 10000000);

    for (size_t i = 0; i < size; ++i) {
        vec[i] = dist(gen);
    }
    std::sort(std::execution::par, vec.begin(), vec.end());
}

// Власний алгоритм паралельного злиття
void custom_parallel_merge(const std::vector<int>& A, const std::vector<int>& B, std::vector<int>& Res, int K) {
    if (K <= 1) {
        std::merge(A.begin(), A.end(), B.begin(), B.end(), Res.begin());
        return;
    }

    size_t nA = A.size();
    size_t nB = B.size();
    Res.resize(nA + nB);

    size_t step_A = nA / K;
    if (step_A == 0 && nA > 0) step_A = 1;

    // Вектори для збереження індексів розбиття
    std::vector<size_t> a_indices;
    std::vector<size_t> b_indices;

    // Розрахунок точок розрізу для кожного потоку
    for (int i = 0; i <= K; ++i) {
        size_t idx_a = std::min(i * step_A, nA);
        if (i == K) idx_a = nA;

        a_indices.push_back(idx_a);

        // Знаходимо відповідну точку в масиві B через бінарний пошук
        int val_a = (idx_a < nA) ? A[idx_a] : std::numeric_limits<int>::max();
        auto it_b = std::lower_bound(B.begin(), B.end(), val_a);

        b_indices.push_back(std::distance(B.begin(), it_b));
    }

    std::vector<std::jthread> threads;
    threads.reserve(K);

    // Створення потоків для злиття частин
    for (int i = 0; i < K; ++i) {
        // Пропускаємо пусті діапазони
        if (a_indices[i] == a_indices[i + 1] && b_indices[i] == b_indices[i + 1]) {
            continue;
        }

        threads.emplace_back([&, i]() {
            auto a_start = A.begin() + a_indices[i];
            auto a_end = A.begin() + a_indices[i + 1];

            auto b_start = B.begin() + b_indices[i];
            auto b_end = B.begin() + b_indices[i + 1];

            size_t out_offset = a_indices[i] + b_indices[i];
            auto res_start = Res.begin() + out_offset;

            std::merge(a_start, a_end, b_start, b_end, res_start);
            });
    }
}

void run_benchmark(size_t size) {
    std::cout << "\n----------------------------------------------------------\n";
    std::cout << "TEST DATA SIZE: " << size << " elements (x2 vectors)" << std::endl;
    std::cout << "Hardware Threads: " << std::thread::hardware_concurrency() << "\n";
    std::cout << "----------------------------------------------------------\n";

    std::vector<int> vec1, vec2, result;
    generate_sorted_data(vec1, size);
    generate_sorted_data(vec2, size);

    result.resize(vec1.size() + vec2.size());

    // Послідовний алгоритм
    double time_seq = 0;
    {
        Timer t("STD Sequential");
        std::merge(vec1.begin(), vec1.end(), vec2.begin(), vec2.end(), result.begin());
        time_seq = t.stop();
        std::cout << std::left << std::setw(35) << "std::merge (default):"
            << std::setw(10) << time_seq << " ms" << std::endl;
    }

    // Алгоритми з політиками виконання
    {
        Timer t("Policy SEQ");
        std::merge(std::execution::seq, vec1.begin(), vec1.end(), vec2.begin(), vec2.end(), result.begin());
        std::cout << std::left << std::setw(35) << "std::merge (exec::seq):"
            << std::setw(10) << t.stop() << " ms" << std::endl;
    }

    {
        Timer t("Policy PAR");
        std::merge(std::execution::par, vec1.begin(), vec1.end(), vec2.begin(), vec2.end(), result.begin());
        std::cout << std::left << std::setw(35) << "std::merge (exec::par):"
            << std::setw(10) << t.stop() << " ms" << std::endl;
    }

    {
        Timer t("Policy PAR_UNSEQ");
        std::merge(std::execution::par_unseq, vec1.begin(), vec1.end(), vec2.begin(), vec2.end(), result.begin());
        std::cout << std::left << std::setw(35) << "std::merge (exec::par_unseq):"
            << std::setw(10) << t.stop() << " ms" << std::endl;
    }

    std::cout << "\nCustom Parallel Merge Analysis:\n";
    std::cout << std::setw(10) << "K (Threads)" << std::setw(15) << "Time (ms)" << std::setw(15) << "Speedup" << std::endl;

    // Тестування власного алгоритму з різним K
    int max_threads = std::thread::hardware_concurrency();
    int max_k = max_threads * 2;
    if (max_k < 8) max_k = 16;

    double best_time = 1e9;
    int best_k = 1;

    for (int k = 1; k <= max_k; k *= 2) {
        Timer t("Custom");
        custom_parallel_merge(vec1, vec2, result, k);
        double time = t.stop();

        double speedup = time_seq / time;

        if (time < best_time) {
            best_time = time;
            best_k = k;
        }

        std::cout << std::setw(10) << k
            << std::setw(15) << time
            << std::setw(15) << speedup << std::endl;
    }

    std::cout << "\nResults:\n";
    std::cout << "Best K: " << best_k << " (Time: " << best_time << " ms)\n";
    double ratio = (double)best_k / max_threads;
    std::cout << "Ratio Best_K / CPU_Cores: " << ratio << "\n";
}

int main() {
    std::cout << "Benchmark started...\n";

    run_benchmark(100'000);
    run_benchmark(1'000'000);

#ifdef NDEBUG
    run_benchmark(50'000'000);
#else
    std::cout << "\nSkipping Large Dataset (50M) in Debug mode.\n";
#endif

    return 0;
}