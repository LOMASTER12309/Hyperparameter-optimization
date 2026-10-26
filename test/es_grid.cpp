#include "EvolutionStrategy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <utility>
#include <vector>

namespace {

constexpr double kPi = 3.14159265358979323846;

struct Stats {
    double mean = std::numeric_limits<double>::quiet_NaN();
    double std = std::numeric_limits<double>::quiet_NaN();
    double median = std::numeric_limits<double>::quiet_NaN();
    double best = std::numeric_limits<double>::quiet_NaN();
    double worst = std::numeric_limits<double>::quiet_NaN();
};

Stats ComputeStats(std::vector<double> values) {
    if (values.empty()) {
        return {};
    }

    Stats s;
    std::sort(values.begin(), values.end());

    s.best = values.front();
    s.worst = values.back();

    double sum = std::accumulate(values.begin(), values.end(), 0.0);
    s.mean = sum / static_cast<double>(values.size());

    double var = 0.0;
    for (double x : values) {
        double d = x - s.mean;
        var += d * d;
    }
    var /= static_cast<double>(values.size());
    s.std = std::sqrt(var);

    std::size_t n = values.size();
    if (n % 2 == 1) {
        s.median = values[n / 2];
    } else {
        s.median = 0.5 * (values[n / 2 - 1] + values[n / 2]);
    }

    return s;
}

// ---------------------------
// Mixed benchmark components
// ---------------------------

double SphereShift(const std::vector<double>& x, const std::vector<double>& c) {
    double v = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        double d = x[i] - c[i];
        v += d * d;
    }
    return v;
}

double RastriginShift(const std::vector<double>& x, const std::vector<double>& c) {
    double v = 10.0 * static_cast<double>(x.size());
    for (std::size_t i = 0; i < x.size(); ++i) {
        double y = x[i] - c[i];
        v += (y * y - 10.0 * std::cos(2.0 * kPi * y));
    }
    return v;
}

double Rosenbrock(const std::vector<double>& x) {
    // Classic Rosenbrock with optimum at x_i = 1.
    if (x.size() < 2) {
        return 0.0;
    }
    double v = 0.0;
    for (std::size_t i = 0; i + 1 < x.size(); ++i) {
        double a = x[i + 1] - x[i] * x[i];
        double b = 1.0 - x[i];
        v += 100.0 * a * a + b * b;
    }
    return v;
}

double AckleyShift(const std::vector<double>& x, const std::vector<double>& c) {
    // Standard Ackley with shift.
    double sum_sq = 0.0;
    double sum_cos = 0.0;
    for (std::size_t i = 0; i < x.size(); ++i) {
        double y = x[i] - c[i];
        sum_sq += y * y;
        sum_cos += std::cos(2.0 * kPi * y);
    }
    double n = static_cast<double>(x.size());
    return -20.0 * std::exp(-0.2 * std::sqrt(sum_sq / n)) - std::exp(sum_cos / n) + 20.0 + std::exp(1.0);
}

double IntegerBowl(const std::vector<int>& z, const std::vector<int>& t) {
    double v = 0.0;
    for (std::size_t i = 0; i < z.size(); ++i) {
        double d = static_cast<double>(z[i] - t[i]);
        v += d * d;
    }
    return v;
}

double CategoricalMismatch(const std::vector<std::size_t>& d, const std::vector<std::size_t>& g) {
    double v = 0.0;
    for (std::size_t i = 0; i < d.size(); ++i) {
        v += (d[i] == g[i]) ? 0.0 : 1.0;
    }
    return v;
}

// ---------------------------
// Benchmarks
// ---------------------------

struct Benchmark {
    std::string name;
    Optimization::CompositeFunction func;
};

std::vector<Benchmark> MakeBenchmarks() {
    // Fixed targets (must match the domain below).
    const std::vector<double> c = {1.5, -2.0, 0.5, 3.0, -1.0};
    const std::vector<int> t = {3, -4, 1};
    const std::vector<std::size_t> g = {0, 1, 2, 3};

    std::vector<Benchmark> b;

    b.push_back({
        "SphereMix",
        [c, t, g](const Optimization::CompositePoint& p) -> double {
            double v = 0.0;
            v += SphereShift(p.Continuous().values, c);
            v += 0.1 * IntegerBowl(p.Integer().values, t);
            v += 2.0 * CategoricalMismatch(p.Categorical().values, g);
            return v;
        }
    });

    b.push_back({
        "RastriginMix",
        [c, t, g](const Optimization::CompositePoint& p) -> double {
            double v = 0.0;
            v += RastriginShift(p.Continuous().values, c);
            v += 0.05 * IntegerBowl(p.Integer().values, t);
            v += 1.5 * CategoricalMismatch(p.Categorical().values, g);
            return v;
        }
    });

    b.push_back({
        "RosenbrockMix",
        [t, g](const Optimization::CompositePoint& p) -> double {
            double v = 0.0;
            v += Rosenbrock(p.Continuous().values);
            v += 0.05 * IntegerBowl(p.Integer().values, t);
            v += 2.0 * CategoricalMismatch(p.Categorical().values, g);
            return v;
        }
    });

    b.push_back({
        "AckleyMix",
        [c, t, g](const Optimization::CompositePoint& p) -> double {
            double v = 0.0;
            v += AckleyShift(p.Continuous().values, c);
            v += 0.05 * IntegerBowl(p.Integer().values, t);
            v += 1.5 * CategoricalMismatch(p.Categorical().values, g);
            return v;
        }
    });

    return b;
}

struct EsConfig {
    std::string name;
    Optimization::EvolutionStrategyOptions options;
};

std::vector<EsConfig> MakeConfigs() {
    using Optimization::EvolutionStrategyOptions;

    std::vector<EsConfig> cfg;

    {
        EvolutionStrategyOptions o;
        o.mu = 30;
        o.lambda = 60;
        o.generations = 60;
        o.alpha = 0.5;
        o.elite_fraction = 0.2;
        o.gamma_r = 0.2;
        o.gamma_z = 0.3;
        o.verbose = false;
        cfg.push_back({"mu30_l60_g60_a0.5", o});
    }

    {
        EvolutionStrategyOptions o;
        o.mu = 20;
        o.lambda = 80;
        o.generations = 60;
        o.alpha = 0.5;
        o.elite_fraction = 0.2;
        o.gamma_r = 0.2;
        o.gamma_z = 0.3;
        o.verbose = false;
        cfg.push_back({"mu20_l80_g60_a0.5", o});
    }

    {
        EvolutionStrategyOptions o;
        o.mu = 40;
        o.lambda = 80;
        o.generations = 50;
        o.alpha = 0.7;
        o.elite_fraction = 0.2;
        o.gamma_r = 0.15;
        o.gamma_z = 0.25;
        o.verbose = false;
        cfg.push_back({"mu40_l80_g50_a0.7", o});
    }

    {
        EvolutionStrategyOptions o;
        o.mu = 50;
        o.lambda = 100;
        o.generations = 40;
        o.alpha = 0.5;
        o.elite_fraction = 0.2;
        o.gamma_r = 0.1;
        o.gamma_z = 0.2;
        o.verbose = false;
        cfg.push_back({"mu50_l100_g40_a0.5", o});
    }

    return cfg;
}

}  // namespace

int main(int argc, char** argv) {
    using namespace Optimization;

    // ---------------------------
    // Mixed search domain
    // ---------------------------
    ContinuousRange continuous_range({-5.0, -5.0, -5.0, -5.0, -5.0}, {5.0, 5.0, 5.0, 5.0, 5.0});
    IntegerRange integer_range({-10, -10, -10}, {10, 10, 10});
    CategoricalRange categorical_range = CategoricalRange::FromCounts({5, 4, 3, 6});
    CompositeRange domain(continuous_range, integer_range, categorical_range);

    const std::vector<Benchmark> benchmarks = MakeBenchmarks();
    const std::vector<EsConfig> configs = MakeConfigs();

    std::size_t num = 30;
    if (argc >= 2) {
        num = static_cast<std::size_t>(std::stoul(argv[1]));
    }
    const std::uint64_t seed_base = 20251226;

    // results[config_i][benchmark_j] = Stats
    std::vector<std::vector<Stats>> results(configs.size(), std::vector<Stats>(benchmarks.size()));

    for (std::size_t ci = 0; ci < configs.size(); ++ci) {
        for (std::size_t bi = 0; bi < benchmarks.size(); ++bi) {
            std::vector<double> best_values;
            best_values.reserve(num);

            Evaluator evaluator{CompositeFunction{benchmarks[bi].func}};

            for (std::size_t run = 0; run < num; ++run) {
                // Deterministic but different seeds.
                std::uint64_t seed = seed_base
                    + 100000ULL * static_cast<std::uint64_t>(ci)
                    + 1000ULL * static_cast<std::uint64_t>(bi)
                    + static_cast<std::uint64_t>(run);

                EvolutionStrategy es(seed);
                EvolutionStrategyResult r = es.OptimizeSilent(evaluator, domain, configs[ci].options);
                best_values.push_back(r.best_value);
            }

            results[ci][bi] = ComputeStats(std::move(best_values));
        }
    }

    // ---------------------------
    // Print summary
    // ---------------------------
    std::cout << "num_runs_per_cell=" << num << "\n";
    std::cout << "Domain: nr=5, nz=3, nd=4\n\n";

    // Table: rows=configs, cols=benchmarks
    std::cout << "MeanBest (StdDev) by config x benchmark\n";
    std::cout << "| Config |";
    for (const auto& b : benchmarks) {
        std::cout << " " << b.name << " |";
    }
    std::cout << "\n|---|";
    for (std::size_t j = 0; j < benchmarks.size(); ++j) {
        std::cout << "---:|";
    }
    std::cout << "\n";

    std::cout << std::fixed << std::setprecision(4);
    for (std::size_t ci = 0; ci < configs.size(); ++ci) {
        std::cout << "| " << configs[ci].name << " |";
        for (std::size_t bi = 0; bi < benchmarks.size(); ++bi) {
            const Stats& s = results[ci][bi];
            std::cout << " " << s.mean << " (" << s.std << ") |";
        }
        std::cout << "\n";
    }

    std::cout << "\nMedianBest by config x benchmark\n";
    std::cout << "| Config |";
    for (const auto& b : benchmarks) {
        std::cout << " " << b.name << " |";
    }
    std::cout << "\n|---|";
    for (std::size_t j = 0; j < benchmarks.size(); ++j) {
        std::cout << "---:|";
    }
    std::cout << "\n";

    for (std::size_t ci = 0; ci < configs.size(); ++ci) {
        std::cout << "| " << configs[ci].name << " |";
        for (std::size_t bi = 0; bi < benchmarks.size(); ++bi) {
            const Stats& s = results[ci][bi];
            std::cout << " " << s.median << " |";
        }
        std::cout << "\n";
    }

    std::cout << "\n(You can copy-paste these markdown tables into your report.)\n";
    return 0;
}
