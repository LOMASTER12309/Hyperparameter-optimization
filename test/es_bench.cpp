#include "EvolutionStrategy.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <optional>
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

    // ---------------------------
    // CLI:
    //   ./es_bench <num> <benchmark_name|index> <config_name|index>
    // Examples:
    //   ./es_bench 30 SphereMix mu30_l60_g60_a0.5
    //   ./es_bench 50 1 2
    // ---------------------------

    std::size_t num = 30;
    std::string benchmark_sel = "RosenbrockMix";
    std::string config_sel = "mu30_l60_g60_a0.5";

    if (argc >= 2) {
        num = static_cast<std::size_t>(std::stoul(argv[1]));
    }
    if (argc >= 3) {
        benchmark_sel = argv[2];
    }
    if (argc >= 4) {
        config_sel = argv[3];
    }

    auto ResolveIndex = [](const std::string& s, std::size_t size) -> std::optional<std::size_t> {
        if (s.empty()) {
            return std::nullopt;
        }
        bool all_digits = true;
        for (char c : s) {
            if (c < '0' || c > '9') {
                all_digits = false;
                break;
            }
        }
        if (!all_digits) {
            return std::nullopt;
        }
        std::size_t idx = static_cast<std::size_t>(std::stoul(s));
        if (idx >= size) {
            return std::nullopt;
        }
        return idx;
    };

    auto FindBenchmarkIndex = [&](const std::string& sel) -> std::optional<std::size_t> {
        if (auto idx = ResolveIndex(sel, benchmarks.size())) {
            return idx;
        }
        for (std::size_t i = 0; i < benchmarks.size(); ++i) {
            if (benchmarks[i].name == sel) {
                return i;
            }
        }
        return std::nullopt;
    };

    auto FindConfigIndex = [&](const std::string& sel) -> std::optional<std::size_t> {
        if (auto idx = ResolveIndex(sel, configs.size())) {
            return idx;
        }
        for (std::size_t i = 0; i < configs.size(); ++i) {
            if (configs[i].name == sel) {
                return i;
            }
        }
        return std::nullopt;
    };

    std::optional<std::size_t> bi = FindBenchmarkIndex(benchmark_sel);
    std::optional<std::size_t> ci = FindConfigIndex(config_sel);

    if (!bi || !ci) {
        std::cout << "Usage: ./es_bench <num> <benchmark_name|index> <config_name|index>\n\n";
        std::cout << "Available benchmarks:\n";
        for (std::size_t i = 0; i < benchmarks.size(); ++i) {
            std::cout << "  [" << i << "] " << benchmarks[i].name << "\n";
        }
        std::cout << "\nAvailable configs:\n";
        for (std::size_t i = 0; i < configs.size(); ++i) {
            std::cout << "  [" << i << "] " << configs[i].name << "\n";
        }
        std::cout << "\nExample:\n  ./es_bench 30 SphereMix mu30_l60_g60_a0.5\n";
        return 1;
    }

    const std::uint64_t seed_base = 20251226;
    const Benchmark& benchmark = benchmarks[*bi];
    const EsConfig& cfg = configs[*ci];

    Evaluator evaluator{CompositeFunction{benchmark.func}};

    std::vector<double> best_values;
    best_values.reserve(num);

    std::vector<std::size_t> eval_counts;
    eval_counts.reserve(num);

    CompositePoint best_point;
    double best_value = std::numeric_limits<double>::infinity();

    for (std::size_t run = 0; run < num; ++run) {
        std::uint64_t seed = seed_base
            + 1000ULL * static_cast<std::uint64_t>(*ci)
            + 100000ULL * static_cast<std::uint64_t>(*bi)
            + static_cast<std::uint64_t>(run);

        //EvolutionStrategy es(seed);
        EvolutionStrategy es;
        EvolutionStrategyResult r = es.OptimizeSilent(evaluator, domain, cfg.options);
        best_values.push_back(r.best_value);
        eval_counts.push_back(r.evaluations);

        if (r.best_value < best_value) {
            best_value = r.best_value;
            best_point = r.best_point;
        }
    }

    Stats stats = ComputeStats(best_values);

    double eval_mean = 0.0;
    for (std::size_t e : eval_counts) {
        eval_mean += static_cast<double>(e);
    }
    eval_mean /= static_cast<double>(eval_counts.size());

    std::cout << "Selected benchmark: " << benchmark.name << "\n";
    std::cout << "Selected config:    " << cfg.name << "\n";
    std::cout << "Runs (num):         " << num << "\n";
    std::cout << "Domain:             nr=5, nz=3, nd=4\n\n";

    const auto& o = cfg.options;
    std::cout << "ES options:\n";
    std::cout << "  mu=" << o.mu << ", lambda=" << o.lambda << ", generations=" << o.generations << "\n";
    std::cout << "  elite_fraction=" << o.elite_fraction << ", alpha=" << o.alpha << "\n";
    std::cout << "  gamma_r=" << o.gamma_r << ", gamma_z=" << o.gamma_z << "\n";
    std::cout << "  budget_evals~mu+gen*lambda = " << (o.mu + o.generations * o.lambda) << "\n";
    std::cout << "  mean_evals_observed         = " << std::fixed << std::setprecision(1) << eval_mean << "\n\n";

    std::cout << std::fixed << std::setprecision(6);
    std::cout << "Metrics over " << num << " runs (best_value each run):\n";
    std::cout << "  mean   = " << stats.mean << "\n";
    std::cout << "  std    = " << stats.std << "\n";
    std::cout << "  median = " << stats.median << "\n";
    std::cout << "  best   = " << stats.best << "\n";
    std::cout << "  worst  = " << stats.worst << "\n\n";

    std::cout << "Best point among all runs:\n";
    std::cout << "  x* = " << best_point.ToString(3) << "\n";
    std::cout << "  f(x*) = " << best_value << "\n";

    return 0;
}
