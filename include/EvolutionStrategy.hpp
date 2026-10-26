#pragma once

#include "function.hpp"
#include "optimizer.hpp"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <iostream>
#include <limits>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Optimization {

struct EvolutionStrategyOptions {
    std::size_t mu = 20;
    std::size_t lambda = 40;
    std::size_t generations = 50;

    // Parent selection: first parent from top-e, second from whole population.
    double elite_fraction = 0.2;  // e = ceil(elite_fraction * mu)

    // Recombination weight of the better parent.
    double alpha = 0.5;  // w_best

    // Strategy initialization.
    double gamma_r = 0.2;  // sigma_init = gamma_r * (right-left)
    double gamma_z = 0.3;  // varsigma_init = max(1, gamma_z * (right-left))

    // Categorical mutation probability bounds.
    // If categorical_dim == 0, p is unused.
    double p_min_factor = 1.0 / 3.0;  // p_min = p_min_factor / n_d
    double p_max = 0.5;

    // Logging.
    bool verbose = false;
    std::size_t print_every = 1;
    std::size_t print_top = 3;
    std::size_t print_precision = 3;
};

struct EvolutionStrategyResult {
    CompositePoint best_point;
    double best_value = std::numeric_limits<double>::infinity();

    std::size_t evaluations = 0;
};

class EvolutionStrategy {
public:
    explicit EvolutionStrategy(std::uint64_t seed = std::random_device{}())
        : rng_(seed) {
    }

    // Runs optimization with optional logging controlled by options.verbose.

    EvolutionStrategyResult Optimize(const Evaluator& evaluator,
                                    const CompositeRange& domain,
                                    const EvolutionStrategyOptions& options) {
        ValidateOptions(domain, options);

        evaluations_ = 0;

        dims_ = GetDims(domain);
        tau_ = ComputeTau(dims_);
        p_bounds_ = ComputePBounds(dims_, options);

        std::vector<Individual> parents = InitializePopulation(evaluator, domain, options);

        Individual best_overall = BestOf(parents);

        for (std::size_t gen = 0; gen < options.generations; ++gen) {
            SortByFitness(parents);

            std::vector<Individual> offspring;
            offspring.reserve(options.lambda);

            for (std::size_t k = 0; k < options.lambda; ++k) {
                Individual child = MakeOffspring(parents, evaluator, domain, options);
                offspring.push_back(std::move(child));
            }

            // (mu+lambda)-selection
            parents = SelectNextGeneration(std::move(parents), std::move(offspring), options.mu);

            Individual best_gen = BestOf(parents);
            if (best_gen.Fitness() < best_overall.Fitness()) {
                best_overall = best_gen;
            }

            if (options.verbose && (gen % options.print_every == 0)) {
                PrintGeneration(gen, parents, best_overall, options);
            }
        }

        EvolutionStrategyResult result;
        result.best_point = best_overall.point;
        result.best_value = best_overall.Fitness();
        result.evaluations = evaluations_;
        return result;
    }

    // Runs optimization without printing anything to stdout, regardless of options.verbose.
    EvolutionStrategyResult OptimizeSilent(const Evaluator& evaluator,
                                          const CompositeRange& domain,
                                          EvolutionStrategyOptions options) {
        options.verbose = false;
        return Optimize(evaluator, domain, options);
    }

private:
    struct Dims {
        std::size_t continuous = 0;
        std::size_t integer = 0;
        std::size_t categorical = 0;
    };

    struct Tau {
        double tau_r = 0.0;
        double tau_r_prime = 0.0;
        double tau_z = 0.0;
        double tau_z_prime = 0.0;
        double tau_d = 0.0;
        double tau_d_prime = 0.0;
    };

    struct PBounds {
        double p_min = 0.0;
        double p_max = 0.0;
    };

    struct Individual {
        CompositePoint point;
        std::vector<double> sigma;     // per continuous coordinate
        std::vector<double> varsigma;  // per integer coordinate
        std::vector<double> p;         // per categorical coordinate

        double Fitness() const {
            return point.Value();
        }
    };

    static void ValidateOptions(const CompositeRange& domain, const EvolutionStrategyOptions& options) {
        if (options.mu == 0 || options.lambda == 0) {
            throw std::invalid_argument("EvolutionStrategy: mu and lambda must be > 0");
        }
        if (options.generations == 0) {
            throw std::invalid_argument("EvolutionStrategy: generations must be > 0");
        }
        if (!(options.elite_fraction > 0.0 && options.elite_fraction <= 1.0)) {
            throw std::invalid_argument("EvolutionStrategy: elite_fraction must be in (0, 1]");
        }
        if (!(options.alpha >= 0.0 && options.alpha <= 1.0)) {
            throw std::invalid_argument("EvolutionStrategy: alpha must be in [0, 1]");
        }
        if (!(options.gamma_r > 0.0 && options.gamma_z > 0.0)) {
            throw std::invalid_argument("EvolutionStrategy: gamma_r and gamma_z must be > 0");
        }
        if (!(options.p_max > 0.0 && options.p_max < 1.0)) {
            throw std::invalid_argument("EvolutionStrategy: p_max must be in (0,1)");
        }
        (void)domain;
    }

    static Dims GetDims(const CompositeRange& domain) {
        Dims dims;
        if (domain.Continuous()) {
            dims.continuous = domain.Continuous()->Dimension();
        }
        if (domain.Integer()) {
            dims.integer = domain.Integer()->Dimension();
        }
        if (domain.Categorical()) {
            dims.categorical = domain.Categorical()->Dimension();
        }
        return dims;
    }

    static Tau ComputeTau(const Dims& dims) {
        Tau tau;
        auto TauPair = [](std::size_t n) -> std::pair<double, double> {
            if (n == 0) {
                return {0.0, 0.0};
            }
            double dn = static_cast<double>(n);
            double t = 1.0 / std::sqrt(2.0 * dn);
            double tp = 1.0 / std::sqrt(2.0 * std::sqrt(dn));
            return {t, tp};
        };

        std::tie(tau.tau_r, tau.tau_r_prime) = TauPair(dims.continuous);
        std::tie(tau.tau_z, tau.tau_z_prime) = TauPair(dims.integer);
        std::tie(tau.tau_d, tau.tau_d_prime) = TauPair(dims.categorical);
        return tau;
    }

    static PBounds ComputePBounds(const Dims& dims, const EvolutionStrategyOptions& options) {
        PBounds bounds;
        if (dims.categorical == 0) {
            bounds.p_min = 0.0;
            bounds.p_max = 0.0;
            return bounds;
        }
        bounds.p_min = options.p_min_factor / static_cast<double>(dims.categorical);
        bounds.p_max = options.p_max;
        if (bounds.p_min <= 0.0) {
            bounds.p_min = 1e-6;
        }
        if (bounds.p_min >= bounds.p_max) {
            throw std::invalid_argument("EvolutionStrategy: p_min must be < p_max");
        }
        return bounds;
    }

    std::vector<Individual> InitializePopulation(const Evaluator& evaluator,
                                                 const CompositeRange& domain,
                                                 const EvolutionStrategyOptions& options) {
        std::vector<Individual> population;
        population.reserve(options.mu);

        for (std::size_t i = 0; i < options.mu; ++i) {
            Individual ind;
            ind.point = domain.Sample(rng_);
            InitStrategies(domain, options, ind);
            Evaluate(evaluator, ind);
            population.push_back(std::move(ind));
        }

        return population;
    }

    void InitStrategies(const CompositeRange& domain,
                        const EvolutionStrategyOptions& options,
                        Individual& ind) const {
        ind.sigma.clear();
        ind.varsigma.clear();
        ind.p.clear();

        if (domain.Continuous()) {
            const auto& left = domain.Continuous()->Left();
            const auto& right = domain.Continuous()->Right();
            ind.sigma.resize(left.size(), 0.0);
            for (std::size_t i = 0; i < left.size(); ++i) {
                ind.sigma[i] = options.gamma_r * (right[i] - left[i]);
                if (ind.sigma[i] <= 0.0) {
                    ind.sigma[i] = options.gamma_r;
                }
            }
        }

        if (domain.Integer()) {
            const auto& left = domain.Integer()->Left();
            const auto& right = domain.Integer()->Right();
            ind.varsigma.resize(left.size(), 1.0);
            for (std::size_t i = 0; i < left.size(); ++i) {
                double span = static_cast<double>(right[i] - left[i]);
                ind.varsigma[i] = std::max(1.0, options.gamma_z * span);
            }
        }

        if (domain.Categorical()) {
            ind.p.assign(dims_.categorical, (p_bounds_.p_min + p_bounds_.p_max) * 0.5);
            for (double& x : ind.p) {
                x = std::clamp(x, p_bounds_.p_min, p_bounds_.p_max);
            }
        }
    }

    Individual MakeOffspring(const std::vector<Individual>& parents,
                             const Evaluator& evaluator,
                             const CompositeRange& domain,
                             const EvolutionStrategyOptions& options) {
        const std::size_t mu = parents.size();
        const std::size_t elite_count = std::max<std::size_t>(1,
            static_cast<std::size_t>(std::ceil(options.elite_fraction * static_cast<double>(mu))));

        std::uniform_int_distribution<std::size_t> elite_dist(0, elite_count - 1);
        std::uniform_int_distribution<std::size_t> all_dist(0, mu - 1);

        std::size_t a_index = elite_dist(rng_);
        std::size_t b_index = all_dist(rng_);
        while (b_index == a_index) {
            b_index = all_dist(rng_);
        }

        const Individual& a = parents[a_index];
        const Individual& b = parents[b_index];

        // Order by fitness: best gets weight alpha.
        const Individual* best = &a;
        const Individual* second = &b;
        if (b.Fitness() < a.Fitness()) {
            best = &b;
            second = &a;
        }

        const double w_best = options.alpha;
        const double w_second = 1.0 - options.alpha;

        Individual child;
        Recombine(domain, *best, *second, w_best, w_second, child);
        SelfAdapt(child);
        MutatePoint(domain, child);
        Evaluate(evaluator, child);
        return child;
    }

    void Recombine(const CompositeRange& domain,
                   const Individual& best,
                   const Individual& second,
                   double w_best,
                   double w_second,
                   Individual& out) {
        out.sigma = RecombineLog(best.sigma, second.sigma, w_best, w_second);
        out.varsigma = RecombineLog(best.varsigma, second.varsigma, w_best, w_second);
        for (double& v : out.varsigma) {
            v = std::max(1.0, v);
        }
        out.p = RecombineLogit(best.p, second.p, w_best, w_second);
        if (dims_.categorical > 0) {
            for (double& x : out.p) {
                x = std::clamp(x, p_bounds_.p_min, p_bounds_.p_max);
            }
        }

        std::optional<ContinuousPoint> cont;
        std::optional<IntegerPoint> integer;
        std::optional<CategoricalPoint> categorical;

        if (domain.Continuous()) {
            std::vector<double> r(dims_.continuous, 0.0);
            const auto& rb = best.point.Continuous().values;
            const auto& rs = second.point.Continuous().values;
            for (std::size_t i = 0; i < r.size(); ++i) {
                r[i] = w_best * rb[i] + w_second * rs[i];
            }
            cont = ContinuousPoint(std::move(r));
        }

        if (domain.Integer()) {
            std::vector<int> z(dims_.integer, 0);
            const auto& zb = best.point.Integer().values;
            const auto& zs = second.point.Integer().values;
            for (std::size_t j = 0; j < z.size(); ++j) {
                z[j] = (unif01_() < w_best) ? zb[j] : zs[j];
            }
            integer = IntegerPoint(std::move(z));
        }

        if (domain.Categorical()) {
            std::vector<std::size_t> d(dims_.categorical, 0);
            const auto& db = best.point.Categorical().values;
            const auto& ds = second.point.Categorical().values;
            for (std::size_t k = 0; k < d.size(); ++k) {
                d[k] = (unif01_() < w_best) ? db[k] : ds[k];
            }
            categorical = CategoricalPoint(std::move(d));
        }

        out.point = CompositePoint(std::move(cont), std::move(integer), std::move(categorical));
        out.point.ResetValue();
    }

    void SelfAdapt(Individual& child) {
        const double n_c = norm01_();

        if (dims_.continuous > 0) {
            for (std::size_t i = 0; i < child.sigma.size(); ++i) {
                const double n_i = norm01_();
                child.sigma[i] = child.sigma[i] * std::exp(tau_.tau_r * n_c + tau_.tau_r_prime * n_i);
                if (!(child.sigma[i] > 0.0)) {
                    child.sigma[i] = 1e-12;
                }
            }
        }

        if (dims_.integer > 0) {
            for (std::size_t j = 0; j < child.varsigma.size(); ++j) {
                const double n_j = norm01_();
                child.varsigma[j] = child.varsigma[j] * std::exp(tau_.tau_z * n_c + tau_.tau_z_prime * n_j);
                child.varsigma[j] = std::max(1.0, child.varsigma[j]);
            }
        }

        if (dims_.categorical > 0) {
            if (child.p.size() != dims_.categorical) {
                throw std::logic_error("EvolutionStrategy::SelfAdapt: p dimension mismatch");
            }
            for (std::size_t k = 0; k < child.p.size(); ++k) {
                const double n_k = norm01_();
                double y = Logit(child.p[k]);
                y += tau_.tau_d * n_c + tau_.tau_d_prime * n_k;
                child.p[k] = std::clamp(Sigmoid(y), p_bounds_.p_min, p_bounds_.p_max);
            }
        }
    }

    void MutatePoint(const CompositeRange& domain, Individual& child) {
        if (domain.Continuous()) {
            auto& values = child.point.Continuous().values;
            for (std::size_t i = 0; i < values.size(); ++i) {
                const double eps = norm01_();
                values[i] += child.sigma[i] * eps;
            }
            domain.Continuous()->Repair(child.point.Continuous());
        }

        if (domain.Integer()) {
            auto& values = child.point.Integer().values;
            for (std::size_t j = 0; j < values.size(); ++j) {
                int delta = SampleDiscreteLaplace(child.varsigma[j]);
                values[j] += delta;
            }
            domain.Integer()->Repair(child.point.Integer());
        }

        if (domain.Categorical()) {
            auto& values = child.point.Categorical().values;
            const auto& left = domain.Categorical()->Left();
            const auto& right = domain.Categorical()->Right();

            for (std::size_t k = 0; k < values.size(); ++k) {
                if (unif01_() < child.p[k]) {
                    values[k] = SampleDifferentCategory(left[k], right[k], values[k]);
                }
            }
            domain.Categorical()->Repair(child.point.Categorical());
        }

        child.point.ResetValue();
    }

    void Evaluate(const Evaluator& evaluator, Individual& ind) {
        evaluator.Evaluate(ind.point);
        ++evaluations_;
    }

    static std::vector<Individual> SelectNextGeneration(std::vector<Individual>&& parents,
                                                        std::vector<Individual>&& offspring,
                                                        std::size_t mu) {
        std::vector<Individual> combined;
        combined.reserve(parents.size() + offspring.size());

        for (auto& x : parents) {
            combined.push_back(std::move(x));
        }
        for (auto& x : offspring) {
            combined.push_back(std::move(x));
        }

        auto comp = [](const Individual& a, const Individual& b) {
            return a.Fitness() < b.Fitness();
        };

        if (combined.size() > mu) {
            std::nth_element(combined.begin(), combined.begin() + static_cast<std::ptrdiff_t>(mu), combined.end(), comp);
            combined.resize(mu);
        }

        std::sort(combined.begin(), combined.end(), comp);
        return combined;
    }

    static void SortByFitness(std::vector<Individual>& population) {
        std::sort(population.begin(), population.end(), [](const Individual& a, const Individual& b) {
            return a.Fitness() < b.Fitness();
        });
    }

    static Individual BestOf(const std::vector<Individual>& population) {
        return *std::min_element(population.begin(), population.end(), [](const Individual& a, const Individual& b) {
            return a.Fitness() < b.Fitness();
        });
    }

    void PrintGeneration(std::size_t gen,
                         const std::vector<Individual>& parents,
                         const Individual& best_overall,
                         const EvolutionStrategyOptions& options) const {
        const Individual& best_gen = parents.front();
        double mean = 0.0;
        for (const auto& ind : parents) {
            mean += ind.Fitness();
        }
        mean /= static_cast<double>(parents.size());

        std::cout << "\n[ES] generation=" << gen
                  << "  best=" << best_gen.Fitness()
                  << "  mean=" << mean
                  << "  overall_best=" << best_overall.Fitness()
                  << "  evals=" << evaluations_ << "\n";

        std::size_t show = std::min(options.print_top, parents.size());
        for (std::size_t i = 0; i < show; ++i) {
            const auto& ind = parents[i];
            std::cout << "  #" << i
                      << "  f=" << ind.Fitness()
                      << "  x=" << ind.point.ToString(options.print_precision)
                      << "  p=";

            if (ind.p.empty()) {
                std::cout << "-";
            } else {
                std::cout << "[" << ind.p.front();
                for (std::size_t k = 1; k < ind.p.size(); ++k) {
                    std::cout << ", " << ind.p[k];
                }
                std::cout << "]";
            }

            if (!ind.sigma.empty()) {
                std::cout << "  sigma=[" << ind.sigma.front();
                for (std::size_t k = 1; k < ind.sigma.size(); ++k) {
                    std::cout << ", " << ind.sigma[k];
                }
                std::cout << "]";
            }

            if (!ind.varsigma.empty()) {
                std::cout << "  varsigma=[" << ind.varsigma.front();
                for (std::size_t k = 1; k < ind.varsigma.size(); ++k) {
                    std::cout << ", " << ind.varsigma[k];
                }
                std::cout << "]";
            }

            std::cout << "\n";
        }
    }

    std::vector<double> RecombineLog(const std::vector<double>& a,
                                    const std::vector<double>& b,
                                    double w_a,
                                    double w_b) const {
        if (a.size() != b.size()) {
            throw std::logic_error("EvolutionStrategy::RecombineLog: size mismatch");
        }
        std::vector<double> out(a.size(), 0.0);
        for (std::size_t i = 0; i < a.size(); ++i) {
            double x = std::max(a[i], 1e-300);
            double y = std::max(b[i], 1e-300);
            out[i] = std::exp(w_a * std::log(x) + w_b * std::log(y));
        }
        return out;
    }

    static double RecombineLogit(double p_a, double p_b, double w_a, double w_b) {
        double y_a = Logit(p_a);
        double y_b = Logit(p_b);
        return Sigmoid(w_a * y_a + w_b * y_b);
    }

    std::vector<double> RecombineLogit(const std::vector<double>& a,
                                       const std::vector<double>& b,
                                       double w_a,
                                       double w_b) const {
        if (a.size() != b.size()) {
            throw std::logic_error("EvolutionStrategy::RecombineLogit: size mismatch");
        }
        std::vector<double> out(a.size(), 0.0);
        for (std::size_t i = 0; i < a.size(); ++i) {
            out[i] = RecombineLogit(a[i], b[i], w_a, w_b);
        }
        return out;
    }

    int SampleDiscreteLaplace(double varsigma) {
        // Stable formula for q: q = v/(sqrt(1+v^2)+1)
        double v = std::max(1.0, varsigma);
        double q = v / (std::sqrt(1.0 + v * v) + 1.0);
        q = std::clamp(q, 0.0, 0.999999999999);

        double prob_zero = (1.0 - q) / (1.0 + q);
        if (unif01_() < prob_zero) {
            return 0;
        }

        double p = 1.0 - q;
        if (p < 1e-12) {
            p = 1e-12;
        }
        std::geometric_distribution<int> geom(p);
        int magnitude = geom(rng_) + 1;
        std::bernoulli_distribution sign(0.5);
        return sign(rng_) ? magnitude : -magnitude;
    }

    std::size_t SampleDifferentCategory(std::size_t left,
                                        std::size_t right,
                                        std::size_t current) {
        if (right < left) {
            throw std::logic_error("EvolutionStrategy: categorical bounds invalid");
        }
        std::size_t count = right - left + 1;
        if (count <= 1) {
            return current;
        }
        std::size_t idx_current = (current < left) ? 0 : (current > right ? 0 : (current - left));

        std::uniform_int_distribution<std::size_t> dist(0, count - 2);
        std::size_t idx = dist(rng_);
        if (idx >= idx_current) {
            idx += 1;
        }
        return left + idx;
    }

    double unif01_() {
        return unif01_dist_(rng_);
    }

    double norm01_() {
        return norm01_dist_(rng_);
    }

    static double Sigmoid(double y) {
        return 1.0 / (1.0 + std::exp(-y));
    }

    static double Logit(double p) {
        double x = std::clamp(p, 1e-12, 1.0 - 1e-12);
        return std::log(x / (1.0 - x));
    }

    std::mt19937_64 rng_;
    std::uniform_real_distribution<double> unif01_dist_{0.0, 1.0};
    std::normal_distribution<double> norm01_dist_{0.0, 1.0};

    Dims dims_{};
    Tau tau_{};
    PBounds p_bounds_{};

    mutable std::size_t evaluations_ = 0;
};

}  // namespace Optimization
