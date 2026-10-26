#include "EvolutionStrategy.hpp"

#include <cmath>
#include <iostream>

namespace {

double Objective(const Optimization::CompositePoint& point) {
    // Mixed benchmark: sphere on continuous, L1 on integer, + penalty on categorical.
    double value = 0.0;

    if (point.HasContinuous()) {
        for (double x : point.Continuous().values) {
            value += x * x;
        }
    }

    if (point.HasInteger()) {
        for (int z : point.Integer().values) {
            value += 0.1 * std::abs(z);
        }
    }

    if (point.HasCategorical()) {
        for (std::size_t c : point.Categorical().values) {
            // Make category 0 preferable.
            value += 0.5 * static_cast<double>(c);
        }
    }

    return value;
}

}  // namespace

int main() {
    using namespace Optimization;

    // Domain: 2 continuous, 2 integer, 3 categorical coordinates.
    ContinuousRange continuous_range({-5.0, -5.0}, {5.0, 5.0});
    IntegerRange integer_range({-20, -20}, {20, 20});

    // Categorical bounds by counts: {0..4}, {0..2}, {0..3}
    CategoricalRange categorical_range = CategoricalRange::FromCounts({5, 3, 4});

    CompositeRange domain(continuous_range, integer_range, categorical_range);

    Evaluator evaluator{CompositeFunction{Objective}};

    EvolutionStrategyOptions options;
    options.mu = 30;
    options.lambda = 60;
    options.generations = 40;
    options.elite_fraction = 0.2;
    options.alpha = 0.5;
    options.gamma_r = 0.2;
    options.gamma_z = 0.3;
    options.verbose = true;
    options.print_every = 5;
    options.print_top = 3;
    options.print_precision = 3;

    EvolutionStrategy es(/*seed=*/123456);

    EvolutionStrategyResult result = es.Optimize(evaluator, domain, options);

    std::cout << "\nFinal best value: " << result.best_value << "\n";
    std::cout << "Final best point: " << result.best_point.ToString(options.print_precision) << "\n";
    std::cout << "Evaluations: " << result.evaluations << "\n";

    return 0;
}
