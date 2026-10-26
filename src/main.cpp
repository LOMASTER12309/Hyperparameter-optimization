#include "function.hpp"

#include <cmath>
#include <iostream>

namespace {

double Objective(const Optimization::CompositePoint& p) {
    // Simple mixed objective.
    double v = 0.0;
    for (double x : p.Continuous().values) {
        v += x * x;
    }
    for (int z : p.Integer().values) {
        v += 0.1 * std::abs(z);
    }
    for (std::size_t c : p.Categorical().values) {
        v += 0.5 * static_cast<double>(c);
    }
    return v;
}

}  // namespace

int main() {
    using namespace Optimization;

    CompositePoint p({1.0, -2.0, 0.5}, {3, -1}, {0, 2});
    Evaluator eval{CompositeFunction{Objective}};
    double value = eval.Evaluate(p);

    std::cout << p.ToStringWithNameAndValue("X", /*precision=*/3) << "\n";
    std::cout << "Value=" << value << "\n";
    return 0;
}
