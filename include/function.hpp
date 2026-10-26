#pragma once

#include <cstddef>
#include <functional>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace Optimization {

// -----------------------------
// Base point interface + cached function value
// -----------------------------
class Point {
public:
    virtual ~Point() = default;

    virtual std::size_t Dimension() const = 0;
    virtual std::string ToString() const = 0;

    // Optional: some points can print with a custom precision.
    virtual std::string ToStringWithPrecision(std::size_t precision) const {
        (void)precision;
        return ToString();
    }

    std::string ToStringWithName(const std::string& name) const {
        return name + " = " + ToString();
    }

    std::string ToStringWithName(const std::string& name, std::size_t precision) const {
        return name + " = " + ToStringWithPrecision(precision);
    }

    std::string ToStringWithNameAndValue(const std::string& name) const {
        if (!value_.has_value()) {
            return ToStringWithName(name);
        }
        return name + " = " + ToString() + ", F(" + name + ") = " + std::to_string(*value_);
    }

    std::string ToStringWithNameAndValue(const std::string& name, std::size_t precision) const {
        if (!value_.has_value()) {
            return ToStringWithName(name, precision);
        }
        return name + " = " + ToStringWithPrecision(precision) + ", F(" + name + ") = " + std::to_string(*value_);
    }

    bool HasValue() const {
        return value_.has_value();
    }

    double Value() const {
        if (!value_) {
            throw std::logic_error("Point: no cached value");
        }
        return *value_;
    }

    void SetValue(double value) {
        value_ = value;
    }

    void ResetValue() {
        value_.reset();
    }

protected:
    std::optional<double> value_;
};

// -----------------------------
// Concrete point types
// -----------------------------
class ContinuousPoint : public Point {
public:
    std::vector<double> values;

    ContinuousPoint() = default;
    explicit ContinuousPoint(std::size_t dimension) : values(dimension, 0.0) {
    }
    explicit ContinuousPoint(std::vector<double> values_) : values(std::move(values_)) {
    }
    ContinuousPoint(std::initializer_list<double> init) : values(init) {
    }

    std::size_t Dimension() const override {
        return values.size();
    }

    std::string ToString(std::size_t precision) const {
        std::ostringstream out;
        out << "(";
        out << std::fixed << std::setprecision(precision);
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << values[i];
        }
        out << ")";
        return out.str();
    }

    std::string ToString() const override {
        return ToString(3);
    }

    std::string ToStringWithPrecision(std::size_t precision) const override {
        return ToString(precision);
    }
};

class IntegerPoint : public Point {
public:
    std::vector<int> values;

    IntegerPoint() = default;
    explicit IntegerPoint(std::size_t dimension) : values(dimension, 0) {
    }
    explicit IntegerPoint(std::vector<int> values_) : values(std::move(values_)) {
    }
    IntegerPoint(std::initializer_list<int> init) : values(init) {
    }

    std::size_t Dimension() const override {
        return values.size();
    }

    std::string ToString() const override {
        std::ostringstream out;
        out << "(";
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << values[i];
        }
        out << ")";
        return out.str();
    }
};

class CategoricalPoint : public Point {
public:
    std::vector<std::size_t> values;

    CategoricalPoint() = default;
    explicit CategoricalPoint(std::size_t dimension) : values(dimension, 0) {
    }
    explicit CategoricalPoint(std::vector<std::size_t> values_) : values(std::move(values_)) {
    }
    CategoricalPoint(std::initializer_list<std::size_t> init) : values(init) {
    }

    std::size_t Dimension() const override {
        return values.size();
    }

    std::string ToString() const override {
        std::ostringstream out;
        out << "(";
        for (std::size_t i = 0; i < values.size(); ++i) {
            if (i > 0) {
                out << ", ";
            }
            out << values[i];
        }
        out << ")";
        return out.str();
    }
};

// Composite point: any subset of the parts can be present.
class CompositePoint : public Point {
public:
    CompositePoint() = default;

    CompositePoint(std::optional<ContinuousPoint> continuous,
                   std::optional<IntegerPoint> integer,
                   std::optional<CategoricalPoint> categorical)
        : continuous_(std::move(continuous)),
          integer_(std::move(integer)),
          categorical_(std::move(categorical)) {
    }

    // Convenience ctor: empty initializer_list means the part is absent.
    CompositePoint(std::initializer_list<double> cont,
                   std::initializer_list<int> integer,
                   std::initializer_list<std::size_t> categorical)
        : continuous_(cont.size() ? std::optional<ContinuousPoint>(ContinuousPoint(cont)) : std::nullopt),
          integer_(integer.size() ? std::optional<IntegerPoint>(IntegerPoint(integer)) : std::nullopt),
          categorical_(categorical.size() ? std::optional<CategoricalPoint>(CategoricalPoint(categorical)) : std::nullopt) {
    }

    // Allow omitting trailing parts.
    explicit CompositePoint(std::initializer_list<double> cont)
        : CompositePoint(cont, {}, {}) {
    }
    CompositePoint(std::initializer_list<double> cont, std::initializer_list<int> integer)
        : CompositePoint(cont, integer, {}) {
    }

    bool HasContinuous() const {
        return continuous_.has_value();
    }
    bool HasInteger() const {
        return integer_.has_value();
    }
    bool HasCategorical() const {
        return categorical_.has_value();
    }

    std::size_t ContinuousDim() const {
        return continuous_ ? continuous_->Dimension() : 0;
    }
    std::size_t IntegerDim() const {
        return integer_ ? integer_->Dimension() : 0;
    }
    std::size_t CategoricalDim() const {
        return categorical_ ? categorical_->Dimension() : 0;
    }

    std::size_t Dimension() const override {
        return ContinuousDim() + IntegerDim() + CategoricalDim();
    }

    ContinuousPoint& Continuous() {
        if (!continuous_) {
            throw std::logic_error("CompositePoint: no ContinuousPoint");
        }
        return *continuous_;
    }
    IntegerPoint& Integer() {
        if (!integer_) {
            throw std::logic_error("CompositePoint: no IntegerPoint");
        }
        return *integer_;
    }
    CategoricalPoint& Categorical() {
        if (!categorical_) {
            throw std::logic_error("CompositePoint: no CategoricalPoint");
        }
        return *categorical_;
    }

    const ContinuousPoint& Continuous() const {
        if (!continuous_) {
            throw std::logic_error("CompositePoint: no ContinuousPoint");
        }
        return *continuous_;
    }
    const IntegerPoint& Integer() const {
        if (!integer_) {
            throw std::logic_error("CompositePoint: no IntegerPoint");
        }
        return *integer_;
    }
    const CategoricalPoint& Categorical() const {
        if (!categorical_) {
            throw std::logic_error("CompositePoint: no CategoricalPoint");
        }
        return *categorical_;
    }

    std::string ToString(std::size_t precision) const {
        std::ostringstream out;
        out << "{";

        bool first = true;
        if (continuous_) {
            out << continuous_->ToString(precision);
            first = false;
        }
        if (integer_) {
            if (!first) {
                out << ", ";
            }
            out << integer_->ToString();
            first = false;
        }
        if (categorical_) {
            if (!first) {
                out << ", ";
            }
            out << categorical_->ToString();
        }

        out << "}";
        return out.str();
    }

    std::string ToString() const override {
        return ToString(3);
    }

    std::string ToStringWithPrecision(std::size_t precision) const override {
        return ToString(precision);
    }

private:
    std::optional<ContinuousPoint> continuous_;
    std::optional<IntegerPoint> integer_;
    std::optional<CategoricalPoint> categorical_;
};

// -----------------------------
// Evaluation wrapper
// -----------------------------
using CompositeFunction = std::function<double(const CompositePoint&)>;

class Evaluator {
public:
    explicit Evaluator(CompositeFunction func) : func_(std::move(func)) {
    }

    double Evaluate(CompositePoint& point) const {
        double v = func_(point);
        point.SetValue(v);
        return v;
    }

    double EvaluateIfNeeded(CompositePoint& point) const {
        if (!point.HasValue()) {
            return Evaluate(point);
        }
        return point.Value();
    }

private:
    CompositeFunction func_;
};

}  // namespace Optimization
