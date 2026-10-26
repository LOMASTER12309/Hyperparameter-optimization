#pragma once

#include "function.hpp"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <random>
#include <stdexcept>
#include <vector>

namespace Optimization {

class ContinuousRange {
public:
    ContinuousRange() = default;

    ContinuousRange(std::vector<double> left, std::vector<double> right)
        : left_(std::move(left)), right_(std::move(right)) {
        ValidateBounds();
    }

    std::size_t Dimension() const {
        return left_.size();
    }

    const std::vector<double>& Left() const {
        return left_;
    }

    const std::vector<double>& Right() const {
        return right_;
    }

    bool Contains(const ContinuousPoint& point) const {
        if (point.values.size() != Dimension()) {
            return false;
        }
        for (std::size_t i = 0; i < Dimension(); ++i) {
            if (point.values[i] < left_[i] || point.values[i] > right_[i]) {
                return false;
            }
        }
        return true;
    }

    void Repair(ContinuousPoint& point) const {
        EnsureSameDim(point.values.size(), Dimension(), "ContinuousRange::Repair");
        for (std::size_t i = 0; i < Dimension(); ++i) {
            point.values[i] = std::clamp(point.values[i], left_[i], right_[i]);
        }
    }

    template <class URng>
    ContinuousPoint Sample(URng& rng) const {
        ContinuousPoint point(Dimension());
        for (std::size_t i = 0; i < Dimension(); ++i) {
            std::uniform_real_distribution<double> dist(left_[i], right_[i]);
            point.values[i] = dist(rng);
        }
        return point;
    }

private:
    static void EnsureSameDim(std::size_t got, std::size_t expected, const char* where) {
        if (got != expected) {
            throw std::invalid_argument(std::string(where) + ": dimension mismatch");
        }
    }

    void ValidateBounds() const {
        if (left_.size() != right_.size()) {
            throw std::invalid_argument("ContinuousRange: left/right dimension mismatch");
        }
        for (std::size_t i = 0; i < left_.size(); ++i) {
            if (!(left_[i] <= right_[i])) {
                throw std::invalid_argument("ContinuousRange: left[i] must be <= right[i]");
            }
        }
    }

    std::vector<double> left_;
    std::vector<double> right_;
};

// Integer search domain: [left[i], right[i]]
class IntegerRange {
public:
    IntegerRange() = default;

    IntegerRange(std::vector<int> left, std::vector<int> right)
        : left_(std::move(left)), right_(std::move(right)) {
        ValidateBounds();
    }

    std::size_t Dimension() const {
        return left_.size();
    }

    const std::vector<int>& Left() const {
        return left_;
    }

    const std::vector<int>& Right() const {
        return right_;
    }

    bool Contains(const IntegerPoint& point) const {
        if (point.values.size() != Dimension()) {
            return false;
        }
        for (std::size_t i = 0; i < Dimension(); ++i) {
            if (point.values[i] < left_[i] || point.values[i] > right_[i]) {
                return false;
            }
        }
        return true;
    }

    void Repair(IntegerPoint& point) const {
        EnsureSameDim(point.values.size(), Dimension(), "IntegerRange::Repair");
        for (std::size_t i = 0; i < Dimension(); ++i) {
            point.values[i] = std::clamp(point.values[i], left_[i], right_[i]);
        }
    }

    template <class URng>
    IntegerPoint Sample(URng& rng) const {
        IntegerPoint point(Dimension());
        for (std::size_t i = 0; i < Dimension(); ++i) {
            std::uniform_int_distribution<int> dist(left_[i], right_[i]);
            point.values[i] = dist(rng);
        }
        return point;
    }

private:
    static void EnsureSameDim(std::size_t got, std::size_t expected, const char* where) {
        if (got != expected) {
            throw std::invalid_argument(std::string(where) + ": dimension mismatch");
        }
    }

    void ValidateBounds() const {
        if (left_.size() != right_.size()) {
            throw std::invalid_argument("IntegerRange: left/right dimension mismatch");
        }
        for (std::size_t i = 0; i < left_.size(); ++i) {
            if (left_[i] > right_[i]) {
                throw std::invalid_argument("IntegerRange: left[i] must be <= right[i]");
            }
        }
    }

    std::vector<int> left_;
    std::vector<int> right_;
};

// Categorical search area indices: [left[i], right[i]]
// Typical use: left[i] = 0, right[i] = (count_i - 1)
class CategoricalRange {
public:
    CategoricalRange() = default;

    CategoricalRange(std::vector<std::size_t> left, std::vector<std::size_t> right)
        : left_(std::move(left)), right_(std::move(right)) {
        ValidateBounds();
    }

    // Нумерация с нуля [0, count-1]
    static CategoricalRange FromCounts(const std::vector<std::size_t>& counts) {
        std::vector<std::size_t> left(counts.size(), 0);
        std::vector<std::size_t> right(counts.size(), 0);
        for (std::size_t i = 0; i < counts.size(); ++i) {
            if (counts[i] == 0) {
                throw std::invalid_argument("CategoricalRange::FromCounts: counts[i] must be > 0");
            }
            right[i] = counts[i] - 1;
        }
        return CategoricalRange(std::move(left), std::move(right));
    }

    std::size_t Dimension() const {
        return left_.size();
    }

    const std::vector<std::size_t>& Left() const {
        return left_;
    }

    const std::vector<std::size_t>& Right() const {
        return right_;
    }

    bool Contains(const CategoricalPoint& point) const {
        if (point.values.size() != Dimension()) {
            return false;
        }
        for (std::size_t i = 0; i < Dimension(); ++i) {
            if (point.values[i] < left_[i] || point.values[i] > right_[i]) {
                return false;
            }
        }
        return true;
    }

    void Repair(CategoricalPoint& point) const {
        EnsureSameDim(point.values.size(), Dimension(), "CategoricalRange::Repair");
        for (std::size_t i = 0; i < Dimension(); ++i) {
            if (point.values[i] < left_[i]) {
                point.values[i] = left_[i];
            }
            if (point.values[i] > right_[i]) {
                point.values[i] = right_[i];
            }
        }
    }

    template <class URng>
    CategoricalPoint Sample(URng& rng) const {
        CategoricalPoint point(Dimension());
        for (std::size_t i = 0; i < Dimension(); ++i) {
            std::uniform_int_distribution<std::size_t> dist(left_[i], right_[i]);
            point.values[i] = dist(rng);
        }
        return point;
    }

private:
    static void EnsureSameDim(std::size_t got, std::size_t expected, const char* where) {
        if (got != expected) {
            throw std::invalid_argument(std::string(where) + ": dimension mismatch");
        }
    }

    void ValidateBounds() const {
        if (left_.size() != right_.size()) {
            throw std::invalid_argument("CategoricalRange: left/right dimension mismatch");
        }
        for (std::size_t i = 0; i < left_.size(); ++i) {
            if (left_[i] > right_[i]) {
                throw std::invalid_argument("CategoricalRange: left[i] must be <= right[i]");
            }
        }
    }

    std::vector<std::size_t> left_;
    std::vector<std::size_t> right_;
};

// -----------------------------
// Composite search area: optional parts, same idea (left/right exist per present part)
// -----------------------------
class CompositeRange {
public:
    CompositeRange() = default;

    CompositeRange(std::optional<ContinuousRange> continuous, std::optional<IntegerRange> integer,
                    std::optional<CategoricalRange> categorical)
        : continuous_(std::move(continuous)),
          integer_(std::move(integer)),
          categorical_(std::move(categorical)) {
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

    const std::optional<ContinuousRange>& Continuous() const {
        return continuous_;
    }

    const std::optional<IntegerRange>& Integer() const {
        return integer_;
    }

    const std::optional<CategoricalRange>& Categorical() const {
        return categorical_;
    }

    bool Contains(const CompositePoint& point) const {
        if (continuous_) {
            if (!point.HasContinuous() || !continuous_->Contains(point.Continuous())) {
                return false;
            }
        }
        if (integer_) {
            if (!point.HasInteger() || !integer_->Contains(point.Integer())) {
                return false;
            }
        }
        if (categorical_) {
            if (!point.HasCategorical() || !categorical_->Contains(point.Categorical())) {
                return false;
            }
        }
        return true;
    }

    void Repair(CompositePoint& point) const {
        if (continuous_) {
            if (!point.HasContinuous()) {
                throw std::logic_error("CompositeRange::Repair: point has no ContinuousPoint");
            }
            continuous_->Repair(point.Continuous());
        }
        if (integer_) {
            if (!point.HasInteger()) {
                throw std::logic_error("CompositeRange::Repair: point has no IntegerPoint");
            }
            integer_->Repair(point.Integer());
        }
        if (categorical_) {
            if (!point.HasCategorical()) {
                throw std::logic_error("CompositeRange::Repair: point has no CategoricalPoint");
            }
            categorical_->Repair(point.Categorical());
        }
        point.ResetValue();
    }

    template <class URng>
    CompositePoint Sample(URng& rng) const {
        std::optional<ContinuousPoint> continuous_point;
        std::optional<IntegerPoint> integer_point;
        std::optional<CategoricalPoint> categorical_point;

        if (continuous_) {
            continuous_point = continuous_->Sample(rng);
        }
        if (integer_) {
            integer_point = integer_->Sample(rng);
        }
        if (categorical_) {
            categorical_point = categorical_->Sample(rng);
        }

        return CompositePoint(std::move(continuous_point), std::move(integer_point),
                              std::move(categorical_point));
    }

private:
    std::optional<ContinuousRange> continuous_;
    std::optional<IntegerRange> integer_;
    std::optional<CategoricalRange> categorical_;
};

}  // namespace Optimization
