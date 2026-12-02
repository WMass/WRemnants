#pragma once

#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <utility>
#include <vector>

namespace wrem {
// Input vectors are validated by load_vacuum_polarization before construction.
class PhotonVacuumPolarization {
public:
    PhotonVacuumPolarization(std::vector<double> mass, std::vector<double> weight)
        : mass_(std::move(mass)), weight_(std::move(weight)) {}

    double operator()(double q) const {
        if (!std::isfinite(q) || q < mass_.front() || q > mass_.back()) {
            throw std::out_of_range("LHE dimuon mass is outside the SCETlib vacuum polarization table");
        }
        const auto hi = std::lower_bound(mass_.begin(), mass_.end(), q) - mass_.begin();
        if (mass_[hi] == q) return weight_[hi];
        const auto lo = hi - 1;
        const double t = (q - mass_[lo]) / (mass_[hi] - mass_[lo]);
        return weight_[lo] + t * (weight_[hi] - weight_[lo]);
    }

private:
    std::vector<double> mass_;
    std::vector<double> weight_;
};
} // namespace wrem
