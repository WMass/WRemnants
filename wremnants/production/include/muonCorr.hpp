#ifndef WREMNANTS_MUONCORR_H
#define WREMNANTS_MUONCORR_H

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include <eigen3/Eigen/Dense>
#include <eigen3/unsupported/Eigen/CXX11/Tensor>

namespace wrem {

double scaleWeight(double weight, double scale) {
  weight = weight == 0. ? 1. : weight;
  return std::exp(scale * std::log(std::abs(weight))) *
         std::copysign(1., weight);
}

template <size_t ETABINS, size_t T>
Eigen::TensorFixedSize<double, Eigen::Sizes<2, ETABINS>>
dummyScaleFromMassWeights(
    double nominal_weight,
    Eigen::TensorFixedSize<double, Eigen::Sizes<T>> &weights, double eta,
    double scale, bool isW = true) {

  const double refMass = isW ? 80351.81229 : 91153.50974;
  constexpr size_t centralIdx = 10;
  static_assert(T >= 2 * centralIdx + 1);
  static_assert(ETABINS > 0);
  const double scaleMeV = refMass * scale;
  if (!(std::abs(scaleMeV) <= 10. * centralIdx)) {
    throw std::out_of_range(
        "Maximum allowed range for momentum scale uncertainty is 100 MeV!");
  }
  const size_t step10MeV =
      std::min(centralIdx, size_t(std::abs(scaleMeV) / 10.) + 1);
  const double scaleFac = scaleMeV / (10. * step10MeV);

  Eigen::TensorFixedSize<double, Eigen::Sizes<2, ETABINS>> outWeights;
  outWeights.setConstant(nominal_weight);

  const double etaStep = 2 * 2.4 / ETABINS;
  if (!std::isfinite(eta)) {
    throw std::invalid_argument(
        "Expected finite eta for momentum scale weights");
  }
  const size_t ieta = std::min(
      ETABINS - 1, size_t((std::clamp(eta, -2.4, 2.4) + 2.4) / etaStep));
  // Down weight, then up weight
  outWeights(0, ieta) =
      scaleWeight(weights[centralIdx - step10MeV], scaleFac) * nominal_weight;
  outWeights(1, ieta) =
      scaleWeight(weights[centralIdx + step10MeV], scaleFac) * nominal_weight;
  return outWeights;
}

template <size_t N_MASSWEIGHTS>
Eigen::TensorFixedSize<double, Eigen::Sizes<2>>
scaleShiftWeightsFromMassWeights(
    double nominal_weight,
    Eigen::TensorFixedSize<double, Eigen::Sizes<N_MASSWEIGHTS>> &weights,
    double scale, bool isW = true) {
  Eigen::TensorFixedSize<double, Eigen::Sizes<2>> res;
  // Down weight, then up weight
  res(0) = dummyScaleFromMassWeights<1, N_MASSWEIGHTS>(nominal_weight, weights,
                                                       0, scale, isW)(0, 0);
  res(1) = dummyScaleFromMassWeights<1, N_MASSWEIGHTS>(nominal_weight, weights,
                                                       0, scale, isW)(1, 0);
  return res;
}

}; // namespace wrem

#endif
