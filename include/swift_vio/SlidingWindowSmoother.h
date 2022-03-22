#ifndef SLIDINGWINDOWSMOOTHER_H
#define SLIDINGWINDOWSMOOTHER_H

#include <okvis/ceres/CeresIterationCallback.hpp>
#include <okvis/ceres/MarginalizationError.hpp>
#include <okvis/Parameters.hpp>
#include <swift_vio/EstimatorBase.h>

namespace swift_vio {
class SlidingWindowSmoother : public EstimatorBase
{
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  SlidingWindowSmoother(const okvis::EstimatorOptions &options);

//  bool addStates(okvis::MultiFramePtr, const okvis::ImuMeasurementDeque &, bool) final;

  bool setOptimizationTimeLimit(double timeLimit);

  void estimate(std::shared_ptr<const VisualMatcherOutput> featureMatches) final;

  bool applyMarginalizationStrategy(MapPointVector &) final;

private:
  okvis::EstimatorOptions estimatorOptions_;

  // loss function for reprojection errors
  std::shared_ptr<::ceres::LossFunction> cauchyLossFunctionPtr_; ///< Cauchy loss.
  std::shared_ptr<::ceres::LossFunction> huberLossFunctionPtr_; ///< Huber loss.

  // the marginalized error term
  std::shared_ptr<okvis::ceres::MarginalizationError> marginalizationErrorPtr_; ///< The marginalisation class
  ::ceres::ResidualBlockId marginalizationResidualId_; ///< Remembers the marginalisation object's Id

  // ceres iteration callback object
  std::unique_ptr<okvis::ceres::CeresIterationCallback> ceresCallback_; ///< Maybe there was a callback registered, store it here.
};
}  // namespace swift_vio
#endif // SLIDINGWINDOWSMOOTHER_H
