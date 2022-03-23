#include "swift_vio/SlidingWindowSmoother.h"
#include "okvis/ceres/CeresIterationCallback.hpp"

#include <swift_vio/TimingUtilities.h>

namespace swift_vio {
SlidingWindowSmoother::SlidingWindowSmoother(
    const okvis::EstimatorOptions &options)
    : EstimatorBase(), estimatorOptions_(options) {}

void SlidingWindowSmoother::estimate(std::shared_ptr<const VisualMatcherOutput> featureMatches) {
//  int maxIterations = estimatorOptions_.max_iterations;
//  int numThreads = estimatorOptions_.numThreads;
//  bool verbose = estimatorOptions_.verbose;

  okvis::Time stateEpoch = TimingUtilities::computeStateTimestamp(cameraRig_, featureMatches->currentNFrame);
}

bool SlidingWindowSmoother::applyMarginalizationStrategy(MapPointVector &/*removedLandmarks*/) {
  return true;
}

// Set a time limit for the optimization process.
bool SlidingWindowSmoother::setOptimizationTimeLimit(double timeLimit) {
  if(ceresCallback_ != nullptr) {
    if(timeLimit < 0.0) {
      // no time limit => set minimum iterations to maximum iterations
      ceresCallback_->setMinimumIterations(mapPtr_->options.max_num_iterations);
      return true;
    }
    ceresCallback_->setTimeLimit(timeLimit);
    ceresCallback_->setMinimumIterations(estimatorOptions_.min_iterations);
    return true;
  }
  else if(timeLimit >= 0.0) {
    ceresCallback_ = std::unique_ptr<okvis::ceres::CeresIterationCallback>(
          new okvis::ceres::CeresIterationCallback(timeLimit, estimatorOptions_.min_iterations));
    mapPtr_->options.callbacks.push_back(ceresCallback_.get());
    return true;
  }
  // no callback yet registered with ceres.
  // but given time limit is lower than 0, so no callback needed
  return true;
}
}  // namespace swift_vio
