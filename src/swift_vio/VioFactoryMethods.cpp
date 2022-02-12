#include <swift_vio/VioFactoryMethods.hpp>

#include <swift_vio/FeatureTrackingFrontend.hpp>
#include <swift_vio/SlidingWindowFilter.h>
#include <swift_vio/SlidingWindowSmoother.h>

#include <okvis/Parameters.hpp>

#include <loop_closure/LoopClosureDetector.h>

namespace swift_vio {
std::shared_ptr<CameraFrontendBase> createFrontend(
    int numCameras, const FrontendOptions& frontendOptions) {
  switch (frontendOptions.featureTrackingMethod) {
    default:
      return std::shared_ptr<CameraFrontendBase>(
            new swift_vio::FeatureTrackingFrontend(numCameras, frontendOptions));
  }
}

std::shared_ptr<EstimatorBase> createBackend(
    const okvis::EstimatorOptions &options) {
  switch (options.algorithm) {
    // we do not use make_shared because it may interfere with alignment, see
    // http://eigen.tuxfamily.org/bz/show_bug.cgi?id=1049
    case EstimatorAlgorithm::SlidingWindowSmoother:
      return std::shared_ptr<EstimatorBase>(new SlidingWindowSmoother(options));

    case EstimatorAlgorithm::SlidingWindowFilter:
      return std::shared_ptr<EstimatorBase>(new SlidingWindowFilter(options));

    default:
      LOG(ERROR) << "Unknown Estimator type!";
      break;
  }
  return std::shared_ptr<EstimatorBase>();
}

std::shared_ptr<LoopClosureMethod> createLoopClosureMethod(
    std::shared_ptr<LoopClosureDetectorParams> lcParams) {
  switch (lcParams->loop_closure_method_) {
    case LoopClosureMethodType::OrbBoW:
      return std::shared_ptr<LoopClosureMethod>(
          new LoopClosureDetector(lcParams));
    default:
      return std::shared_ptr<LoopClosureMethod>(
          new LoopClosureMethod());
  }
}

}  // namespace swift_vio
