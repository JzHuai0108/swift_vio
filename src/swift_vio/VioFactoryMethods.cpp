#include <swift_vio/VioFactoryMethods.hpp>

#include <swift_vio/CalibrationFilter.hpp>
#include <swift_vio/FramewiseDescriptorFrontend.hpp>
#include <swift_vio/InitializationFreeFrontend.hpp>
#include <swift_vio/KltFrontend.hpp>
#include <swift_vio/MSCKF.hpp>
#include <swift_vio/SerialDescriptorFrontend.hpp>

#include <gtsam/RiSlidingWindowSmoother.hpp>
#include <gtsam/SlidingWindowSmoother.hpp>
#include <swift_vio/TFVIO.hpp>

#include <loop_closure/LoopClosureDetector.h>

namespace swift_vio {
std::shared_ptr<okvis::VioFrontendInterface> createFrontend(
    int numCameras, const FrontendOptions& frontendOptions,
    EstimatorAlgorithm algorithm) {
  if (algorithm == EstimatorAlgorithm::OKVIS) {
      return std::shared_ptr<okvis::VioFrontendInterface>(
          new okvis::Frontend(numCameras, frontendOptions));
  }

  switch (frontendOptions.featureTrackingMethod) {
    case FeatureTrackingScheme::FramewiseKLT:
      return std::shared_ptr<okvis::VioFrontendInterface>(
            new swift_vio::KltFrontend(numCameras, frontendOptions));
    case FeatureTrackingScheme::SingleThreadKeyframeDescMatching:
      return std::shared_ptr<okvis::VioFrontendInterface>(
            new swift_vio::SerialDescriptorFrontend(numCameras, frontendOptions));
    case FeatureTrackingScheme::FramewiseDescriptorMatching:
      return std::shared_ptr<okvis::VioFrontendInterface>(
            new swift_vio::FramewiseDescriptorFrontend(numCameras, frontendOptions)); 
    default:
      return std::shared_ptr<okvis::VioFrontendInterface>(
            new swift_vio::InitializationFreeFrontend(numCameras, frontendOptions));
  }
}

std::shared_ptr<okvis::EstimatorBase> createBackend(
    EstimatorAlgorithm algorithm,
    const BackendParams& backendParams,
    std::shared_ptr<okvis::ceres::Map> mapPtr) {
  switch (algorithm) {
    // we do not use make_shared because it may interfere with alignment, see
    // http://eigen.tuxfamily.org/bz/show_bug.cgi?id=1049
    case EstimatorAlgorithm::OKVIS:
      return std::shared_ptr<okvis::EstimatorBase>(new okvis::Estimator(mapPtr));

    case EstimatorAlgorithm::SlidingWindowSmoother:
      return std::shared_ptr<okvis::EstimatorBase>(
          new SlidingWindowSmoother(backendParams, mapPtr));

    case EstimatorAlgorithm::RiSlidingWindowSmoother:
      return std::shared_ptr<okvis::EstimatorBase>(
          new RiSlidingWindowSmoother(backendParams, mapPtr));

    case EstimatorAlgorithm::HybridFilter:
      return std::shared_ptr<okvis::EstimatorBase>(new HybridFilter(mapPtr));

    case EstimatorAlgorithm::CalibrationFilter:
      return std::shared_ptr<okvis::EstimatorBase>(new CalibrationFilter(mapPtr));

    case EstimatorAlgorithm::MSCKF:
      return std::shared_ptr<okvis::EstimatorBase>(new MSCKF(mapPtr));

    case EstimatorAlgorithm::TFVIO:
      return std::shared_ptr<okvis::EstimatorBase>(new TFVIO(mapPtr));

    default:
      LOG(ERROR) << "Unknown Estimator type!";
      break;
  }
  return std::shared_ptr<okvis::Estimator>();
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
