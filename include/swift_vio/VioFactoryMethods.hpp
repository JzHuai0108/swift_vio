#ifndef INCLUDE_SWIFT_VIO_VIOFACTORY_METHODS_HPP_
#define INCLUDE_SWIFT_VIO_VIOFACTORY_METHODS_HPP_

#include <io_wrap/PgoPublisher.hpp>
#include <io_wrap/Publisher.hpp>

#include <swift_vio/CameraFrontendBase.h>
#include <swift_vio/EstimatorBase.h>
#include <swift_vio/VioSystemBase.h>
#include <swift_vio/SwiftParameters.hpp>

#include <loop_closure/LoopClosureMethod.hpp>
#include <loop_closure/LoopClosureParameters.hpp>
#include <gtsam/VioBackEndParams.h>

#include <loop_closure/LoopClosureDetectorParams.h>

namespace swift_vio {
std::shared_ptr<CameraFrontendBase> createFrontend(
    int numCameras, const FrontendOptions& frontendOptions);

std::shared_ptr<EstimatorBase> createInitializer(
    const okvis::EstimatorOptions& options);

std::shared_ptr<EstimatorBase> createBackend(
    const okvis::EstimatorOptions& backendParams);

/**
 * @brief createLoopClosureMethod
 * @param lcParams
 * @return
 */
std::shared_ptr<LoopClosureMethod> createLoopClosureMethod(
    std::shared_ptr<LoopClosureDetectorParams> lcParams);

/**
 * @brief registerCallbacks
 * @param output_dir
 * @param parameters
 * @param vioSystem
 * @param publisher
 * @param pgoPublisher
 * @return
 */
void registerCallbacks(const std::string &output_dir,
                       const okvis::VioParameters &parameters,
                       std::shared_ptr<VioSystemBase> vioSystem,
                       StreamPublisher *publisher, PgoPublisher *pgoPublisher);

}  // namespace swift_vio

namespace okvis {
  class EstimatorBase;
  std::shared_ptr<EstimatorBase> createBackend(
      const EstimatorOptions &backendParams);
}  // namespace okvis

#endif // INCLUDE_SWIFT_VIO_VIOFACTORY_METHODS_HPP_
