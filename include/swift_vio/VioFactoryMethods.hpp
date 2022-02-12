#ifndef INCLUDE_SWIFT_VIO_VIOFACTORY_METHODS_HPP_
#define INCLUDE_SWIFT_VIO_VIOFACTORY_METHODS_HPP_

#include <swift_vio/CameraFrontendBase.h>
#include <swift_vio/EstimatorBase.h>
#include <swift_vio/SwiftParameters.hpp>

#include <loop_closure/LoopClosureMethod.hpp>
#include <loop_closure/LoopClosureParameters.hpp>
#include <gtsam/VioBackEndParams.h>

#include <loop_closure/LoopClosureDetectorParams.h>

namespace swift_vio {
std::shared_ptr<CameraFrontendBase> createFrontend(
    int numCameras, const FrontendOptions& frontendOptions);

std::shared_ptr<EstimatorBase> createBackend(
    const okvis::EstimatorOptions& backendParams);

/**
 * @brief createLoopClosureMethod
 * @param lcParams
 * @return
 */
std::shared_ptr<LoopClosureMethod> createLoopClosureMethod(
    std::shared_ptr<LoopClosureDetectorParams> lcParams);

}  // namespace swift_vio
#endif // INCLUDE_SWIFT_VIO_VIOFACTORY_METHODS_HPP_
