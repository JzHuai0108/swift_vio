#include "swift_vio/ImuInitializer.h"

#include "swift_vio/EstimationHelper.h"
#include "swift_vio/InitialNavState.hpp"
#include "swift_vio/TimingUtilities.h"
#include "swift_vio/ceres/EuclideanParamBlockSized.hpp"
#include "swift_vio/ceres/InverseDepthPointBlock.hpp"
#include "swift_vio/ceres/RsReprojectionErrorAidpAdapter.hpp"
#include "swift_vio/FeatureTriangulation.hpp"
#include <swift_vio/PointLandmark.hpp>

#include <okvis/IdProvider.hpp>
#include "okvis/ceres/ImuError.hpp"
#include <okvis/timing/Timers.hpp>

namespace swift_vio {
ImuInitializer::ImuInitializer(const okvis::EstimatorOptions &options) :
  EstimatorBase(options), numNFrames_(0u) {
  initStatus_ = InitializationStatus::Ongoing;
}

void ImuInitializer::estimate(
    std::shared_ptr<const VisualMatcherOutput> syncedData) {
  if (!initialNavState_.initializeToCustomPose) {
    okvis::kinematics::Transformation T_WS;
    bool success0 = swift_vio::initPoseFromImu(
        syncedData->imuMeasurements, syncedData->currentNFrame->timestamp(),
        T_WS);
    OKVIS_ASSERT_TRUE_DBG(
        Exception, success0,
        "pose could not be initialized from imu measurements.");
    if (!success0)
      return;
    initialNavState_.updatePose(T_WS, syncedData->currentNFrame->timestamp());
  }
  initStatus_ = InitializationStatus::RunningNonlinEst;
}

}  // namespace swift_vio
