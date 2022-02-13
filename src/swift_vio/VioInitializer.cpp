#include "swift_vio/VioInitializer.h"
#include "swift_vio/InitialNavState.hpp"

namespace swift_vio {
VioInitializer::VioInitializer() : numNFrames_(0u) {

}

void VioInitializer::estimate(
    std::shared_ptr<const VisualMatcherOutput> featureMatches) {
  if (numNFrames_ == 0) {
    // first frame ever
    okvis::kinematics::Transformation T_WS;
    bool success = swift_vio::initPoseFromImu(featureMatches->imuMeasurements, T_WS);
    OKVIS_ASSERT_TRUE_DBG(
        Exception, success,
        "pose could not be initialized from imu measurements.");
    // other initial values are at
    initialNavState_.v_WS;
    imuRig_.at(0).getGyroBias();
    imuRig_.at(0).getAccelBias();
    imuRig_.at(0).getImuAugmentedParams();
  }
  ++numNFrames_;
}

}  // namespace swift_vio
