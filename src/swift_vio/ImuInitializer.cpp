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
  okvis::Time stateTime = TimingUtilities::computeStateTimestamp(cameraRig_, syncedData->currentNFrame);

  inertialMeasForStates_.push_back(syncedData->imuMeasurements);

  if (!initialNavState_.initializeToCustomPose) {
    okvis::kinematics::Transformation T_WS;
    bool success0 = swift_vio::initPoseFromImu(
        syncedData->imuMeasurements, stateTime,
        T_WS);
    OKVIS_ASSERT_TRUE_DBG(
        Exception, success0,
        "pose could not be initialized from imu measurements.");
    if (!success0)
      return;
    initialNavState_.updatePose(T_WS, stateTime);
  }

  // TODO(jhuai): initialize the biases depending on the optic flow of the first few frames,
  // then copy the states to the SWF.
  // The below assumes that the system starts from standstill.
//  Eigen::Vector3d gravityB =
//      initialNavState_.q_WS.conjugate() * imuParametersVec_.at(0)->gravity();
//  okvis::ImuMeasurement biases;
//  okvis::Duration radius(0.05);
//  okvis::ImuMeasurementDeque imuMeas =
//      inertialMeasForStates_.find(stateTime - radius, stateTime + radius, false);
//  swift_vio::initBiasesFromStaticImu(imuMeas, gravityB, &biases);

//  size_t imuIdx = 0u;
//  imuRig_.at(imuIdx).setGyroBias(biases.measurement.gyroscopes);
//  imuRig_.at(imuIdx).setAccelBias(biases.measurement.accelerometers);
  initStatus_ = InitializationStatus::RunningNonlinEst;
}

}  // namespace swift_vio
