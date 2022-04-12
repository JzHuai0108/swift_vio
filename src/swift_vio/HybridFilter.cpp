#include <swift_vio/HybridFilter.hpp>

#include <swift_vio/FeatureTriangulation.hpp>
#include <glog/logging.h>

#include <io_wrap/StreamHelper.hpp>

#include <okvis/assert_macros.hpp>

#include <okvis/ceres/Map.hpp>
#include <okvis/ceres/SpeedAndBiasError.hpp>
#include <okvis/IdProvider.hpp>
#include <okvis/MultiFrame.hpp>
#include <okvis/timing/Timer.hpp>

#include <swift_vio/ceres/CameraTimeParamBlock.hpp>
#include <swift_vio/ceres/EuclideanParamBlock.hpp>
#include <swift_vio/ceres/NormalVectorParameterBlock.hpp>
#include <okvis/ceres/PoseParameterBlock.hpp>
#include <swift_vio/EkfUpdater.h>
#include <swift_vio/EstimationHelper.h>
#include <swift_vio/ExtrinsicReps.hpp>
#include <swift_vio/FilterHelper.hpp>
#include <swift_vio/filterJacobians.h>
#include <swift_vio/FrameTypedefs.hpp>
#include <swift_vio/IoUtil.hpp>
#include <swift_vio/imu/ImuOdometry.h>
#include <swift_vio/MultipleTransformPointJacobian.hpp>
#include <swift_vio/PointLandmark.hpp>
#include <swift_vio/PointLandmarkModels.hpp>

#include <swift_vio/memory.h>

#include <vio/eigen_utils.h>

DEFINE_bool(use_RK4, false,
            "use 4th order runge-kutta or the trapezoidal "
            "rule for integrating IMU data and computing"
            " Jacobians");
DEFINE_bool(use_first_estimate, true,
            "use first estimates to compute covariance?");

DEFINE_int32(filter_init_strategy, 0,
             "0 for naive initialization, "
             "1 for init with heuristics, "
             "2 for init with an optimizer.");

namespace swift_vio {
// Constructor if a ceres map is already available.
HybridFilter::HybridFilter(std::shared_ptr<okvis::ceres::Map> mapPtr)
    : okvis::Estimator(mapPtr),
      triangulateTimer("3.1.1.1 triangulateMapPoint", true),
      computeHTimer("3.1.1 featureJacobian", true),
      updateLandmarksTimer("3.1.5 updateLandmarks", true),
      optimizerCovarianceTimer("1.1 optimizerCovariance", true),
      zeroVelocityUpdateTimer("1.2 zeroVelocityUpdateAtStart", true),
      mTrackLengthAccumulator(100, 0u), minCulledFrames_(3u),
      delayInitFrames_(0),
      cameraExtrinsicAdaptedToOptimizer_(false) {}

// The default constructor.
HybridFilter::HybridFilter()
    : okvis::Estimator(), triangulateTimer("3.1.1.1 triangulateMapPoint", true),
      computeHTimer("3.1.1 featureJacobian", true),
      updateLandmarksTimer("3.1.5 updateLandmarks", true),
      optimizerCovarianceTimer("1.1 optimizerCovariance", true),
      zeroVelocityUpdateTimer("1.2 zeroVelocityUpdateAtStart", true),
      mTrackLengthAccumulator(100, 0u), minCulledFrames_(3u),
      delayInitFrames_(0),
      cameraExtrinsicAdaptedToOptimizer_(false) {}

HybridFilter::~HybridFilter() {
  LOG(INFO) << "Destructing HybridFilter";
}

void HybridFilter::setPointLandmarkOptions(const swift_vio::PointLandmarkOptions& plOptions) {
  pointLandmarkOptions_ = plOptions;
  swift_vio::Feature::optimization_config.max_depth =
      plOptions.triangulationMaxDepth;
  landmarkParamizationPtr_ = createLandmarkLocalParameterization(pointLandmarkOptions_.landmarkModelId);
}

void HybridFilter::addImuAugmentedStates(int imu_id,
                                         okvis::EstimatorBase::SpecificSensorStatesContainer* imuInfo) {
  imuInfo->at(ImuSensorStates::TG).exists = false;
  imuInfo->at(ImuSensorStates::TS).exists = false;
  imuInfo->at(ImuSensorStates::TA).exists = false;
  int imuModelId = imuRig_.getModelId(0);
  // Use the same block for those parameters that are assumed constant and updated in the filter.
  if (statesMap_.size() > 1) {
    std::map<uint64_t, States>::reverse_iterator lastElementIterator =
        statesMap_.rbegin();
    lastElementIterator++;
    const okvis::EstimatorBase::SpecificSensorStatesContainer &prevImuInfo =
        lastElementIterator->second.sensors.at(SensorStates::Imu).at(imu_id);
    switch (imuModelId) {
    case Imu_BG_BA_MG_TS_MA::kModelId:
      imuInfo->at(ImuSensorStates::TG).id =
          prevImuInfo.at(ImuSensorStates::TG).id;
      imuInfo->at(ImuSensorStates::TS).id =
          prevImuInfo.at(ImuSensorStates::TS).id;
      imuInfo->at(ImuSensorStates::TA).id =
          prevImuInfo.at(ImuSensorStates::TA).id;
      imuInfo->at(ImuSensorStates::SpeedAndBias).startIndexInCov =
          prevImuInfo.at(ImuSensorStates::SpeedAndBias).startIndexInCov;
      imuInfo->at(ImuSensorStates::TG).startIndexInCov =
          prevImuInfo.at(ImuSensorStates::TG).startIndexInCov;
      imuInfo->at(ImuSensorStates::TS).startIndexInCov =
          prevImuInfo.at(ImuSensorStates::TS).startIndexInCov;
      imuInfo->at(ImuSensorStates::TA).startIndexInCov =
          prevImuInfo.at(ImuSensorStates::TA).startIndexInCov;
      imuInfo->at(ImuSensorStates::TG).exists = true;
      imuInfo->at(ImuSensorStates::TS).exists = true;
      imuInfo->at(ImuSensorStates::TA).exists = true;
      break;
    default:
      break;
    }
  } else {
    Eigen::VectorXd imuAugmentedParams =
        imuRig_.getImuAugmentedParams();
    switch (imuModelId) {
      case Imu_BG_BA_TG_TS_TA::kModelId: {
        Eigen::Matrix<double, 9, 1> TG = imuAugmentedParams.head<9>();
        uint64_t id = okvis::IdProvider::instance().newId();
        std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tgBlockPtr(
            new okvis::ceres::ShapeMatrixParamBlock(TG, id));
        mapPtr_->addParameterBlock(tgBlockPtr, okvis::ceres::Map::Trivial);
        imuInfo->at(ImuSensorStates::TG).id = id;

        const Eigen::Matrix<double, 9, 1> TS = imuAugmentedParams.segment<9>(9);
        id = okvis::IdProvider::instance().newId();
        std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tsBlockPtr(
            new okvis::ceres::ShapeMatrixParamBlock(TS, id));
        mapPtr_->addParameterBlock(tsBlockPtr, okvis::ceres::Map::Trivial);
        imuInfo->at(ImuSensorStates::TS).id = id;

        Eigen::Matrix<double, 9, 1> TA = imuAugmentedParams.tail<9>();
        id = okvis::IdProvider::instance().newId();
        std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> taBlockPtr(
            new okvis::ceres::ShapeMatrixParamBlock(TA, id));
        mapPtr_->addParameterBlock(taBlockPtr, okvis::ceres::Map::Trivial);
        imuInfo->at(ImuSensorStates::TA).id = id;
        imuInfo->at(ImuSensorStates::TG).exists = true;
        imuInfo->at(ImuSensorStates::TS).exists = true;
        imuInfo->at(ImuSensorStates::TA).exists = true;
      } break;
      case Imu_BG_BA::kModelId:
        break;
      default:
        LOG(WARNING) << "Adding parameter block not implemented for IMU model "
                     << imuModelId;
        break;
    }
    // The startIndex in covariance will be initialized along with covariance.
  }
}

void HybridFilter::usePreviousCameraParamBlocks(
    std::map<uint64_t, States>::const_reverse_iterator prevStateRevIter,
    size_t cameraIndex, okvis::EstimatorBase::SpecificSensorStatesContainer* cameraInfos) const {
  // use the same block...
  // the following will point to the last states:
  const okvis::EstimatorBase::SpecificSensorStatesContainer& prevCameraInfo =
      prevStateRevIter->second.sensors.at(SensorStates::Camera).at(cameraIndex);
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::T_XCi).id =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::T_XCi).id;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).exists =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).exists;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).id =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).id;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Distortion).id =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::Distortion).id;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::TD).id =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::TD).id;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::TR).id =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::TR).id;

  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::T_XCi).startIndexInCov =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::T_XCi).startIndexInCov;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).startIndexInCov =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).startIndexInCov;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Distortion).startIndexInCov =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::Distortion).startIndexInCov;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::TD).startIndexInCov =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::TD).startIndexInCov;
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::TR).startIndexInCov =
      prevCameraInfo.at(okvis::EstimatorBase::CameraSensorStates::TR).startIndexInCov;
}

void HybridFilter::initializeCameraParamBlocks(
    okvis::Time stateEpoch, size_t cameraIndex,
    okvis::EstimatorBase::SpecificSensorStatesContainer* cameraInfos) {
  const okvis::kinematics::Transformation T_BC =
      cameraRig_.getCameraExtrinsic(cameraIndex);
  const okvis::kinematics::Transformation T_BC0 =
      cameraRig_.getCameraExtrinsic(kMainCameraIndex);
  uint64_t id = okvis::IdProvider::instance().newId();
  std::shared_ptr<okvis::ceres::PoseParameterBlock> extrinsicsParameterBlockPtr;
  switch (cameraRig_.getExtrinsicRepId(cameraIndex)) {
    case Extrinsic_p_CB::kModelId:
    case Extrinsic_p_BC_q_BC::kModelId:
      extrinsicsParameterBlockPtr.reset(
          new okvis::ceres::PoseParameterBlock(T_BC, id, stateEpoch));
      break;
    case Extrinsic_p_C0C_q_C0C::kModelId:
      extrinsicsParameterBlockPtr.reset(new okvis::ceres::PoseParameterBlock(
          T_BC0.inverse() * T_BC, id, stateEpoch));
      break;
  }
  mapPtr_->addParameterBlock(extrinsicsParameterBlockPtr, okvis::ceres::Map::Pose6dSimple);
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::T_XCi).id = id;
  if (cameraNoiseParametersVec_.at(cameraIndex).isExtrinsicsFixed()) {
    mapPtr_->setParameterBlockConstant(id);
  }

  Eigen::VectorXd allIntrinsics;
  cameraRig_.cameraGeometry(cameraIndex)->getIntrinsics(allIntrinsics);
  id = okvis::IdProvider::instance().newId();
  int projIntrinsicRepId = cameraRig_.getProjectionIntrinsicRepId(cameraIndex);
  const int minProjectionIntrinsicDim =
      cameraRig_.getMinimalProjectionIntrinsicDim(cameraIndex);
  if (!cameraNoiseParametersVec_.at(cameraIndex).isIntrinsicsFixed()) {
    Eigen::VectorXd optProjIntrinsics;
    ProjIntrinsicRepGlobalToLocal(projIntrinsicRepId, allIntrinsics,
                               &optProjIntrinsics);
    std::shared_ptr<okvis::ceres::EuclideanParamBlock>
        projIntrinsicParamBlockPtr(new okvis::ceres::EuclideanParamBlock(
            optProjIntrinsics, id, stateEpoch, minProjectionIntrinsicDim));
    mapPtr_->addParameterBlock(projIntrinsicParamBlockPtr,
                               okvis::ceres::Map::Parameterization::Trivial);
    cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).id = id;
  } else {
    Eigen::VectorXd optProjIntrinsics = allIntrinsics.head<4>();
    std::shared_ptr<okvis::ceres::EuclideanParamBlock>
        projIntrinsicParamBlockPtr(new okvis::ceres::EuclideanParamBlock(
            optProjIntrinsics, id, stateEpoch, 4));
    mapPtr_->addParameterBlock(projIntrinsicParamBlockPtr,
                               okvis::ceres::Map::Parameterization::Trivial);
    cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).id = id;
    mapPtr_->setParameterBlockConstant(id);
  }
  id = okvis::IdProvider::instance().newId();
  const int distortionDim = cameraRig_.getDistortionDim(cameraIndex);
  std::shared_ptr<okvis::ceres::EuclideanParamBlock> distortionParamBlockPtr(
      new okvis::ceres::EuclideanParamBlock(allIntrinsics.tail(distortionDim),
                                            id, stateEpoch,
                                            distortionDim));
  mapPtr_->addParameterBlock(distortionParamBlockPtr,
                             okvis::ceres::Map::Parameterization::Trivial);
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Distortion).id = id;
  if (cameraNoiseParametersVec_.at(cameraIndex).isIntrinsicsFixed()) {
    mapPtr_->setParameterBlockConstant(id);
  }

  id = okvis::IdProvider::instance().newId();
  std::shared_ptr<okvis::ceres::CameraTimeParamBlock> tdParamBlockPtr(
      new okvis::ceres::CameraTimeParamBlock(cameraRig_.getImageDelay(cameraIndex), id,
                                             stateEpoch));
  mapPtr_->addParameterBlock(tdParamBlockPtr,
                             okvis::ceres::Map::Parameterization::Trivial);
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::TD).id = id;

  id = okvis::IdProvider::instance().newId();
  std::shared_ptr<okvis::ceres::CameraTimeParamBlock> trParamBlockPtr(
      new okvis::ceres::CameraTimeParamBlock(cameraRig_.getReadoutTime(cameraIndex), id,
                                             stateEpoch));
  mapPtr_->addParameterBlock(trParamBlockPtr,
                             okvis::ceres::Map::Parameterization::Trivial);
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::TR).id = id;
  // The startIndex in covariance will be initialized along with covariance.
}

void HybridFilter::addCameraSystem(const okvis::cameras::NCameraSystem &cameras) {
  EstimatorBase::addCameraSystem(cameras);
  minCulledFrames_ = 4u > cameraRig_.numCameras() ? 4u - cameraRig_.numCameras() : 1u;
}

bool HybridFilter::addStates(okvis::MultiFramePtr multiFrame,
                             const okvis::ImuMeasurementDeque& imuMeasurements,
                             bool asKeyframe) {
  // note: this is before matching...
  okvis::kinematics::Transformation T_WS;
  okvis::SpeedAndBiases speedAndBias;
  okvis::Duration tdEstimate;
  okvis::Time correctedStateTime;  // time of current multiFrame corrected with
                                   // current td estimate
  // record the imu measurements between two consecutive states
  inertialMeasForStates_.push_back(imuMeasurements);
  if (statesMap_.empty()) {
    // in case this is the first frame ever, let's initialize the pose:
    tdEstimate.fromSec(cameraRig_.getImageDelay(kMainCameraIndex));
    correctedStateTime = multiFrame->timestamp(kMainCameraIndex) + tdEstimate;

    if (initialNavState_.initializeToCustomPose) {
      T_WS = okvis::kinematics::Transformation(initialNavState_.p_WS, initialNavState_.q_WS);
    } else {
      bool success0 = swift_vio::initPoseFromImu(imuMeasurements, correctedStateTime, T_WS);
      OKVIS_ASSERT_TRUE_DBG(
          Exception, success0,
          "pose could not be initialized from imu measurements.");
      if (!success0) return false;
      initialNavState_.updatePose(T_WS, correctedStateTime);
    }

    speedAndBias.head<3>() = initialNavState_.v_WS;
    speedAndBias.segment<3>(3) = imuParametersVec_.at(0)->initialGyroBias();
    speedAndBias.tail<3>() = imuParametersVec_.at(0)->initialAccelBias();
  } else {
    // get the previous states
    uint64_t T_WS_id = statesMap_.rbegin()->second.id;
    uint64_t speedAndBias_id = statesMap_.rbegin()
                                   ->second.sensors.at(SensorStates::Imu)
                                   .at(0)
                                   .at(ImuSensorStates::SpeedAndBias)
                                   .id;
    OKVIS_ASSERT_TRUE_DBG(
        Exception, mapPtr_->parameterBlockExists(T_WS_id),
        "this is an okvis bug. previous pose does not exist.");
    T_WS = std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
               mapPtr_->parameterBlockPtr(T_WS_id))
               ->estimate();

    speedAndBias = std::static_pointer_cast<okvis::ceres::SpeedAndBiasParameterBlock>(
                       mapPtr_->parameterBlockPtr(speedAndBias_id))
                       ->estimate();

    uint64_t td_id = statesMap_.rbegin()
                         ->second.sensors.at(SensorStates::Camera)
                         .at(kMainCameraIndex)
                         .at(okvis::EstimatorBase::CameraSensorStates::TD)
                         .id;
    tdEstimate =
        okvis::Duration(std::static_pointer_cast<okvis::ceres::CameraTimeParamBlock>(
                            mapPtr_->parameterBlockPtr(td_id))
                            ->estimate());
    correctedStateTime = multiFrame->timestamp(kMainCameraIndex) + tdEstimate;

    Eigen::VectorXd imuAugmentedParams =
        imuRig_.getImuAugmentedParams(0);

    // propagate pose, speedAndBias, and covariance
    okvis::Time startTime = statesMap_.rbegin()->second.timestamp;
    size_t navAndImuParamsDim = navStateAndImuParamsGravityMinDim();
    Eigen::MatrixXd Pkm1 =
        covariance_.topLeftCorner(navAndImuParamsDim, navAndImuParamsDim);
    Eigen::MatrixXd F_tot = Eigen::MatrixXd::Identity(navAndImuParamsDim, navAndImuParamsDim);
    int numUsedImuMeasurements = -1;
    okvis::Time latestImuEpoch = imuMeasurements.back().timeStamp;
    okvis::Time propagationTargetTime = correctedStateTime;
    if (latestImuEpoch < correctedStateTime) {
      propagationTargetTime = latestImuEpoch;
      LOG(WARNING) << "Latest IMU readings does not extend to corrected state "
                      "time. Is temporal_imu_data_overlap too small?";
    }
    Imu_BG_BA_TG_TS_TA iem;
    iem.updateParameters(speedAndBias.data() + 3, imuAugmentedParams.data());

    Eigen::Vector3d v_WS = speedAndBias.head<3>();
    numUsedImuMeasurements = ImuOdometry::propagation(
        imuMeasurements, *imuParametersVec_.at(0), T_WS, v_WS, iem, startTime,
        propagationTargetTime, &Pkm1, &F_tot,
        statesMap_.rbegin()->second.positionVelocityLin.get());
    speedAndBias.head<3>() = v_WS;

    if (numUsedImuMeasurements < 2) {
      LOG(WARNING) << "numUsedImuMeasurements " << numUsedImuMeasurements
                   << " is too small. correctedStateTime " << correctedStateTime
                   << " lastFrameTimestamp " << startTime << " tdEstimate "
                   << tdEstimate << std::endl;
    }
    okvis::Time secondLatestStateTime = statesMap_.rbegin()->second.timestamp;
    auto imuMeasCoverSecond =
        inertialMeasForStates_.findWindow(secondLatestStateTime, half_window_);
    statesMap_.rbegin()->second.imuReadingWindow.reset(
        new okvis::ImuMeasurementDeque(imuMeasCoverSecond));

    int covDim = covariance_.rows();
    covariance_.topLeftCorner(navAndImuParamsDim, navAndImuParamsDim) = Pkm1;
    covariance_.block(0, navAndImuParamsDim, navAndImuParamsDim,
                      covDim - navAndImuParamsDim) =
        F_tot * covariance_.block(0, navAndImuParamsDim, navAndImuParamsDim,
                                  covDim - navAndImuParamsDim);
    covariance_
        .block(navAndImuParamsDim, 0, covDim - navAndImuParamsDim,
               navAndImuParamsDim)
        .noalias() = covariance_
                         .block(0, navAndImuParamsDim, navAndImuParamsDim,
                                covDim - navAndImuParamsDim)
                         .transpose();
  }

  // create a states object:
  States states(asKeyframe, multiFrame->id(), correctedStateTime);

  // check if id was used before
  OKVIS_ASSERT_TRUE_DBG(Exception,
                        statesMap_.find(states.id) == statesMap_.end(),
                        "pose ID" << states.id << " was used before!");

  // create global states
  std::shared_ptr<okvis::ceres::PoseParameterBlock> poseParameterBlock(
      new okvis::ceres::PoseParameterBlock(T_WS, states.id,
                                           correctedStateTime));
  states.global.at(GlobalStates::T_WS).exists = true;
  states.global.at(GlobalStates::T_WS).id = states.id;

  states.positionVelocityLin.reset(new Eigen::Matrix<double, 6, 1>());
  (*states.positionVelocityLin) << T_WS.r(), speedAndBias.head<3>();
  auto imuMeasCover = inertialMeasForStates_.findWindow(correctedStateTime, half_window_);
  states.imuReadingWindow.reset(new okvis::ImuMeasurementDeque(imuMeasCover));
  if (statesMap_.empty()) {
    referencePoseId_ = states.id;  // set this as reference pose
  }
  mapPtr_->addParameterBlock(poseParameterBlock, okvis::ceres::Map::Pose6dSimple);
  // add to buffer
  statesMap_.insert(std::pair<uint64_t, States>(states.id, states));
  multiFramePtrMap_.insert(
      std::pair<uint64_t, okvis::MultiFramePtr>(states.id, multiFrame));

  OKVIS_ASSERT_EQ_DBG(Exception, imuParametersVec_.size(), 1,
                      "Only one IMU is supported.");
  // initialize new sensor states
  // cameras:
  for (size_t i = 0; i < cameraNoiseParametersVec_.size(); ++i) {
    okvis::EstimatorBase::SpecificSensorStatesContainer cameraInfos(5);
    cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::T_XCi).exists = true;
    cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).exists = true;
    cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::Distortion).exists = true;
    cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::TD).exists = true;
    cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::TR).exists = true;
    // Use the same block for those parameters that are assumed constant and updated in the filter.
    if (statesMap_.size() > 1) {
      std::map<uint64_t, States>::const_reverse_iterator lastElementIterator =
          statesMap_.rbegin();
      lastElementIterator++;
      usePreviousCameraParamBlocks(lastElementIterator, i, &cameraInfos);
    } else {
      initializeCameraParamBlocks(correctedStateTime, i, &cameraInfos);
    }
    // update the info in both copies of states
    statesMap_.rbegin()
        ->second.sensors.at(SensorStates::Camera)
        .push_back(cameraInfos);
    states.sensors.at(SensorStates::Camera).push_back(cameraInfos);
  }

  // IMU states are automatically propagated.
  for (size_t i = 0; i < imuParametersVec_.size(); ++i) {
    okvis::EstimatorBase::SpecificSensorStatesContainer imuInfo(4);
    imuInfo.at(ImuSensorStates::SpeedAndBias).exists = true;

    uint64_t id = okvis::IdProvider::instance().newId();
    std::shared_ptr<okvis::ceres::SpeedAndBiasParameterBlock>
        speedAndBiasParameterBlock(new okvis::ceres::SpeedAndBiasParameterBlock(
            speedAndBias, id, correctedStateTime));

    mapPtr_->addParameterBlock(speedAndBiasParameterBlock);
    imuInfo.at(ImuSensorStates::SpeedAndBias).id = id;

    addImuAugmentedStates(i, &imuInfo);

    statesMap_.rbegin()
        ->second.sensors.at(SensorStates::Imu)
        .push_back(imuInfo);
    states.sensors.at(SensorStates::Imu).push_back(imuInfo);
  }

  // depending on whether or not this is the very beginning, we will construct
  // covariance
  if (statesMap_.size() == 1) {
    uint64_t id = okvis::IdProvider::instance().newId();
    std::shared_ptr<okvis::ceres::NormalVectorParameterBlock>
        gDirectionParamBlock(new okvis::ceres::NormalVectorParameterBlock(
            imuParametersVec_.at(0)->gravityDirection(), id));
    mapPtr_->addParameterBlock(gDirectionParamBlock,
                               okvis::ceres::Map::Parameterization::Trivial);
    gDirectionParamBlock->setLocalParameterizationPtr(&normalVectorParameterization_);
    statesMap_.rbegin()->second.global.at(GlobalStates::GravityDirection).id =
        id;
    statesMap_.rbegin()
        ->second.global.at(GlobalStates::GravityDirection)
        .exists = true;
    if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
      mapPtr_->setParameterBlockVariable(id);
    } else {
      mapPtr_->setParameterBlockConstant(id);
    }
    initCovariance();
  } else {
    std::map<uint64_t, States>::const_reverse_iterator lastElementIterator =
        statesMap_.rbegin();
    lastElementIterator++;
    statesMap_.rbegin()->second.global.at(GlobalStates::GravityDirection).id =
        lastElementIterator->second.global.at(GlobalStates::GravityDirection)
            .id;
    statesMap_.rbegin()
        ->second.global.at(GlobalStates::GravityDirection)
        .exists = true;
  }

  addCovForClonedStates();
  if (initStatus_ != okvis::EstimatorBase::InitializationStatus::RunningNonlinEst) {
    // add factors to the optimization-based estimator which may be used for initialization later on.
    Estimator::addPriorAndRelativeTerms(imuMeasurements);
  }
  return true;
}

void HybridFilter::initCovariance() {
  int covDim = startIndexOfClonedStates();
  Eigen::Matrix<double, 6, 6> covPQ =
      Eigen::Matrix<double, 6, 6>::Zero();  // [\delta p_B^G, \delta \theta]

  covPQ.topLeftCorner<3, 3>() = initialNavState_.sigma_p_WS.cwiseAbs2().asDiagonal();
  covPQ.bottomRightCorner<3, 3>() = initialNavState_.sigma_q_WS.cwiseAbs2().asDiagonal();

  Eigen::Matrix<double, 9, 9> covSB =
      Eigen::Matrix<double, 9, 9>::Zero();  // $v_B^G, b_g, b_a$

  for (size_t i = 0; i < imuParametersVec_.size(); ++i) {
    // get these from parameter file
    const double sigma_bg = imuParametersVec_.at(0)->sigma_bg;
    const double sigma_ba = imuParametersVec_.at(0)->sigma_ba;
    const double gyrBiasVariance = sigma_bg * sigma_bg,
                 accBiasVariance = sigma_ba * sigma_ba;

    covSB.topLeftCorner<3, 3>() = initialNavState_.sigma_v_WS.cwiseAbs2().asDiagonal();
    covSB.block<3, 3>(3, 3) = Eigen::Matrix3d::Identity() * gyrBiasVariance;
    covSB.bottomRightCorner<3, 3>() =
        Eigen::Matrix3d::Identity() * accBiasVariance;
  }

  okvis::EstimatorBase::SpecificSensorStatesContainer& imuInfo =
      statesMap_.rbegin()->second.sensors.at(SensorStates::Imu).at(0u);

  covariance_ = Eigen::MatrixXd::Zero(covDim, covDim);
  covariance_.topLeftCorner<6, 6>() = covPQ;
  covariance_.block<9, 9>(6, 6) = covSB;
  imuInfo.at(ImuSensorStates::SpeedAndBias).startIndexInCov = 6u;
  int imuModelId = imuRig_.getModelId(0);

  switch (imuModelId) {
    case Imu_BG_BA_TG_TS_TA::kModelId: {
      Eigen::Matrix<double, 27, 27> covTGTSTA =
          Eigen::Matrix<double, 27, 27>::Zero();
      const double sigma_Mg_element = imuParametersVec_.at(0)->sigma_Mg_element;
      const double sigma_Ts_element = imuParametersVec_.at(0)->sigma_Ts_element;
      const double sigma_Ma_element = imuParametersVec_.at(0)->sigma_Ma_element;
      covTGTSTA.topLeftCorner<9, 9>() =
          Eigen::Matrix<double, 9, 9>::Identity() * std::pow(sigma_Mg_element, 2);
      covTGTSTA.block<9, 9>(9, 9) =
          Eigen::Matrix<double, 9, 9>::Identity() * std::pow(sigma_Ts_element, 2);
      covTGTSTA.block<9, 9>(18, 18) =
          Eigen::Matrix<double, 9, 9>::Identity() * std::pow(sigma_Ma_element, 2);
      covariance_.block<27, 27>(15, 15) = covTGTSTA;
      imuInfo.at(ImuSensorStates::TG).startIndexInCov = 15u;
      imuInfo.at(ImuSensorStates::TS).startIndexInCov = 24u;
      imuInfo.at(ImuSensorStates::TA).startIndexInCov = 33u;
    } break;
    case Imu_BG_BA::kModelId:
      imuInfo.at(ImuSensorStates::TG).startIndexInCov = 15u;
      imuInfo.at(ImuSensorStates::TS).startIndexInCov = 15u;
      imuInfo.at(ImuSensorStates::TA).startIndexInCov = 15u;
      break;
    default:
      LOG(WARNING) << "Not implemented IMU model " << imuModelId;
      break;
  }

  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    int gWStartIndex = navStateAndImuParamsMinimalDim();
    statesMap_.rbegin()
        ->second.global.at(GlobalStates::GravityDirection)
        .startIndexInCov = gWStartIndex;
    covariance_.block<2, 2>(gWStartIndex, gWStartIndex) =
        imuParametersVec_.at(0)->sigma_gravity_direction *
        imuParametersVec_.at(0)->sigma_gravity_direction *
        Eigen::Matrix2d::Identity();
  }

  for (size_t j = 0u; j < cameraRig_.numCameras(); ++j) {
    initCameraParamCovariance(j);
  }
}

void HybridFilter::initCameraParamCovariance(int camIdx) {
  // camera sensor states
  int camParamIndex = startIndexOfCameraParams(camIdx);
  int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDim(camIdx);
  int minProjectionIntrinsicDim = cameraRig_.getMinimalProjectionIntrinsicDim(camIdx);
  int distortionDim = cameraRig_.getDistortionDim(camIdx);

  Eigen::MatrixXd covExtrinsic;
  Eigen::MatrixXd covProjIntrinsics;
  Eigen::MatrixXd covDistortion;
  Eigen::Matrix2d covTDTR;

  okvis::EstimatorBase::SpecificSensorStatesContainer& cameraInfos =
      statesMap_.rbegin()->second.sensors.at(SensorStates::Camera).at(camIdx);

  cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::T_XCi).startIndexInCov = camParamIndex;
  if (!cameraNoiseParametersVec_.at(camIdx).isExtrinsicsFixed()) {
    covExtrinsic =
        ExtrinsicRepInitCov(cameraRig_.getExtrinsicRepId(camIdx),
                              cameraNoiseParametersVec_.at(camIdx)
                                  .sigma_absolute_translation,
                              cameraNoiseParametersVec_.at(camIdx)
                                  .sigma_absolute_orientation);
    covariance_.block(camParamIndex, camParamIndex, minExtrinsicDim,
                      minExtrinsicDim) = covExtrinsic;
    camParamIndex += minExtrinsicDim;
  }
  cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).startIndexInCov = camParamIndex;
  if (!cameraNoiseParametersVec_.at(camIdx).isIntrinsicsFixed()) {
    covProjIntrinsics = ProjectionIntrinsicRepGetInitCov(
        cameraRig_.getProjectionIntrinsicRepId(camIdx),
        cameraNoiseParametersVec_.at(camIdx).sigma_focal_length,
        cameraNoiseParametersVec_.at(camIdx).sigma_principal_point);

    covDistortion = Eigen::MatrixXd::Identity(distortionDim, distortionDim);
    for (int jack = 0; jack < distortionDim; ++jack)
      covDistortion(jack, jack) *= std::pow(
          cameraNoiseParametersVec_.at(camIdx).sigma_distortion[jack],
          2);

    covariance_.block(camParamIndex, camParamIndex, minProjectionIntrinsicDim,
                      minProjectionIntrinsicDim) = covProjIntrinsics;
    camParamIndex += minProjectionIntrinsicDim;
    cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::Distortion).startIndexInCov = camParamIndex;
    covariance_.block(camParamIndex, camParamIndex, distortionDim,
                      distortionDim) = covDistortion;
    camParamIndex += distortionDim;
  } else {
    cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::Distortion).startIndexInCov = camParamIndex;
  }
  cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::TD).startIndexInCov = camParamIndex;
  cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::TR).startIndexInCov = camParamIndex + 1;
  covTDTR = Eigen::Matrix2d::Identity();
  covTDTR(0, 0) *=
      std::pow(cameraNoiseParametersVec_.at(camIdx).sigma_td, 2);
  covTDTR(1, 1) *=
      std::pow(cameraNoiseParametersVec_.at(camIdx).sigma_tr, 2);
  covariance_.block<2, 2>(camParamIndex, camParamIndex) = covTDTR;
}

void HybridFilter::addCovForClonedStates() {
  // augment states in the propagated covariance matrix
  int oldCovDim = covariance_.rows();
  const size_t numPointStates = 3 * orderedLandmarks_.size();
  const size_t numOldNavImuCamPoseStates = oldCovDim - numPointStates;
  statesMap_.rbegin()->second.global.at(GlobalStates::T_WS).startIndexInCov =
      numOldNavImuCamPoseStates;

  size_t covDimAugmented = oldCovDim + 9;  //$\delta p,\delta \alpha,\delta v$
  Eigen::MatrixXd covarianceAugmented(covDimAugmented, covDimAugmented);
  covarianceAugmented.topLeftCorner(numOldNavImuCamPoseStates,
                                    numOldNavImuCamPoseStates) =
      covariance_.topLeftCorner(numOldNavImuCamPoseStates,
                                numOldNavImuCamPoseStates);

  covarianceAugmented.block(0, numOldNavImuCamPoseStates,
                            numOldNavImuCamPoseStates, 9) =
      covariance_.topLeftCorner(numOldNavImuCamPoseStates, 9);

  if (numPointStates > 0) {
    covarianceAugmented.topRightCorner(numOldNavImuCamPoseStates,
                                       numPointStates) =
        covariance_.topRightCorner(numOldNavImuCamPoseStates, numPointStates);

    covarianceAugmented.bottomLeftCorner(numPointStates,
                                         numOldNavImuCamPoseStates) =
        covariance_.bottomLeftCorner(numPointStates, numOldNavImuCamPoseStates);

    covarianceAugmented.block(numOldNavImuCamPoseStates + 9,
                              numOldNavImuCamPoseStates, numPointStates, 9) =
        covariance_.bottomLeftCorner(numPointStates, 9);

    covarianceAugmented.bottomRightCorner(numPointStates, numPointStates) =
        covariance_.bottomRightCorner(numPointStates, numPointStates);
  }

  covarianceAugmented.block(numOldNavImuCamPoseStates, 0, 9, covDimAugmented) =
      covarianceAugmented.topLeftCorner(9, covDimAugmented);

  covariance_ = covarianceAugmented;
}

int HybridFilter::marginalizeRedundantFrames(size_t numKeyframes, size_t numImuFrames) {
  if (statesMap_.size() < numKeyframes + numImuFrames) {
    return 0;
  }
  std::vector<uint64_t> toRemoveStateIds;
  EstimationHelper::findRedundantNavStates(statesMap_, &toRemoveStateIds, numImuFrames, minCulledFrames_);

  size_t numMsckfLandmarks = 0u;
  const size_t gravityDimInCov = imuParametersVec_.at(0)->isGravityDirectionVariable() ? 2u: 0u;
  int featureVariableDim = gravityDimInCov + minimalDimOfAllCameraParams() +
      kClonedStateMinimalDim * (statesMap_.size() - 1);
  int navAndImuParamsDim = navStateAndImuParamsMinimalDim();
  const Eigen::MatrixXd featureVariableCov =
      covariance_.block(navAndImuParamsDim, navAndImuParamsDim,
                        featureVariableDim, featureVariableDim);
  int dimH_o[2] = {0, featureVariableDim};
  // containers of Jacobians of measurements
  Eigen::AlignedVector<Eigen::Matrix<double, -1, 1>> vr_o;
  Eigen::AlignedVector<Eigen::MatrixXd> vH_o;
  Eigen::AlignedVector<Eigen::MatrixXd> vR_o;

  // for each map point in the landmarksMap_,
  // see if the landmark is observed in the redundant frames
  for (okvis::PointMap::iterator it = landmarksMap_.begin();
       it != landmarksMap_.end(); ++it) {
    if (!it->second.goodForMarginalization(minCulledFrames_)) {
      continue;
    }

    std::vector<uint64_t> involved_cam_state_ids;
    auto obsMap = it->second.observations;
    auto obsSearchStart = obsMap.begin();
    for (auto stateId : toRemoveStateIds) {
      auto obsIter = std::find_if(obsSearchStart, obsMap.end(),
                                  okvis::IsObservedInNFrame(stateId));
      if (obsIter != obsMap.end()) {
        involved_cam_state_ids.emplace_back(stateId);
        obsSearchStart = obsIter;
        ++obsSearchStart;
      }
    }
    if (involved_cam_state_ids.size() < minCulledFrames_) {
      continue;
    }

    swift_vio::PointLandmark landmark(okvis::IdProvider::instance().newId(),
                                      pointLandmarkOptions_.landmarkModelId,
                                      landmarkParamizationPtr_.get());
    Eigen::MatrixXd H_oi;                           //(nObsDim, dimH_o[1])
    Eigen::Matrix<double, Eigen::Dynamic, 1> r_oi;  //(nObsDim, 1)
    Eigen::MatrixXd R_oi;                           //(nObsDim, nObsDim)
    std::shared_ptr<swift_vio::PointSharedData> pointSharedData(new swift_vio::PointSharedData());
    FeatureJacobianStatus status =
        featureJacobian(it->second, &landmark, pointSharedData.get(), H_oi, r_oi, R_oi, nullptr, &involved_cam_state_ids);
    if (!status.successful) {
      // Do we use epipolar constraints for the marginalized feature
      // observations when they do not exhibit enough disparity? It is probably
      // a overkill.
      continue;
    }

    if (!FilterHelper::gatingTest(H_oi, r_oi, R_oi, featureVariableCov, estimatorOptions_.useMahalanobisGating)) {
      continue;
    }

    vr_o.push_back(r_oi);
    vR_o.push_back(R_oi);
    vH_o.push_back(H_oi);
    dimH_o[0] += r_oi.rows();
    ++numMsckfLandmarks;
  }

  if (numMsckfLandmarks > 0u) {
    Eigen::MatrixXd H_o =
        Eigen::MatrixXd::Zero(dimH_o[0], featureVariableDim);
    Eigen::Matrix<double, -1, 1> r_o(dimH_o[0], 1);
    Eigen::MatrixXd R_o = Eigen::MatrixXd::Zero(dimH_o[0], dimH_o[0]);
    FilterHelper::stackJacobianAndResidual(vH_o, vr_o, vR_o, &H_o, &r_o, &R_o);
    Eigen::MatrixXd T_H, R_q;
    Eigen::Matrix<double, Eigen::Dynamic, 1> r_q;
    FilterHelper::shrinkResidual(H_o, r_o, R_o, &T_H, &r_q, &R_q);

    DefaultEkfUpdater updater(covariance_, navAndImuParamsDim, featureVariableDim);
    computeKalmanGainTimer.start();
    Eigen::Matrix<double, Eigen::Dynamic, 1> deltaX =
        updater.computeCorrection(T_H, r_q, R_q);
    computeKalmanGainTimer.stop();
    updateStates(deltaX);

    updateCovarianceTimer.start();
    updater.updateCovariance(&covariance_);
    updateCovarianceTimer.stop();
  }

  // sanity check
  for (const auto &cam_id : toRemoveStateIds) {
    int stateOrder =
        std::distance(statesMap_.begin(), statesMap_.find(cam_id));
    OKVIS_ASSERT_EQ(Exception,
                    stateOrder * kClonedStateMinimalDim +
                        startIndexOfClonedStatesFast(),
                    statesMap_[cam_id].global.at(GlobalStates::T_WS).startIndexInCov,
                    "Inconsistent state order in covariance");
  }

  // remove observations in removed frames
  for (okvis::PointMap::iterator it = landmarksMap_.begin();
       it != landmarksMap_.end();) {
    okvis::MapPoint& mapPoint = it->second;
    std::map<okvis::KeypointIdentifier, uint64_t>::iterator obsIter =
        mapPoint.observations.begin();
    for (uint64_t stateId : toRemoveStateIds) {
      while (obsIter != mapPoint.observations.end() &&
             obsIter->first.frameId < stateId) {
        ++obsIter;
      }
      while (obsIter != mapPoint.observations.end() &&
             obsIter->first.frameId == stateId) {
        // loop in case that there are more than one observations in an NFrame for a landmark.
        // TODO(jhuai): Nullifying recorded landmark id in a multiframe increases coupling and
        // is unnecessary if the frontend checks whether the landmark exists in the backend
        // when adding a new observation to the landmark. This condition is probably satisfied.
        const okvis::KeypointIdentifier& kpi = obsIter->first;
        auto mfp = multiFramePtrMap_.find(kpi.frameId);
        mfp->second->setLandmarkId(kpi.cameraIndex, kpi.keypointIndex, 0);

        // Note that filters do not need remove residual blocks.
        obsIter = mapPoint.observations.erase(obsIter);
      }
    }
    if (mapPoint.observations.size() == 0u) {
      uint64_t landmarkId = it->first;
      mapPtr_->removeParameterBlock(landmarkId);
      if (hasLandmarkParameterBlock(landmarkId)) {
        decimateCovarianceForLandmarks({landmarkId});
      }
      it = landmarksMap_.erase(it);
    } else {
      ++it;
    }
  }

  changeAnchors(toRemoveStateIds);

  for (const auto &cam_id : toRemoveStateIds) {
    auto statesIter = statesMap_.find(cam_id);
    int stateOrder =
        std::distance(statesMap_.begin(), statesIter);
    int stateStartIdInCov =
        startIndexOfClonedStatesFast() + kClonedStateMinimalDim * stateOrder;
    int stateEndIdInCov = stateStartIdInCov + kClonedStateMinimalDim;

    FilterHelper::pruneSquareMatrix(stateStartIdInCov, stateEndIdInCov,
                                    &covariance_);
    removeState(cam_id);
  }
  updateCovarianceIndex();

  inertialMeasForStates_.pop_front(statesMap_.begin()->second.timestamp - half_window_);
  return toRemoveStateIds.size();
}

void HybridFilter::removeAnchorlessLandmarks(
    const std::vector<uint64_t> &sortedRemovedStateIds) {
  // a lazy approach to deal with landmarks that have lost their anchors is to
  // remove them.
  std::vector<uint64_t> toRemoveLmIds;
  toRemoveLmIds.reserve(10);
  for (auto landmark : orderedLandmarks_) {
    okvis::MapPoint &mapPoint = landmarksMap_.at(landmark.id());
    uint64_t newAnchorFrameId =
        mapPoint.shouldChangeAnchor(sortedRemovedStateIds);
    if (newAnchorFrameId) {
      // remove the landmark's observations.
      std::map<okvis::KeypointIdentifier, uint64_t> &observationList =
          mapPoint.observations;
      for (auto iter = observationList.begin(); iter != observationList.end();
           ++iter) {
        // Note that filters do not need remove residual blocks.

        // TODO(jhuai): Nullifying recorded landmark id in a multiframe increases coupling and
        // is unnecessary if the frontend checks whether the landmark exists in the backend
        // when adding a new observation to the landmark.
        const okvis::KeypointIdentifier &kpi = iter->first;
        auto mfp = multiFramePtrMap_.find(kpi.frameId);
        mfp->second->setLandmarkId(kpi.cameraIndex, kpi.keypointIndex, 0);
      }
      mapPtr_->removeParameterBlock(landmark.id());
      landmarksMap_.erase(landmark.id());
      toRemoveLmIds.push_back(landmark.id());
    }
  }

  // remove the covariance entries and state variables.
  decimateCovarianceForLandmarks(toRemoveLmIds);
}

// TODO(jhuai): Refactor common code shared with measurementJacobian().
void HybridFilter::changeAnchors(
    const std::vector<uint64_t> &sortedRemovedStateIds) {
  int covDim = covariance_.rows();
  const size_t numNavImuCamStates = startIndexOfClonedStatesFast();
  const size_t numNavImuCamPoseStates =
      numNavImuCamStates + 9 * statesMap_.size();
  Eigen::Matrix<double, 3, -1> reparamJacobian(3, covDim);
  Eigen::AlignedVector<Eigen::Matrix<double, 3, -1>>
      reparamJacobianList; // container of these reparameterizing Jacobians.
  reparamJacobianList.reserve(10);
  std::vector<size_t> vCovPtId; // id in covariance of point features to be
                                // reparameterized, 0 for the first landmark.
  vCovPtId.reserve(10);

  int mainExtrinsicRepId =
      cameraRig_.getExtrinsicRepId(kMainCameraIndex);
  okvis::kinematics::Transformation T_BC0 =
      cameraRig_.getCameraExtrinsic(kMainCameraIndex);

  for (auto landmark : orderedLandmarks_) {
    okvis::MapPoint &mapPoint = landmarksMap_.at(landmark.id());
    uint64_t newAnchorFrameId =
        mapPoint.shouldChangeAnchor(sortedRemovedStateIds);
    if (newAnchorFrameId) {
      // transform from the body frame at the anchor frame epoch to the world
      // frame.
      okvis::kinematics::Transformation T_WBa;
      get_T_WS(mapPoint.anchorStateId, T_WBa);
      okvis::kinematics::Transformation T_BCa;
      getCameraSensorExtrinsics(mapPoint.anchorCameraId, T_BCa);
      okvis::kinematics::Transformation T_WCa = T_WBa * T_BCa;

      // use the camera with the minimum index as the anchor camera.
      int newAnchorCameraId = -1;
      for (auto observationIter = mapPoint.observations.rbegin();
           observationIter != mapPoint.observations.rend(); ++observationIter) {
        if (observationIter->first.frameId == newAnchorFrameId) {
          newAnchorCameraId = observationIter->first.cameraIndex;
        } else {
          break;
        }
      }
      OKVIS_ASSERT_NE(Exception, newAnchorCameraId, -1,
                      "Anchor image not found!");
      okvis::kinematics::Transformation T_WBj;
      get_T_WS(newAnchorFrameId, T_WBj);
      okvis::kinematics::Transformation T_BCj;
      getCameraSensorExtrinsics(newAnchorCameraId, T_BCj);
      okvis::kinematics::Transformation T_WCj = T_WBj * T_BCj;

      uint64_t toFind = mapPoint.id;
      std::deque<PointLandmark>::iterator landmarkIter =
          std::find_if(orderedLandmarks_.begin(), orderedLandmarks_.end(),
              [toFind](const PointLandmark &x) {
                return x.id() == toFind;
              });
      OKVIS_ASSERT_TRUE(Exception, landmarkIter != orderedLandmarks_.end(),
                        "The tracked landmark is not in orderedLandmarks_ ");

      OKVIS_ASSERT_EQ(Exception, pointLandmarkOptions_.landmarkModelId,
                      swift_vio::InverseDepthParameterization::kModelId,
                      "Only inverse depth parameterization is supposed to be "
                      "reparameterized!");
      Eigen::Vector4d ab1rho = landmarkIter->estimate();
      Eigen::Vector4d rhoxpCj = T_WCj.inverse() * T_WCa * ab1rho;
      landmarkIter->setEstimate(rhoxpCj / rhoxpCj[2]);

      // compute Jacobians.
      Eigen::Vector4d hPointLin = landmarkIter->getLinearizationPoint();
      swift_vio::MultipleTransformPointJacobian mtpj;
      std::vector<int> exponentList{-1, -1, 1, 1};
      Eigen::AlignedVector<okvis::kinematics::Transformation> transformLinList;
      transformLinList.reserve(4);
      transformLinList.push_back(T_BCj);

      std::shared_ptr<const Eigen::Matrix<double, 6, 1>> positionVelocityPtr =
          statesMap_.at(mapPoint.anchorStateId).positionVelocityLin;
      std::shared_ptr<const Eigen::Matrix<double, 6, 1>>
          newAnchorPositionVelocityPtr =
              statesMap_.at(newAnchorFrameId).positionVelocityLin;
      transformLinList.emplace_back(newAnchorPositionVelocityPtr->head<3>(),
                                    T_WBj.q());
      transformLinList.emplace_back(positionVelocityPtr->head<3>(),
                                    T_WBa.q());

      // Empirically this hallucination improves pose NEES.
      okvis::kinematics::Transformation T_WBa_lin = transformLinList.back();
      hPointLin = (T_WBa_lin * T_BCa).inverse() * (T_WBa * T_BCa) * ab1rho;
      hPointLin = hPointLin / hPointLin[2];

      transformLinList.push_back(T_BCa);

      mtpj.initialize(transformLinList, exponentList, hPointLin);
      Eigen::Vector4d rhoxpCjLin = mtpj.evaluate();

      Eigen::Matrix<double, 3, 4> dnewParams_drhoxpCj;
      double inverseZ = 1.0 / rhoxpCjLin[2];
      double inverseZ2 = inverseZ * inverseZ;
      dnewParams_drhoxpCj << inverseZ, 0, -rhoxpCjLin[0] * inverseZ2, 0,
          0, inverseZ, -rhoxpCjLin[1] * inverseZ2, 0,
          0, 0, -rhoxpCjLin[3] * inverseZ2, inverseZ;

      size_t startRowC = statesMap_[newAnchorFrameId]
                             .global.at(GlobalStates::T_WS)
                             .startIndexInCov;
      size_t startRowA = statesMap_[mapPoint.anchorStateId]
                             .global.at(GlobalStates::T_WS)
                             .startIndexInCov;
      std::vector<size_t> camIndices{static_cast<size_t>(newAnchorCameraId),
                                     mapPoint.anchorCameraId};
      std::vector<size_t> mtpjExtrinsicIndices{0u, 3u};
      Eigen::AlignedVector<okvis::kinematics::Transformation> T_BC_list{T_BCj,
                                                                        T_BCa};
      std::vector<size_t> mtpjPoseIndices{1u, 2u};
      std::vector<size_t> startIndices{startRowC, startRowA};

      std::vector<std::pair<size_t, size_t>> startIndexToMinDim;
      Eigen::AlignedVector<Eigen::MatrixXd> dpoint_dX; // drhoxpCtj_dParameters
      mtpj.computeJacobians();
      for (size_t ja = 0; ja < camIndices.size(); ++ja) {
        // Extrinsic Jacobians.
        if (!cameraNoiseParametersVec_.at(camIndices[ja]).isExtrinsicsFixed()) {
          Eigen::Matrix<double, 4, 6> dpoint_dT_BC =
              mtpj.dp_dT(mtpjExtrinsicIndices[ja]);
          std::vector<size_t> involvedCameraIndices;
          Eigen::AlignedVector<Eigen::MatrixXd> dT_BC_dExtrinsics;
          int extrinsicRepId =
              cameraRig_.getExtrinsicRepId(camIndices[ja]);
          FilterJacobians::computeExtrinsicJacobians(T_BC_list[ja], T_BC0, extrinsicRepId,
                                    mainExtrinsicRepId, 
                                    camIndices[ja], kMainCameraIndex,
                                    &dT_BC_dExtrinsics,
                                    &involvedCameraIndices);
          size_t camParamIdx = 0u;
          for (auto idx : involvedCameraIndices) {
            size_t extrinsicStartIndex = startIndexOfCameraParamsFast(idx);
            size_t extrinsicDim = cameraRig_.getMinimalExtrinsicDim(idx);
            startIndexToMinDim.emplace_back(extrinsicStartIndex, extrinsicDim);
            dpoint_dX.emplace_back(dpoint_dT_BC *
                                   dT_BC_dExtrinsics[camParamIdx]);
            ++camParamIdx;
          }
        }

        // Jacobians relative to nav states
        Eigen::Matrix<double, 4, 6> dpoint_dT_WBt =
            mtpj.dp_dT(mtpjPoseIndices[ja]);
        startIndexToMinDim.emplace_back(startIndices[ja], 6u);
        dpoint_dX.emplace_back(dpoint_dT_WBt);
      }

      // Accumulate Jacobians relative to nav states and camera extrinsics.
      reparamJacobian.setZero();
      size_t iterIndex = 0u;
      for (auto &startAndLen : startIndexToMinDim) {
        reparamJacobian.block(0, startAndLen.first, 3, startAndLen.second) +=
            dnewParams_drhoxpCj.leftCols<3>() *
            dpoint_dX[iterIndex].topRows<3>();
        ++iterIndex;
      }

      // Jacobian relative to landmark parameters.
      size_t covPtId = std::distance(orderedLandmarks_.begin(), landmarkIter);
      vCovPtId.push_back(covPtId);

      Eigen::Matrix<double, 4, 3, Eigen::RowMajor> dhp_dparams;
      InverseDepthParameterization::plusJacobian(nullptr, dhp_dparams.data());

      reparamJacobian.block<3, 3>(0, numNavImuCamPoseStates + 3 * covPtId) =
          dnewParams_drhoxpCj * mtpj.dp_dpoint() * dhp_dparams;
      reparamJacobianList.push_back(reparamJacobian);

      mapPoint.anchorStateId = newAnchorFrameId;
      mapPoint.anchorCameraId = newAnchorCameraId;
    }
  }

  // update covariance for reparameterized landmarks.
  if (reparamJacobianList.size()) {
    int landmarkIndex = 0;
    Eigen::MatrixXd featureJacMat = Eigen::MatrixXd::Identity(
        covDim, covDim); // Jacobian of all the new states w.r.t the old states
    for (auto it = reparamJacobianList.begin(); it != reparamJacobianList.end();
         ++it, ++landmarkIndex) {
      featureJacMat.block(numNavImuCamPoseStates + vCovPtId[landmarkIndex] * 3,
                          0, 3, covDim) = reparamJacobianList[landmarkIndex];
    }
    covariance_ =
        (featureJacMat * covariance_).eval() * featureJacMat.transpose();
    VLOG(2) << "Reanchored " << reparamJacobianList.size() << " landmarks!";
  }
}

bool HybridFilter::applyMarginalizationStrategy(okvis::MapPointVector& removedLandmarks) {
  marginalizeRedundantFrames(estimatorOptions_.numKeyframes,
                             estimatorOptions_.numImuFrames);

  // remove features no longer tracked which can be in or out of the state vector.
  std::vector<uint64_t> toRemoveLmIds;
  toRemoveLmIds.reserve(10);
  for (okvis::PointMap::iterator pit = landmarksMap_.begin();
       pit != landmarksMap_.end();) {
    bool lmkInState = pit->second.inState();
    if (pit->second.shouldRemove(pointLandmarkOptions_.maxHibernationFrames)) {
      ++mTrackLengthAccumulator[pit->second.observations.size()];
      std::map<okvis::KeypointIdentifier, uint64_t> &observationList =
          pit->second.observations;
      for (auto iter = observationList.begin(); iter != observationList.end();
           ++iter) {
        // Note that filters do not need remove residual blocks.

        // TODO(jhuai): Nullifying recorded landmark id in a multiframe increases coupling and
        // is unnecessary if the frontend checks whether the landmark exists in the backend
        // when adding a new observation to the landmark. This condition is probably satisfied.
        const okvis::KeypointIdentifier &kpi = iter->first;
        auto mfp = multiFramePtrMap_.find(kpi.frameId);
        mfp->second->setLandmarkId(kpi.cameraIndex, kpi.keypointIndex, 0);
      }

      if (lmkInState) {
        toRemoveLmIds.push_back(pit->first);
      }

      mapPtr_->removeParameterBlock(pit->first);
      removedLandmarks.push_back(pit->second);
      pit = landmarksMap_.erase(pit);
    } else {
      ++pit;
    }
  }

  decimateCovarianceForLandmarks(toRemoveLmIds);
  return true;
}

bool HybridFilter::removeLandmarkParameterBlock(uint64_t landmarkId) {
  auto idPos = std::find_if(
      orderedLandmarks_.begin(), orderedLandmarks_.end(),
      [landmarkId](const PointLandmark &x) {
        return x.id() == landmarkId;
      });
  bool miss = (idPos == orderedLandmarks_.end());
  if (miss) {
    return false;
  } else {
    orderedLandmarks_.erase(idPos);
    return true;
  }
}

bool HybridFilter::hasLandmarkParameterBlock(uint64_t landmarkId) const {
  auto idPos = std::find_if(
      orderedLandmarks_.begin(), orderedLandmarks_.end(),
      [landmarkId](const PointLandmark &x) {
        return x.id() == landmarkId;
      });
  return idPos != orderedLandmarks_.end();
}

void HybridFilter::decimateCovarianceForLandmarks(const std::vector<uint64_t>& toRemoveLmIds) {
  // decimate covariance for landmarks to be removed from state.
  if (toRemoveLmIds.size() == 0u)
    return;
  const size_t numNavImuCamStates = startIndexOfClonedStatesFast();
  const size_t numNavImuCamPoseStates = numNavImuCamStates + 9 * statesMap_.size();

  std::vector<size_t> toRemoveIndices;  // start indices of removed columns,
                                        // each interval of size 3
  toRemoveIndices.reserve(toRemoveLmIds.size());
  int covDim = covariance_.rows();
  for (auto it = toRemoveLmIds.begin(), itEnd = toRemoveLmIds.end();
       it != itEnd; ++it) {
    uint64_t toFind = *it;
    auto idPos = std::find_if(
        orderedLandmarks_.begin(), orderedLandmarks_.end(),
        [toFind](const PointLandmark &x) {
          return x.id() == toFind;
        });
    OKVIS_ASSERT_TRUE(Exception, idPos != orderedLandmarks_.end(),
                      "The landmark in state is not in orderedLandmarks_!");

    int startIndex = numNavImuCamPoseStates + 3 * std::distance(orderedLandmarks_.begin(), idPos);
    toRemoveIndices.push_back(startIndex);
  }
  std::sort(toRemoveIndices.begin(), toRemoveIndices.end());
  std::vector<std::pair<size_t, size_t>> vRowStartInterval;
  vRowStartInterval.reserve(toRemoveLmIds.size() + 1);
  size_t startKeptRow = 0;  // start index of the kept rows.
  for (auto it = toRemoveIndices.begin(), itEnd = toRemoveIndices.end();
       it != itEnd; ++it) {
    vRowStartInterval.push_back(
        std::make_pair(startKeptRow, *it - startKeptRow));
    startKeptRow = *it + 3;
  }
  if (startKeptRow < (size_t)covDim) {
    vRowStartInterval.push_back(
        std::make_pair(startKeptRow, (size_t)covDim - startKeptRow));
  }
  covariance_ =
      vio::extractBlocks(covariance_, vRowStartInterval, vRowStartInterval);

  for (auto it = toRemoveLmIds.begin(), itEnd = toRemoveLmIds.end();
       it != itEnd; ++it) {
    removeLandmarkParameterBlock(*it);
  }
}

void HybridFilter::updateImuRig() {
  Eigen::VectorXd extraParams;
  getImuAugmentedStatesEstimate(statesMap_.rbegin()->first, 0u, &extraParams);
  imuRig_.setImuAugmentedParams(0, extraParams);
}

void HybridFilter::updateCovarianceIndex() {
  size_t nCovIndex = startIndexOfClonedStatesFast();
  for (std::map<uint64_t, States, std::less<uint64_t>,
                Eigen::aligned_allocator<std::pair<const uint64_t, States>>>::
           iterator iter = statesMap_.begin();
       iter != statesMap_.end(); ++iter) {
    iter->second.global.at(GlobalStates::T_WS).startIndexInCov = nCovIndex;
    nCovIndex += kClonedStateMinimalDim;
  }
}

void HybridFilter::updateSensorRigs() {
  size_t numCameras = cameraRig_.numCameras();
  const uint64_t currFrameId = currentFrameId();
  okvis::kinematics::Transformation T_BC0;
  getCameraSensorStates(currFrameId, kMainCameraIndex, T_BC0);

  for (size_t camIdx = 0u; camIdx < numCameras; ++camIdx) {
    int extrinsicRepId = cameraRig_.getExtrinsicRepId(camIdx);
    okvis::kinematics::Transformation T_XCi;
    switch (extrinsicRepId) {
      case Extrinsic_p_CB::kModelId:
      case Extrinsic_p_BC_q_BC::kModelId:
        getCameraSensorStates(currFrameId, camIdx, T_XCi);
        cameraRig_.setCameraExtrinsic(camIdx, T_XCi);
        break;
      case Extrinsic_p_C0C_q_C0C::kModelId:
        getCameraSensorStates(currFrameId, camIdx, T_XCi);
        cameraRig_.setCameraExtrinsic(camIdx, T_BC0 * T_XCi);
        break;
    }

    Eigen::Matrix<double, Eigen::Dynamic, 1> projectionIntrinsic;
    getSensorStateEstimateAs<okvis::ceres::EuclideanParamBlock>(
        currFrameId, camIdx, SensorStates::Camera,
        okvis::EstimatorBase::CameraSensorStates::Intrinsics, projectionIntrinsic);

    Eigen::Matrix<double, Eigen::Dynamic, 1> distortionCoeffs;
    getSensorStateEstimateAs<okvis::ceres::EuclideanParamBlock>(
        currFrameId, camIdx, SensorStates::Camera,
        okvis::EstimatorBase::CameraSensorStates::Distortion, distortionCoeffs);
    cameraRig_.setCameraIntrinsics(camIdx, projectionIntrinsic,
                                    distortionCoeffs);

    double tdEstimate;
    getSensorStateEstimateAs<okvis::ceres::CameraTimeParamBlock>(
        currFrameId, camIdx, SensorStates::Camera, okvis::EstimatorBase::CameraSensorStates::TD,
        tdEstimate);
    cameraRig_.setImageDelay(camIdx, tdEstimate);

    double trEstimate;
    getSensorStateEstimateAs<okvis::ceres::CameraTimeParamBlock>(
        currFrameId, camIdx, SensorStates::Camera, okvis::EstimatorBase::CameraSensorStates::TR,
        trEstimate);
    cameraRig_.setReadoutTime(camIdx, trEstimate);
  } // every camera.

  updateImuRig();
}


void HybridFilter::updateImuAugmentedStates(
    const States& currentState, const Eigen::VectorXd deltaAugmentedParams) {
  const int imuIdx = 0;
  int imuModelId = imuRig_.getModelId(imuIdx);
  switch (imuModelId) {
    case Imu_BG_BA::kModelId:
      return;
    case Imu_BG_BA_TG_TS_TA::kModelId: {
      uint64_t TGId = currentState.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TG)
                          .id;
      std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tgParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::ShapeMatrixParamBlock>(
              mapPtr_->parameterBlockPtr(TGId));
      Eigen::Matrix<double, 9, 1> sm = tgParamBlockPtr->estimate();
      tgParamBlockPtr->setEstimate(sm + deltaAugmentedParams.head<9>());

      uint64_t TSId = currentState.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TS)
                          .id;
      std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tsParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::ShapeMatrixParamBlock>(
              mapPtr_->parameterBlockPtr(TSId));
      sm = tsParamBlockPtr->estimate();
      tsParamBlockPtr->setEstimate(sm + deltaAugmentedParams.segment<9>(9));

      uint64_t TAId = currentState.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TA)
                          .id;
      std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> taParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::ShapeMatrixParamBlock>(
              mapPtr_->parameterBlockPtr(TAId));
      sm = taParamBlockPtr->estimate();
      taParamBlockPtr->setEstimate(sm + deltaAugmentedParams.segment<9>(18));
    } break;
    default:
      LOG(WARNING) << "UpdateState for IMU model " << imuModelId
                   << " not implemented!";
      break;
  }
}

void HybridFilter::cloneImuAugmentedStates(
    const States &currentState,
    StatePointerAndEstimateList *currentStates) const {
  const int imuIdx = 0;
  int imuModelId = imuRig_.getModelId(imuIdx);
  switch (imuModelId) {
  case Imu_BG_BA::kModelId:
    break;
  case Imu_BG_BA_TG_TS_TA::kModelId: {
    uint64_t TGId = currentState.sensors.at(SensorStates::Imu)
                        .at(imuIdx)
                        .at(ImuSensorStates::TG)
                        .id;
    std::shared_ptr<const okvis::ceres::ShapeMatrixParamBlock> tgParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::ShapeMatrixParamBlock>(
            mapPtr_->parameterBlockPtr(TGId));
    currentStates->emplace_back(tgParamBlockPtr, tgParamBlockPtr->estimate());
    uint64_t TSId = currentState.sensors.at(SensorStates::Imu)
                        .at(imuIdx)
                        .at(ImuSensorStates::TS)
                        .id;
    std::shared_ptr<const okvis::ceres::ShapeMatrixParamBlock> tsParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::ShapeMatrixParamBlock>(
            mapPtr_->parameterBlockPtr(TSId));
    currentStates->emplace_back(tsParamBlockPtr, tsParamBlockPtr->estimate());
    uint64_t TAId = currentState.sensors.at(SensorStates::Imu)
                        .at(imuIdx)
                        .at(ImuSensorStates::TA)
                        .id;
    std::shared_ptr<const okvis::ceres::ShapeMatrixParamBlock> taParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::ShapeMatrixParamBlock>(
            mapPtr_->parameterBlockPtr(TAId));
    currentStates->emplace_back(taParamBlockPtr, taParamBlockPtr->estimate());
    break;
  }
  default:
    OKVIS_ASSERT_TRUE(Exception, 0,
                      "boxminus not implemented for IMU model " << imuModelId);
    break;
  }
}

void HybridFilter::updateCameraSensorStates(const States& currentState,
                                            const Eigen::VectorXd& deltaX) {
  size_t camParamIndex = startIndexOfCameraParamsFast(0u);
  const int numCameras = cameraRig_.numCameras();
  for (int camIdx = 0; camIdx < numCameras; ++camIdx) {
    // It has been shown that estimating the extrinsic parameter T_ClCr performs
    // better than estimating T_SCr. see eq(5) in A comparative analysis of
    // tightly-coupled monocular, binocular, and stereo VINS.
    // Therefore, we may save T_C0Ci in place of T_SCi.
    if (!cameraNoiseParametersVec_.at(camIdx).isExtrinsicsFixed()) {
      uint64_t extrinsicId = currentState.sensors.at(SensorStates::Camera)
                                 .at(camIdx)
                                 .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
                                 .id;
      std::shared_ptr<okvis::ceres::PoseParameterBlock> extrinsicParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
              mapPtr_->parameterBlockPtr(extrinsicId));

      okvis::kinematics::Transformation T_XC = extrinsicParamBlockPtr->estimate();
      int extrinsicRepId = cameraRig_.getExtrinsicRepId(camIdx);
      int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDim(camIdx);
//      Eigen::Vector3d t_XC;
//      Eigen::Quaterniond q_XC;
//      ExtrinsicRepUpdateState(extrinsicRepId, T_XC.r(), T_XC.q(),
//                                deltaX.segment(camParamIndex, minExtrinsicDim),
//                                &t_XC, &q_XC);

      ExtrinsicRepOplus(extrinsicRepId, deltaX.data() + camParamIndex, &T_XC);

      extrinsicParamBlockPtr->setEstimate(T_XC);
      camParamIndex += minExtrinsicDim;
    }

    if (!cameraNoiseParametersVec_.at(camIdx).isIntrinsicsFixed()) {
      const int minProjectionIntrinsicDim =
          cameraRig_.getMinimalProjectionIntrinsicDim(camIdx);
      uint64_t intrinsicId = currentState.sensors.at(SensorStates::Camera)
                                 .at(camIdx)
                                 .at(okvis::EstimatorBase::CameraSensorStates::Intrinsics)
                                 .id;
      std::shared_ptr<okvis::ceres::EuclideanParamBlock> intrinsicParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::EuclideanParamBlock>(
              mapPtr_->parameterBlockPtr(intrinsicId));
      Eigen::VectorXd cameraIntrinsics =
          intrinsicParamBlockPtr->estimate() +
          deltaX.segment(camParamIndex, minProjectionIntrinsicDim);
      intrinsicParamBlockPtr->setEstimate(cameraIntrinsics);
      camParamIndex += minProjectionIntrinsicDim;

      const int nDistortionCoeffDim = cameraRig_.getDistortionDim(camIdx);
      uint64_t distortionId = currentState.sensors.at(SensorStates::Camera)
                                  .at(camIdx)
                                  .at(okvis::EstimatorBase::CameraSensorStates::Distortion)
                                  .id;
      std::shared_ptr<okvis::ceres::EuclideanParamBlock> distortionParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::EuclideanParamBlock>(
              mapPtr_->parameterBlockPtr(distortionId));
      Eigen::VectorXd cameraDistortion =
          distortionParamBlockPtr->estimate() +
          deltaX.segment(camParamIndex, nDistortionCoeffDim);
      distortionParamBlockPtr->setEstimate(cameraDistortion);
      camParamIndex += nDistortionCoeffDim;
    }

    uint64_t tdId = currentState.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TD)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> tdParamBlockPtr =
        mapPtr_->parameterBlockPtr(tdId);
    tdParamBlockPtr->parameters()[0] += deltaX(camParamIndex);
    camParamIndex += 1;

    uint64_t trId = currentState.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TR)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> trParamBlockPtr =
        mapPtr_->parameterBlockPtr(trId);
    trParamBlockPtr->parameters()[0] += deltaX[camParamIndex];
    camParamIndex += 1;
  }
}

void HybridFilter::cloneCameraParameterStates(
    const States& currentState, StatePointerAndEstimateList* currentStates,
    size_t camIdx) const {
  if (!cameraNoiseParametersVec_.at(camIdx).isExtrinsicsFixed()) {
    uint64_t extrinsicId = currentState.sensors.at(SensorStates::Camera)
                               .at(camIdx)
                               .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
                               .id;
    std::shared_ptr<const okvis::ceres::ParameterBlock> extrinsicBlockPtr =
            mapPtr_->parameterBlockPtr(extrinsicId);
    Eigen::Map<const Eigen::Matrix<double, 7, 1>> T_XC(
        extrinsicBlockPtr->parameters());
    currentStates->emplace_back(extrinsicBlockPtr, T_XC);
  }

  if (!cameraNoiseParametersVec_.at(camIdx).isIntrinsicsFixed()) {
    uint64_t intrinsicId = currentState.sensors.at(SensorStates::Camera)
                               .at(camIdx)
                               .at(okvis::EstimatorBase::CameraSensorStates::Intrinsics)
                               .id;
    std::shared_ptr<const okvis::ceres::EuclideanParamBlock> intrinsicParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::EuclideanParamBlock>(
            mapPtr_->parameterBlockPtr(intrinsicId));
    currentStates->emplace_back(intrinsicParamBlockPtr, intrinsicParamBlockPtr->estimate());

    uint64_t distortionId = currentState.sensors.at(SensorStates::Camera)
                                .at(camIdx)
                                .at(okvis::EstimatorBase::CameraSensorStates::Distortion)
                                .id;
    std::shared_ptr<const okvis::ceres::EuclideanParamBlock> distortionParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::EuclideanParamBlock>(
            mapPtr_->parameterBlockPtr(distortionId));
    currentStates->emplace_back(distortionParamBlockPtr, distortionParamBlockPtr->estimate());
  }

  uint64_t tdId = currentState.sensors.at(SensorStates::Camera)
                      .at(camIdx)
                      .at(okvis::EstimatorBase::CameraSensorStates::TD)
                      .id;
  std::shared_ptr<const okvis::ceres::ParameterBlock> tdParamBlockPtr =
          mapPtr_->parameterBlockPtr(tdId);
  currentStates->emplace_back(tdParamBlockPtr, Eigen::Matrix<double, 1, 1>(tdParamBlockPtr->parameters()));

  uint64_t trId = currentState.sensors.at(SensorStates::Camera)
                      .at(camIdx)
                      .at(okvis::EstimatorBase::CameraSensorStates::TR)
                      .id;
  std::shared_ptr<const okvis::ceres::ParameterBlock> trParamBlockPtr =
          mapPtr_->parameterBlockPtr(trId);
  currentStates->emplace_back(trParamBlockPtr, Eigen::Matrix<double, 1, 1>(trParamBlockPtr->parameters()));
}

void HybridFilter::cloneFilterStates(
    StatePointerAndEstimateList* currentStates) const {
  currentStates->reserve(statesMap_.size() - 1 + 2 + 3 + 5);
  // The order of state vectors follows updateStates().
  std::map<uint64_t, States>::const_reverse_iterator lastElementIterator =
      statesMap_.rbegin();
  const States& currentState = lastElementIterator->second;
  uint64_t stateId = currentState.id;

  // nav states
  std::shared_ptr<const okvis::ceres::ParameterBlock> poseParamBlockPtr =
          mapPtr_->parameterBlockPtr(stateId);
  Eigen::Map<const Eigen::Matrix<double, 7, 1>> T_WS(
      poseParamBlockPtr->parameters());
  currentStates->emplace_back(poseParamBlockPtr, T_WS);
  const int imuIdx = 0;
  uint64_t SBId = currentState.sensors.at(SensorStates::Imu)
                      .at(imuIdx)
                      .at(ImuSensorStates::SpeedAndBias)
                      .id;
  std::shared_ptr<const okvis::ceres::SpeedAndBiasParameterBlock> sbParamBlockPtr =
      std::static_pointer_cast<const okvis::ceres::SpeedAndBiasParameterBlock>(
          mapPtr_->parameterBlockPtr(SBId));
  currentStates->emplace_back(sbParamBlockPtr, sbParamBlockPtr->estimate());

  cloneImuAugmentedStates(currentState, currentStates);

  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    uint64_t gWId =
        currentState.global.at(GlobalStates::GravityDirection).id;
    std::shared_ptr<const okvis::ceres::NormalVectorParameterBlock>
        paramBlockPtr = std::static_pointer_cast<
            const okvis::ceres::NormalVectorParameterBlock>(
            mapPtr_->parameterBlockPtr(gWId));
    currentStates->emplace_back(paramBlockPtr, paramBlockPtr->estimate());
  }

  for (size_t j = 0u; j < cameraRig_.numCameras(); ++j) {
    cloneCameraParameterStates(currentState, currentStates, j);
  }

  auto finalIter = statesMap_.end();
  --finalIter; // The last one has been added early on.
  for (auto iter = statesMap_.begin(); iter != finalIter; ++iter) {
    stateId = iter->first;
    std::shared_ptr<const okvis::ceres::ParameterBlock> poseParamBlockPtr =
        mapPtr_->parameterBlockPtr(stateId);
    Eigen::Map<const Eigen::Matrix<double, 7, 1>> T_WS(
        poseParamBlockPtr->parameters());
    currentStates->emplace_back(poseParamBlockPtr, T_WS);

    SBId = iter->second.sensors.at(SensorStates::Imu)
               .at(imuIdx)
               .at(ImuSensorStates::SpeedAndBias)
               .id;
    sbParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::SpeedAndBiasParameterBlock>(
            mapPtr_->parameterBlockPtr(SBId));
    currentStates->emplace_back(sbParamBlockPtr, sbParamBlockPtr->estimate().head<3>());
  }
  // TODO(jhuai): consider point landmarks in the states.
}

void HybridFilter::boxminusFromInput(
    const StatePointerAndEstimateList& refStates,
    Eigen::Matrix<double, Eigen::Dynamic, 1>* deltaX) const {
  int covDim = covariance_.rows();
  deltaX->resize(covDim, 1);
  // nav states
  Eigen::Matrix<double, 6, 1> delta_T_WB;
  swift_vio::PoseLocalParameterizationSimplified::ominus(
      refStates.at(0).parameterBlockPtr->parameters(),
      refStates.at(0).parameterEstimate.data(), delta_T_WB.data());
  deltaX->head<6>() = delta_T_WB;

  Eigen::Map<const Eigen::Matrix<double, 9, 1>> currentSpeedAndBias(
      refStates.at(1).parameterBlockPtr->parameters());
  deltaX->segment<9>(6) =
      refStates.at(1).parameterEstimate - currentSpeedAndBias;

  // IMU augmented parameters
  int covStateIndex = 15;
  int stateBlockIndex = 2;

  int imuModelId = imuRig_.getModelId(0u);
  switch (imuModelId) {
  case Imu_BG_BA::kModelId:
    break;
  case Imu_BG_BA_TG_TS_TA::kModelId:
    for (int j = 0; j < 3; ++j) {
      Eigen::Map<const Eigen::Matrix<double, 9, 1>> sm(
          refStates.at(j + stateBlockIndex).parameterBlockPtr->parameters());
      deltaX->segment<9>(covStateIndex + j * 9) =
          refStates.at(j + stateBlockIndex).parameterEstimate - sm;
    }
    covStateIndex += 3 * 9;
    stateBlockIndex += 3;
    break;
  default:
    OKVIS_ASSERT_TRUE(Exception, 0,
                      "boxminus not implemented for IMU model " << imuModelId);
    break;
  }

  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    Eigen::Map<const Eigen::Matrix<double, 3, 1>> gWNew(
        refStates.at(stateBlockIndex).parameterBlockPtr->parameters());
    Eigen::VectorXd gWOld =
        refStates.at(stateBlockIndex).parameterEstimate;
    Eigen::Vector2d diffVec;
    NormalVectorElement ngWOld(gWOld);
    ngWOld.boxMinus(NormalVectorElement(gWNew), diffVec);
    deltaX->segment<2>(covStateIndex) = diffVec;
    covStateIndex += 2;
    stateBlockIndex++;
  }

  // camera related parameters
  for (size_t camIdx = 0u; camIdx < cameraRig_.numCameras(); ++camIdx) {
    if (!cameraNoiseParametersVec_.at(camIdx).isExtrinsicsFixed()) {
      int extrinsicRepId = cameraRig_.getExtrinsicRepId(camIdx);
      int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDim(camIdx);
      Eigen::VectorXd delta(minExtrinsicDim);
      ExtrinsicRepOminus(
          extrinsicRepId,
          refStates.at(stateBlockIndex).parameterBlockPtr->parameters(),
          refStates.at(stateBlockIndex).parameterEstimate.data(), delta.data());
      deltaX->segment(covStateIndex, minExtrinsicDim) = delta;
      covStateIndex += minExtrinsicDim;
      ++stateBlockIndex;
    }

    if (!cameraNoiseParametersVec_.at(camIdx).isIntrinsicsFixed()) {
      const int minProjectionIntrinsicDim =
          cameraRig_.getMinimalProjectionIntrinsicDim(camIdx);
      Eigen::Map<const Eigen::VectorXd> cameraIntrinsics(
          refStates.at(stateBlockIndex).parameterBlockPtr->parameters(),
          minProjectionIntrinsicDim);
      deltaX->segment(covStateIndex, minProjectionIntrinsicDim) =
          refStates.at(stateBlockIndex).parameterEstimate - cameraIntrinsics;
      covStateIndex += minProjectionIntrinsicDim;
      ++stateBlockIndex;

      const int distortionCoeffDim = cameraRig_.getDistortionDim(camIdx);
      Eigen::Map<const Eigen::VectorXd> cameraDistortion(
          refStates.at(stateBlockIndex).parameterBlockPtr->parameters(),
          distortionCoeffDim);
      deltaX->segment(covStateIndex, distortionCoeffDim) =
          refStates.at(stateBlockIndex).parameterEstimate - cameraDistortion;
      covStateIndex += distortionCoeffDim;
      ++stateBlockIndex;
    }

    (*deltaX)[covStateIndex] =
        refStates.at(stateBlockIndex).parameterEstimate[0] -
        refStates.at(stateBlockIndex).parameterBlockPtr->parameters()[0];
    ++covStateIndex;
    ++stateBlockIndex;

    (*deltaX)[covStateIndex] =
        refStates.at(stateBlockIndex).parameterEstimate[0] -
        refStates.at(stateBlockIndex).parameterBlockPtr->parameters()[0];
    ++covStateIndex;
    ++stateBlockIndex;
  }

  for (auto iter = refStates.begin() + stateBlockIndex; iter != refStates.end();
       ++iter) {
    Eigen::Matrix<double, 6, 1> delta_T_WB;
    swift_vio::PoseLocalParameterizationSimplified::ominus(
        iter->parameterBlockPtr->parameters(), iter->parameterEstimate.data(),
        delta_T_WB.data());
    deltaX->segment<6>(covStateIndex) = delta_T_WB;
    covStateIndex += 6;
    ++stateBlockIndex;
    ++iter;
    deltaX->segment<3>(covStateIndex) =
        iter->parameterEstimate - Eigen::Map<const Eigen::Vector3d>(
                                      iter->parameterBlockPtr->parameters());
    covStateIndex += 3;
    ++stateBlockIndex;
  }
  deltaX->segment<9>(covStateIndex) = deltaX->head<9>();
  covStateIndex += 9;
  deltaX->segment(covStateIndex, covDim - covStateIndex).setZero();
  // TODO(jhuai): consider point landmarks in the states.
}

void HybridFilter::updateStates(
    const Eigen::Matrix<double, Eigen::Dynamic, 1>& deltaX) {
  const size_t numNavImuCamStates = startIndexOfClonedStatesFast();
  // number of navigation, imu, and camera states in the covariance.
  const size_t numNavImuCamPoseStates =
      numNavImuCamStates + 9 * statesMap_.size();
  CHECK_LT((deltaX.head<9>() - deltaX.segment<9>(numNavImuCamPoseStates - 9))
               .lpNorm<Eigen::Infinity>(),
           1e-7)
      << "Correction to the current states from head and tail should be "
         "identical!\nHead pose velocity: "
      << deltaX.head<9>().transpose() << "\nTail pose vel:"
      << deltaX.segment<9>(numNavImuCamPoseStates - 9).transpose()
      << "\nThis issue is usually caused by numerical imprecision. See more "
         "info "
         "by searching keywords 'duplicate rows for the same variable'";

  std::map<uint64_t, States>::reverse_iterator lastElementIterator =
      statesMap_.rbegin();
  const States& currentState = lastElementIterator->second;
  uint64_t stateId = currentState.id;

  // update global states
  std::shared_ptr<okvis::ceres::PoseParameterBlock> poseParamBlockPtr =
      std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
          mapPtr_->parameterBlockPtr(stateId));
  okvis::kinematics::Transformation T_WS = poseParamBlockPtr->estimate();
  swift_vio::PoseLocalParameterizationSimplified::oplus(
      T_WS.parameterPtr(), deltaX.data(), T_WS.parameterMutablePtr());
  poseParamBlockPtr->setEstimate(T_WS);

  // update imu sensor states
  const int imuIdx = 0;
  uint64_t SBId = currentState.sensors.at(SensorStates::Imu)
                      .at(imuIdx)
                      .at(ImuSensorStates::SpeedAndBias)
                      .id;
  std::shared_ptr<okvis::ceres::SpeedAndBiasParameterBlock> sbParamBlockPtr =
      std::static_pointer_cast<okvis::ceres::SpeedAndBiasParameterBlock>(
          mapPtr_->parameterBlockPtr(SBId));
  okvis::SpeedAndBiases sb = sbParamBlockPtr->estimate();
  sbParamBlockPtr->setEstimate(sb + deltaX.segment<9>(6));

  int imuIntrinsicDim = imuRig_.getAugmentedMinimalDim(0);
  updateImuAugmentedStates(currentState, deltaX.segment(15, imuIntrinsicDim));

  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    uint64_t gWId = currentState.global.at(GlobalStates::GravityDirection).id;

    std::shared_ptr<okvis::ceres::NormalVectorParameterBlock>
        paramBlockPtr = std::static_pointer_cast<
            okvis::ceres::NormalVectorParameterBlock>(
            mapPtr_->parameterBlockPtr(gWId));
    Eigen::Vector3d newEstimate = NormalVectorElement::boxPlus(
        paramBlockPtr->estimate(), deltaX.segment<2>(15 + imuIntrinsicDim));
    paramBlockPtr->setEstimate(newEstimate);
    // also update the IMU sensor.
    imuParametersVec_.at(0)->setGravityDirection(newEstimate);
  }

  updateCameraSensorStates(currentState, deltaX);

  // Update cloned states except for the last one, the current state,
  // which is already updated early on.
  size_t jack = 0;
  auto finalIter = statesMap_.end();
  --finalIter;

  for (auto iter = statesMap_.begin(); iter != finalIter; ++iter, ++jack) {
    stateId = iter->first;
    size_t pOffset = startIndexOfClonedStatesFast() + kClonedStateMinimalDim * jack;

    poseParamBlockPtr = std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
        mapPtr_->parameterBlockPtr(stateId));
    T_WS = poseParamBlockPtr->estimate();
    swift_vio::PoseLocalParameterizationSimplified::oplus(
        T_WS.parameterPtr(), deltaX.data() + pOffset,
        T_WS.parameterMutablePtr());
    poseParamBlockPtr->setEstimate(T_WS);

    SBId = iter->second.sensors.at(SensorStates::Imu)
               .at(imuIdx)
               .at(ImuSensorStates::SpeedAndBias)
               .id;
    sbParamBlockPtr =
        std::static_pointer_cast<okvis::ceres::SpeedAndBiasParameterBlock>(
            mapPtr_->parameterBlockPtr(SBId));
    sb = sbParamBlockPtr->estimate();
    sb.head<3>() += deltaX.segment<3>(pOffset + 6);
    sbParamBlockPtr->setEstimate(sb);
  }

  if (!FLAGS_use_first_estimate) {
    updatePositionVelocityLin();
  }

  // update feature states.
  int numberLandmarks = 0;
  size_t lkStart = startIndexOfClonedStatesFast() + kClonedStateMinimalDim * statesMap_.size();
  size_t aStart = lkStart - 3;  // a dummy initialization.
  for (auto iter = orderedLandmarks_.begin(), iterEnd = orderedLandmarks_.end();
       iter != iterEnd; ++iter, ++numberLandmarks) {    
    aStart = lkStart + 3 * numberLandmarks;
    iter->Plus(deltaX.data() + aStart);
  }
  OKVIS_ASSERT_EQ_DBG(Exception, aStart + 3, (size_t)deltaX.rows(),
                      "deltaX size not equal to what's' expected.");

  updateSensorRigs();
}

int HybridFilter::computeStackedJacobianAndResidual(
    Eigen::MatrixXd */*T_H*/, Eigen::Matrix<double, Eigen::Dynamic, 1> */*r_q*/,
    Eigen::MatrixXd */*R_q*/) {
  // for each feature track
  //   if the feature track is to be initialized and marginalized
  //     compute Jacobians and residuals
  // stack the residuals and Jacobians
  // shrink if necessary
  return 0; // return residual dimension.
}

Eigen::Vector4d HybridFilter::anchoredInverseDepthToWorldCoordinates(
    const Eigen::Vector4d &ab1rho, uint64_t anchorStateId,
    size_t anchorCameraId) const {
  okvis::kinematics::Transformation T_WB =
      std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
          mapPtr_->parameterBlockPtr(anchorStateId))
          ->estimate();
  const okvis::kinematics::Transformation T_BCa =
      cameraRig_.getCameraExtrinsic(anchorCameraId);
  Eigen::Vector4d hpW = T_WB * T_BCa * ab1rho;
  double inverseW = 1.0 / hpW[3];
  return hpW * inverseW;
}

void HybridFilter::computeKeypointOpticFlow(
    size_t camId,
    std::vector<std::pair<okvis::Duration, float>> *framewiseDisparity) const {
  Eigen::AlignedVector<Eigen::Vector2f> accumUV(statesMap_.size() - 1,
                                                Eigen::Vector2f(0.f, 0.f));
  std::vector<int> accumCount(statesMap_.size() - 1, 0);

  for (okvis::PointMap::const_iterator it = landmarksMap_.begin();
       it != landmarksMap_.end(); ++it) {
    const std::map<okvis::KeypointIdentifier, uint64_t> &matchList =
        it->second.observations;

    std::map<okvis::KeypointIdentifier, uint64_t>::const_iterator lastMatchIt =
        matchList.end();
    Eigen::Vector2d lastObs;
    size_t lastStateOrder = 0u;

    for (std::map<okvis::KeypointIdentifier, uint64_t>::const_iterator matchIt =
             matchList.begin(); matchIt != matchList.end(); ++matchIt) {
      if (matchIt->first.cameraIndex != camId) {
        continue;
      }
      if (lastMatchIt == matchList.end()) {
        lastMatchIt = matchIt;
        getKeypoint(lastMatchIt->first, &lastObs);
        lastStateOrder = std::distance(
            statesMap_.begin(), statesMap_.find(lastMatchIt->first.frameId));
      } else {
        Eigen::Vector2d currentObs;
        getKeypoint(matchIt->first, &currentObs);
        Eigen::Vector2f dist = (currentObs - lastObs).cwiseAbs().cast<float>();
        size_t stateOrder = std::distance(
            statesMap_.begin(), statesMap_.find(matchIt->first.frameId));
        Eigen::Vector2f ration = dist / (stateOrder - lastStateOrder);
        for (size_t sid = lastStateOrder; sid < stateOrder; ++sid) {
          accumUV[sid] += ration;
          ++accumCount[sid];
        }
        lastObs = currentObs;
        lastStateOrder = stateOrder;
      }
    }
  }

  framewiseDisparity->resize(statesMap_.size() - 1);
  auto it = ++statesMap_.begin();
  okvis::Time lastStateTime = statesMap_.begin()->second.timestamp;
  for (size_t i = 0u; i < framewiseDisparity->size(); ++i, ++it) {
    Eigen::Vector2f mean(10000.f, 10000.f);
    if (accumCount[i])
      mean = accumUV[i] / accumCount[i];

    framewiseDisparity->at(i).first = it->second.timestamp - lastStateTime;
    framewiseDisparity->at(i).second = mean[0] + mean[1];
    lastStateTime = it->second.timestamp;
  }
}

void HybridFilter::removeExtraneousStatesAtStart(const std::vector<uint64_t> &statesToRemove) {
  if (statesToRemove.size() < 2u) { // delete two states in one run.
    return;
  }
  LOG(INFO) << "Remove " << statesToRemove.size() << " states!";
  for (okvis::PointMap::iterator it = landmarksMap_.begin();
       it != landmarksMap_.end();) {
    okvis::MapPoint &mapPoint = it->second;
    OKVIS_ASSERT_FALSE(
        Exception, mapPoint.inState(),
        "Landmarks should not be in state at the initialization stage.");

    std::map<okvis::KeypointIdentifier, uint64_t>::iterator obsIter =
        mapPoint.observations.begin();
    for (uint64_t stateId : statesToRemove) {
      while (obsIter != mapPoint.observations.end() &&
             obsIter->first.frameId < stateId) {
        ++obsIter;
      }
      while (obsIter != mapPoint.observations.end() &&
             obsIter->first.frameId == stateId) {
        // loop in case that there are more than one observations in an NFrame
        // for a landmark.
        const okvis::KeypointIdentifier &kpi = obsIter->first;
        auto mfp = multiFramePtrMap_.find(kpi.frameId);
        mfp->second->setLandmarkId(kpi.cameraIndex, kpi.keypointIndex, 0);

        obsIter = mapPoint.observations.erase(obsIter);
      }
    }

    if (mapPoint.observations.size() == 0u) {
      uint64_t landmarkId = it->first;
      mapPtr_->removeParameterBlock(landmarkId);
      if (hasLandmarkParameterBlock(landmarkId)) {
        decimateCovarianceForLandmarks({landmarkId});
      }
      it = landmarksMap_.erase(it);
    } else {
      ++it;
    }
  }

  for (const auto &frameid : statesToRemove) {
    auto statesIter = statesMap_.find(frameid);
    int stateOrder = std::distance(statesMap_.begin(), statesIter);
    int stateStartIdInCov = startIndexOfClonedStatesFast() +
                          kClonedStateMinimalDim * stateOrder;
    int stateEndIdInCov = stateStartIdInCov + kClonedStateMinimalDim;

    FilterHelper::pruneSquareMatrix(stateStartIdInCov, stateEndIdInCov,
                                    &covariance_);
    removeState(frameid);
  }
  updateCovarianceIndex();
}

bool HybridFilter::tryToInitializeWithHeuristics(
    std::shared_ptr<const okvis::MultiFrame> multiFrame, bool translationOccurred) {
  if (initStatus_ == InitializationStatus::RunningNonlinEst) {
    return true;
  }
  OKVIS_ASSERT_EQ(Exception, multiFrame->id(), currentFrameId(),
                  "Inconsistent multiframe in the estimator: current frame id "
                      << currentFrameId() << " received frame id "
                      << multiFrame->id());

  std::vector<uint64_t> nonkeyframes;
  size_t keyframeCount = 0u;
  // We keep intact the first few frames and the last frame even they are not keyframes.
  const auto lastIt = --statesMap_.end();
  int frameCount = 0;
  for (auto it = statesMap_.begin(); it != lastIt; ++it, ++frameCount) {
    if (it->second.isKeyframe) {
      ++keyframeCount;
    } else {
      if (frameCount >= estimatorOptions_.numImuFrames) {
        nonkeyframes.push_back(it->first);
      }
    }
  }
  LOG(INFO) << "#Keyframes " << keyframeCount << " dud nonkeyframes " << nonkeyframes.size();
  if (!translationOccurred) {
    removeExtraneousStatesAtStart(nonkeyframes);

    okvis::kinematics::Transformation T_WB_dummy;
    Eigen::Vector3d v_WB_dummy;
    Eigen::MatrixXd navStateCov;

    navStateCov.resize(9, 9);
    navStateCov.setIdentity();
    navStateCov.diagonal()[6] = 0.1;
    navStateCov.diagonal()[7] = 0.1;
    navStateCov.diagonal()[8] = 0.1;

    zeroVelocityUpdateTimer.start();
    zeroVelocityUpdateCovariance(statesMap_.rbegin()->first, T_WB_dummy, v_WB_dummy, navStateCov);
    zeroVelocityUpdateTimer.stop();
    return false;
  }

  // compute optic flow for keypoint matches between frames.
  std::vector<std::pair<okvis::Duration, float>> meanDisparity;
  computeKeypointOpticFlow(kMainCameraIndex, &meanDisparity);
  float disparityAtStart = 0.f; // accumulate disparity in the first few frames.
  float accumTime = 0.f;
  int count = 0;
  int numCheckFrames = std::min(3, estimatorOptions_.numImuFrames - 1); // minus 1 for the relative motion.
  for (const auto &dtdv : meanDisparity) {
    LOG(INFO) << "dt " << dtdv.first << ", optic flow " << dtdv.second;
    accumTime += dtdv.first.toSec();
    disparityAtStart += dtdv.second;
    ++count;
    if (count >= numCheckFrames) {
      break;
    }
  }
  // record the potential static session before removing states.
  okvis::Time staticStart = statesMap_.begin()->second.timestamp;
  auto endIt = statesMap_.begin();
  std::advance(endIt, numCheckFrames);
  okvis::Time staticEnd = endIt->second.timestamp;

  // remove redundant states and frames to avoid low disparity landmark matches used in update.
  int numStates = static_cast<int>(statesMap_.size());
  const int toRemove = numStates - pointLandmarkOptions_.minTrackLengthForMsckf;
  // Do not decrease toRemove which ensures that the first MSCKF update uses landmarks of sufficient parallax.
  if (toRemove > 0) {
    nonkeyframes.clear();
    frameCount = 0;
    auto lastIt = --statesMap_.end();
    // skip the first and last frame.
    for (auto it = ++statesMap_.begin(); it != lastIt; ++it, ++frameCount) {
      if (it->second.isKeyframe) {
        continue;
      } else {
        if (frameCount >= toRemove) {
          break;
        } else {
          nonkeyframes.push_back(it->first);
        }
      }
    }
    removeExtraneousStatesAtStart(nonkeyframes);
  }

  // initialize the biases according to the disparity.
  // If the beginning frames have small disparities, then initialize biases by average IMU data.
  // Otherwise, we keep intact the biases initialized from external input which are usually zeros.
  float motionDisparityTol = 5.f; // of unit pixels.
  if (disparityAtStart < motionDisparityTol) {
    LOG(INFO) << "Small disparity at start. Update velocity by differencing and biases by averaging!";
    okvis::kinematics::Transformation T_WB0;
    get_T_WS(statesMap_.begin()->first, T_WB0);
    Eigen::Vector3d gravityB =
        T_WB0.C().transpose() * imuParametersVec_.at(0)->gravity();
    okvis::ImuMeasurement biases;
    okvis::ImuMeasurementDeque imuMeas =
        inertialMeasForStates_.find(staticStart, staticEnd, false);
    swift_vio::initBiasesFromStaticImu(imuMeas, gravityB, &biases);

    // reset the velocity and biases in the state parameter blocks.
    Eigen::AlignedMap<uint64_t, States>::iterator lastStateIt = statesMap_.begin();
    Eigen::AlignedMap<uint64_t, States>::iterator it = ++statesMap_.begin();

    okvis::Time lastStateTime = lastStateIt->second.timestamp;
    okvis::kinematics::Transformation T_WBa;

    get_T_WS(lastStateIt->first, T_WBa);
    okvis::kinematics::Transformation T_WBb;
    get_T_WS(it->first, T_WBb);
    okvis::SpeedAndBiases velBgBa;
    velBgBa.head<3>() =
        (T_WBb.r() - T_WBa.r()) /
        (it->second.timestamp - lastStateTime).toSec();
    velBgBa.segment<3>(3) = biases.measurement.gyroscopes;
    velBgBa.tail<3>() = biases.measurement.accelerometers;
    setSpeedAndBias(lastStateIt->first, 0u, velBgBa);

    LOG(INFO) << "time " << lastStateIt->second.timestamp << " vel bg ba " << velBgBa.transpose();
    for (; it != statesMap_.end(); ++it) {
      okvis::kinematics::Transformation T_WBb;
      get_T_WS(it->first, T_WBb);
      okvis::SpeedAndBiases velBgBa;
      velBgBa.head<3>() =
          (T_WBb.r() - T_WBa.r()) /
          (it->second.timestamp - lastStateTime).toSec();
      velBgBa.segment<3>(3) = biases.measurement.gyroscopes;
      velBgBa.tail<3>() = biases.measurement.accelerometers;
      setSpeedAndBias(it->first, 0u, velBgBa);

      LOG(INFO) << "time " << it->second.timestamp << " vel bg ba " << velBgBa.transpose();
      T_WBa = T_WBb;
      lastStateTime = it->second.timestamp;
    }
  } else {
    LOG(INFO) << "Large disparity at start. Keep intact velocity and biases!";
  }

  initStatus_ = okvis::EstimatorBase::InitializationStatus::RunningNonlinEst;
  LOG(INFO) << "Backend initialized with heuristics!";
  return true;
}

void HybridFilter::recordSpeedAndBiases() {
  const int imuIdx = 0;
  for (auto iter = statesMap_.begin(); iter != statesMap_.end(); ++iter) {
    if (iter->second.sensors.at(SensorStates::Imu)
            .at(imuIdx)
            .at(ImuSensorStates::SpeedAndBias)
            .exists) {
      uint64_t SBId = iter->second.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::SpeedAndBias)
                          .id;
      std::shared_ptr<okvis::ceres::SpeedAndBiasParameterBlock>
          sbParamBlockPtr = std::static_pointer_cast<
              okvis::ceres::SpeedAndBiasParameterBlock>(
              mapPtr_->parameterBlockPtr(SBId));
      speedAndBiasHistory_[iter->first] = sbParamBlockPtr->estimate();
    }
  }
}

size_t HybridFilter::restoreSpeedAndBiases() {
  const int imuIdx = 0;
  size_t numRecovered = 0u;
  for (auto iter = statesMap_.begin(); iter != statesMap_.end(); ++iter) {
    bool found = iter->second.sensors.at(SensorStates::Imu)
                     .at(imuIdx)
                     .at(ImuSensorStates::SpeedAndBias)
                     .exists;
    if (!found) {
      uint64_t SBId = okvis::IdProvider::instance().newId();
      auto recIt = speedAndBiasHistory_.find(iter->first);
      std::shared_ptr<okvis::ceres::SpeedAndBiasParameterBlock>
          speedAndBiasParameterBlock(
              new okvis::ceres::SpeedAndBiasParameterBlock(
                  recIt->second, SBId, iter->second.timestamp));

      mapPtr_->addParameterBlock(speedAndBiasParameterBlock);
      iter->second.sensors.at(SensorStates::Imu)
          .at(imuIdx)
          .at(ImuSensorStates::SpeedAndBias)
          .exists = true;
      iter->second.sensors.at(SensorStates::Imu)
          .at(imuIdx)
          .at(ImuSensorStates::SpeedAndBias)
          .id = SBId;
      ++numRecovered;
    }
  }
  return numRecovered;
}

void HybridFilter::updatePositionVelocityLin() {
  const int imuIdx = 0;
  for (auto iter = statesMap_.begin(); iter != statesMap_.end(); ++iter) {
    std::shared_ptr<okvis::ceres::PoseParameterBlock> poseParamBlockPtr =
        std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
            mapPtr_->parameterBlockPtr(iter->first));
    iter->second.positionVelocityLin->head<3>() =
        poseParamBlockPtr->estimate().r();
    uint64_t SBId = iter->second.sensors.at(SensorStates::Imu)
                        .at(imuIdx)
                        .at(ImuSensorStates::SpeedAndBias)
                        .id;
    std::shared_ptr<okvis::ceres::SpeedAndBiasParameterBlock>
        sbParamBlockPtr = std::static_pointer_cast<
            okvis::ceres::SpeedAndBiasParameterBlock>(
            mapPtr_->parameterBlockPtr(SBId));
    iter->second.positionVelocityLin->tail<3>() =
        sbParamBlockPtr->estimate().head<3>();
  }
}

void HybridFilter::adaptCameraExtrinsicParamBlock(bool adaptToOptimizer) {
  if (adaptToOptimizer != cameraExtrinsicAdaptedToOptimizer_) {
    if (adaptToOptimizer) {
      for (size_t camIdx = 0u; camIdx < cameraRig_.numCameras(); ++camIdx) {
        const auto &state = statesMap_.rbegin()->second;
        uint64_t extrinsicId =
            state.sensors.at(SensorStates::Camera)
                .at(camIdx)
                .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
                .id;
        mapPtr_->setParameterBlockConstant(extrinsicId);
        switch (cameraRig_.getExtrinsicRepId(camIdx)) {
        case Extrinsic_p_C0C_q_C0C::kModelId: {

          std::shared_ptr<okvis::ceres::PoseParameterBlock>
              extrinsicParamBlockPtr =
                  std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
                      mapPtr_->parameterBlockPtr(extrinsicId));

          extrinsicParamBlockPtr->setEstimate(
              cameraRig_.getCameraExtrinsic(camIdx));
        } break;
        default:
          break;
        }
      }
      cameraExtrinsicAdaptedToOptimizer_ = true;
    } else { // adapt to filter.
      for (size_t camIdx = 0u; camIdx < cameraRig_.numCameras(); ++camIdx) {
        const auto &state = statesMap_.rbegin()->second;
        switch (cameraRig_.getExtrinsicRepId(camIdx)) {
        case Extrinsic_p_C0C_q_C0C::kModelId: {
          uint64_t extrinsicId =
              state.sensors.at(SensorStates::Camera)
                  .at(camIdx)
                  .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
                  .id;
          std::shared_ptr<okvis::ceres::PoseParameterBlock>
              extrinsicParamBlockPtr =
                  std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
                      mapPtr_->parameterBlockPtr(extrinsicId));

          extrinsicParamBlockPtr->setEstimate(
              cameraRig_.getCameraExtrinsic(0u).inverse() *
              extrinsicParamBlockPtr->estimate());
        } break;
        default:
          break;
        }
      }
      cameraExtrinsicAdaptedToOptimizer_ = false;
    }
  }
}

void HybridFilter::zeroVelocityUpdateCovariance(
    uint64_t poseId, const okvis::kinematics::Transformation &/*T_WB*/,
    const Eigen::Vector3d &/*v_WB*/, const Eigen::MatrixXd &navStateCov) {
  const auto &state = statesMap_.at(poseId);
  DefaultEkfUpdater updater(covariance_,
                            state.global.at(GlobalStates::T_WS).startIndexInCov,
                            kClonedStateMinimalDim);
  Eigen::MatrixXd H = Eigen::MatrixXd::Identity(
      kClonedStateMinimalDim, kClonedStateMinimalDim);
  Eigen::Matrix<double, -1, 1> r = Eigen::Matrix<double, -1, 1>::Zero(kClonedStateMinimalDim);
  updater.computeCorrection(
      H, r,
      navStateCov
          .topLeftCorner<kClonedStateMinimalDim, kClonedStateMinimalDim>());
  updater.updateCovariance(&covariance_);
}

// TODO(jhuai): 1, implement an optimizer that can refine IMU parameters as well, 2 use the optimizer to initialize the filters.
bool HybridFilter::tryToInitializeWithOptimizer(
    std::shared_ptr<const okvis::MultiFrame> multiFrame,
    bool translationOccurred,
    bool structureless) {
  if (initStatus_ == InitializationStatus::RunningNonlinEst) {
    return true;
  }
  OKVIS_ASSERT_EQ(Exception, multiFrame->id(), currentFrameId(),
                  "Inconsistent multiframe in the estimator: current frame id "
                      << currentFrameId() << " received frame id "
                      << multiFrame->id());
  adaptCameraExtrinsicParamBlock(true);

  okvis::Estimator::optimize(5, 2, false);

  recordSpeedAndBiases();

  std::vector<uint64_t> oldStateIds;
  oldStateIds.reserve(statesMap_.size());
  for (auto iter = statesMap_.begin(); iter != statesMap_.end(); ++iter) {
    oldStateIds.push_back(iter->first);
  }

  okvis::MapPointVector transferredLandmarks;
  okvis::Estimator::applyMarginalizationStrategy(transferredLandmarks);

  size_t oldIter = 0u;
  for (auto iter = statesMap_.begin(); iter != statesMap_.end();) {
    if (iter->first == oldStateIds[oldIter]) {
      ++iter;
      ++oldIter;
    } else {
      OKVIS_ASSERT_GT(Exception, iter->first, oldStateIds[oldIter],
                      "Old states should contain all latest states!");
      oldStateIds[oldIter] = 0u;
      ++oldIter;
    }
  }

  // remove redundant entries of covariance.
  int stateOrder = 0;
  for (auto frameId : oldStateIds) {
    if (frameId == 0u) {
      int stateStartIdInCov = startIndexOfClonedStatesFast() +
                              kClonedStateMinimalDim * stateOrder;
      int stateEndIdInCov = stateStartIdInCov + kClonedStateMinimalDim;

      FilterHelper::pruneSquareMatrix(stateStartIdInCov, stateEndIdInCov,
                                      &covariance_);
    }
    ++stateOrder;
  }
  updateCovarianceIndex();

  if (translationOccurred) {
    ++delayInitFrames_;
    if (delayInitFrames_ > estimatorOptions_.delayFilterInitByFrames) {
      restoreSpeedAndBiases();
      updatePositionVelocityLin();
      adaptCameraExtrinsicParamBlock(false);
      // remove residual blocks which are not needed by the filter.
      for (okvis::PointMap::iterator it = landmarksMap_.begin();
           it != landmarksMap_.end(); ++it) {
        for (auto observationIter = it->second.observations.rbegin();
             observationIter != it->second.observations.rend();
             ++observationIter) {
          if (observationIter->second) {
            mapPtr_->removeResidualBlock(
                reinterpret_cast<::ceres::ResidualBlockId>(
                    observationIter->second));
            observationIter->second = 0;
          }
        }
      }
      mapPtr_->removeAllResidualBlocks();
      speedAndBiasHistory_.clear();

      if (structureless) {
        for (okvis::PointMap::iterator it = landmarksMap_.begin();
             it != landmarksMap_.end(); ++it) {
          if (it->second.inState()) {
            // This landmark's position will not be used so we discard it.
            mapPtr_->removeParameterBlock(it->second.id);
            it->second.setInState(false);
          }
        }
      } else {
        // migrate landmarks.
        uint64_t currFrameId = currentFrameId();
        for (okvis::PointMap::iterator it = landmarksMap_.begin();
             it != landmarksMap_.end(); ++it) {
          if (it->second.inState()) {
            int anchorCameraId = -1;
            for (auto observationIter = it->second.observations.rbegin();
                 observationIter != it->second.observations.rend();
                 ++observationIter) {
              if (observationIter->first.frameId == currFrameId) {
                anchorCameraId = observationIter->first.cameraIndex;
              } else {
                break;
              }
            }
            if (anchorCameraId >= 0) {
              // By default, the anchor frame for an AIDP point is the current
              // Nframe. So we make sure a landmark is observed in the anchor
              // before initializing it.
              it->second.setMeasurementType(
                  FeatureTrackStatus::MeasurementType::kSlamInitialization);
            } else {
              // This landmark's position will not be used so we discard it.
              mapPtr_->removeParameterBlock(it->second.id);
            }
            it->second.setInState(false);
          }
        }

        // TODO(jhuai): use landmarks' nonlin opt estimates to initialize
        // landmarks for filter.
        initializeLandmarksInFilter();
      }
      initStatus_ = okvis::EstimatorBase::InitializationStatus::RunningNonlinEst;
      LOG(INFO) << "Backend initialized from an optimizer!";
      return true;
    }
  } else {
    delayInitFrames_ = 0;

    okvis::kinematics::Transformation T_WB_dummy;
    Eigen::Vector3d v_WB_dummy;
    Eigen::MatrixXd navStateCov;

    // Exact covariance computation is too costly, taking about 0.15 sec.
  //  optimizerCovarianceTimer.start();
  //  mapPtr_->computeNavStateCovariance(currentFrameId(),
  //                                     statesMap_.rbegin()
  //                                         ->second.sensors.at(SensorStates::Imu)
  //                                         .at(0u)
  //                                         .at(ImuSensorStates::SpeedAndBias)
  //                                         .id,
  //                                     marginalizationResidualId_, &navStateCov);
  //  optimizerCovarianceTimer.stop();

    // Coarse covariance
    navStateCov.resize(9, 9);
    navStateCov.setIdentity();
    navStateCov.diagonal()[6] = 0.1;
    navStateCov.diagonal()[7] = 0.1;
    navStateCov.diagonal()[8] = 0.1;

    zeroVelocityUpdateTimer.start();
    zeroVelocityUpdateCovariance(statesMap_.rbegin()->first, T_WB_dummy, v_WB_dummy, navStateCov);
    zeroVelocityUpdateTimer.stop();
  }
  return false;
}

bool HybridFilter::tryToInitializeNaive() {
  if (initStatus_ == okvis::EstimatorBase::InitializationStatus::Ongoing) {
    initStatus_ = okvis::EstimatorBase::InitializationStatus::RunningNonlinEst;
    LOG(INFO) << "Backend initialized naively!";
  }
  return true;
}

bool HybridFilter::tryToInitialize(std::shared_ptr<const okvis::MultiFrame> multiFrame,
                                    bool translated) {
  switch (FLAGS_filter_init_strategy) {
  case 0:
    return tryToInitializeNaive();
  case 1:
    return tryToInitializeWithHeuristics(multiFrame, translated);
  case 2:
    return tryToInitializeWithOptimizer(multiFrame, translated, false);
  }
  return tryToInitializeNaive();
}

void HybridFilter::optimize(size_t /*numIter*/, size_t /*numThreads*/,
                            bool /*verbose*/) {
  // containers of Jacobians of measurements of marginalized features
  Eigen::AlignedVector<Eigen::VectorXd> vr_o;
  Eigen::AlignedVector<Eigen::MatrixXd> vH_o;  // each entry has a size say (2n-3)x(13+9m) where n is the number of observations,
  // and m is the number of cloned state variables in the sliding window.
  Eigen::AlignedVector<Eigen::MatrixXd> vR_o;  // each entry has a size (2n-3)x(2n-3).

  // containers of Jacobians of measurements of points in the states
  Eigen::AlignedVector<Eigen::VectorXd> vr_i;
  Eigen::AlignedVector<Eigen::MatrixXd> vH_x;  // each entry has a size say 2j x(2 + 13 + 9m), 2 for gravity, 13 for camera extrinsics, intrinsics, td, tr.
  Eigen::AlignedVector<Eigen::MatrixXd> vH_f;  // each entry has a size 2j x 3k where j is the number of observing cameras, k is the number of landmarks in state.
  Eigen::AlignedVector<Eigen::MatrixXd> vR_i;

  OKVIS_ASSERT_EQ_DBG(
      Exception, (size_t)covariance_.rows(),
      startIndexOfClonedStatesFast() +
          kClonedStateMinimalDim * statesMap_.size() + 3 * orderedLandmarks_.size(),
      "Inconsistent rows of covariance matrix and number of states");

  int numCamPosePointStates = cameraParamPoseAndLandmarkMinimalDim();
  size_t dimH_o[2] = {0, numCamPosePointStates - 3 * orderedLandmarks_.size() - kClonedStateMinimalDim};
  int numMsckfLandmarks = 0;  // number of landmarks not in state and not tracked in current frame.
  size_t numSlamObservations = 0u;  // number of observations for landmarks in state and tracked now

  const uint64_t currFrameId = currentFrameId();
  size_t navAndImuParamsDim = navStateAndImuParamsMinimalDim();
  Eigen::MatrixXd variableCov = covariance_.block(
      navAndImuParamsDim, navAndImuParamsDim,
      dimH_o[1],
      dimH_o[1]); // covariance block for camera and pose state copies except for the current pose state is used for MSCKF features.
  Eigen::MatrixXd variableCov2 = covariance_.block(
      navAndImuParamsDim, navAndImuParamsDim,
      numCamPosePointStates, numCamPosePointStates);  // covariance block for camera and pose state copies including the current pose state is used for SLAM features.

  std::vector<std::pair<uint64_t, int>> msckfLandmarks;
  msckfLandmarks.reserve(pointLandmarkOptions_.maxMarginalizedLandmarks);
  std::vector<std::pair<uint64_t, int>> slamLandmarks;
  slamLandmarks.reserve(pointLandmarkOptions_.maxInStateLandmarks / 2);
  for (okvis::PointMap::iterator it = landmarksMap_.begin();
       it != landmarksMap_.end(); ++it) {
    it->second.updateStatus(currFrameId,
                            pointLandmarkOptions_.minTrackLengthForMsckf,
                            pointLandmarkOptions_.minTrackLengthForSlam);
    if (it->second.measurementType() == FeatureTrackStatus::kMsckfTrack) {
      msckfLandmarks.emplace_back(it->first, it->second.observations.size());
    } else if (it->second.measurementType() ==
               FeatureTrackStatus::kSlamObservation) {
      slamLandmarks.emplace_back(it->first, it->second.observations.size());
    }
  }

  std::sort(msckfLandmarks.begin(), msckfLandmarks.end(),
            [](const std::pair<uint64_t, int> &a,
               const std::pair<uint64_t, int> &b) -> bool {
              return a.second > b.second;
            }); // in the descending order of track length.

  std::sort(slamLandmarks.begin(), slamLandmarks.end(),
            [](const std::pair<uint64_t, int> &a,
               const std::pair<uint64_t, int> &b) -> bool {
              return a.second > b.second;
            });

  for (auto idAndLength : msckfLandmarks) {
    okvis::MapPoint &mapPoint = landmarksMap_.at(idAndLength.first);
    if (numMsckfLandmarks >= pointLandmarkOptions_.maxMarginalizedLandmarks) {
      mapPoint.setMeasurementFate(FeatureTrackStatus::kLeftOver);
      continue;
    }
    swift_vio::PointLandmark landmark(okvis::IdProvider::instance().newId(),
                                      pointLandmarkOptions_.landmarkModelId,
                                      landmarkParamizationPtr_.get());
    Eigen::MatrixXd H_oi;                          //(2n-3, dimH_o[1])
    Eigen::Matrix<double, Eigen::Dynamic, 1> r_oi; //(2n-3, 1)
    Eigen::MatrixXd R_oi;                          //(2n-3, 2n-3)
    std::shared_ptr<swift_vio::PointSharedData> pointSharedData(new swift_vio::PointSharedData());
    FeatureJacobianStatus jacStatus =
        featureJacobian(mapPoint, &landmark, pointSharedData.get(), H_oi, r_oi, R_oi);
    if (!jacStatus.successful) {
      mapPoint.setMeasurementFate(
          FeatureTrackStatus::kComputingJacobiansFailed);
      continue;
    }
    if (!FilterHelper::gatingTest(H_oi, r_oi, R_oi, variableCov, estimatorOptions_.useMahalanobisGating)) {
      mapPoint.setMeasurementFate(FeatureTrackStatus::kPotentialOutlier);
      continue;
    }
    mapPoint.setMeasurementFate(FeatureTrackStatus::kSuccessful);
    vr_o.push_back(r_oi);
    vR_o.push_back(R_oi);
    vH_o.push_back(H_oi);
    dimH_o[0] += r_oi.rows();
    ++mTrackLengthAccumulator[mapPoint.observations.size()];
    ++numMsckfLandmarks;
  }

  for (auto idAndLength : slamLandmarks) {
    okvis::MapPoint &mapPoint = landmarksMap_.at(idAndLength.first);
    // compute residual and Jacobian for an observed point which is in the
    // state.
    Eigen::VectorXd r_i;
    Eigen::MatrixXd H_x;
    Eigen::MatrixXd H_f;
    Eigen::MatrixXd R_i;

    Eigen::MatrixXd subH_f;

    // get the landmark parameters.
    uint64_t hpbid = mapPoint.id;
    auto idPos = std::find_if(
        orderedLandmarks_.begin(), orderedLandmarks_.end(),
        [hpbid](const PointLandmark &x) {
          return x.id() == hpbid;
        });
    OKVIS_ASSERT_TRUE(Exception, idPos != orderedLandmarks_.end(),
                      "The tracked landmark " << hpbid << " is not in the state vector.");
    size_t covPtId = std::distance(orderedLandmarks_.begin(), idPos);

    bool isValidJacobian = slamFeatureJacobian(mapPoint, *idPos, H_x, r_i, R_i, subH_f);
    if (!isValidJacobian) {
      mapPoint.setMeasurementFate(
          FeatureTrackStatus::kComputingJacobiansFailed);
      continue;
    }

    H_f.resize(subH_f.rows(), 3 * orderedLandmarks_.size());
    H_f.setZero();
    H_f.block(0, covPtId * 3, subH_f.rows(), subH_f.cols()) = subH_f;

    Eigen::MatrixXd H_xf(H_x.rows(), H_x.cols() + H_f.cols());
    H_xf.leftCols(H_x.cols()) = H_x;
    H_xf.rightCols(H_f.cols()) = H_f;
    if (!FilterHelper::gatingTest(H_xf, r_i, R_i, variableCov2, estimatorOptions_.useMahalanobisGating)) {
      mapPoint.setMeasurementFate(FeatureTrackStatus::kPotentialOutlier);
      continue;
    }
    mapPoint.setMeasurementFate(FeatureTrackStatus::kSuccessful);
    vr_i.push_back(r_i);
    vH_x.push_back(H_x);
    vH_f.push_back(H_f);
    vR_i.push_back(R_i);
    numSlamObservations += r_i.size();
  }
  VLOG(1) << "Used #MSCKF landmarks " << numMsckfLandmarks << " out of "
          << msckfLandmarks.size() << " candidates. "
          << "Used #observation rows " << numSlamObservations
          << " out of #SLAM landmarks " << slamLandmarks.size();
  // update with MSCKF features
  if (dimH_o[0] > 0) {
    Eigen::MatrixXd H_o(dimH_o[0], dimH_o[1]);
    Eigen::Matrix<double, Eigen::Dynamic, 1> r_o(dimH_o[0], 1);
    Eigen::MatrixXd R_o = Eigen::MatrixXd::Zero(dimH_o[0], dimH_o[0]);
    FilterHelper::stackJacobianAndResidual(vH_o, vr_o, vR_o, &H_o, &r_o, &R_o);
    Eigen::MatrixXd T_H, R_q;  // residual, Jacobian, and noise covariance after projecting to the column space of H_o.
    Eigen::Matrix<double, -1, 1> r_q;
    FilterHelper::shrinkResidual(H_o, r_o, R_o, &T_H, &r_q, &R_q);

    DefaultEkfUpdater updater(covariance_, navAndImuParamsDim, dimH_o[1]);
    computeKalmanGainTimer.start();
    Eigen::Matrix<double, Eigen::Dynamic, 1> deltaX =
        updater.computeCorrection(T_H, r_q, R_q);
    computeKalmanGainTimer.stop();
    updateStatesTimer.start();
    updateStates(deltaX);
    updateStatesTimer.stop();
    updateCovarianceTimer.start();
    updater.updateCovariance(&covariance_);
    // Ensure the duplicate rows for the same variable are the same.
//    int latestVelocityIndex = startIndexOfClonedStatesFast() + 9 * statesMap_.size() - 3;
//    int covDim = covariance_.rows();
//    covariance_.block(6, 0, 3, covDim) = (covariance_.block(6, 0, 3, covDim) + covariance_.block(latestVelocityIndex, 0, 3, covDim)) * 0.5;
//    covariance_.block(latestVelocityIndex, 0, 3, covDim) = covariance_.block(6, 0, 3, covDim);

//    covariance_.block(0, 6, covDim, 3) = (covariance_.block(0, 6, covDim, 3) + covariance_.block(0, latestVelocityIndex, covDim, 3)) * 0.5;
//    covariance_.block(0, latestVelocityIndex, covDim, 3) = covariance_.block(0, 6, covDim, 3);
    updateCovarianceTimer.stop();
  }

  // update with SLAM features
  if (numSlamObservations) {
    const size_t numPointStates = 3 * orderedLandmarks_.size();
    Eigen::MatrixXd H_all(numSlamObservations, numCamPosePointStates);
    H_all.block(0, numCamPosePointStates - numPointStates, numSlamObservations, numPointStates).setZero();
    Eigen::VectorXd r_all(numSlamObservations);
    Eigen::MatrixXd R_all = Eigen::MatrixXd::Zero(numSlamObservations, numSlamObservations);
    size_t startRow = 0u;
    for (size_t jack = 0u; jack < vr_i.size(); ++jack) {
      int blockRows = vr_i[jack].rows();
      H_all.block(startRow, 0, blockRows, numCamPosePointStates - numPointStates) =
          vH_x[jack];
      H_all.block(startRow, numCamPosePointStates - numPointStates, blockRows,
                  numPointStates) = vH_f[jack];
      r_all.segment(startRow, blockRows) = vr_i[jack];
      R_all.block(startRow, startRow, blockRows, blockRows) = vR_i[jack];
      startRow += blockRows;
    }

    DefaultEkfUpdater updater(covariance_, navAndImuParamsDim, numCamPosePointStates);
    computeKalmanGainTimer.start();
    Eigen::Matrix<double, Eigen::Dynamic, 1> deltaX =
        updater.computeCorrection(H_all, r_all, R_all);
    computeKalmanGainTimer.stop();
    updateStatesTimer.start();
    updateStates(deltaX);
    updateStatesTimer.stop();
    updateCovarianceTimer.start();
    updater.updateCovariance(&covariance_);
    updateCovarianceTimer.stop();
  }

  // initialize SLAM features and update state
  initializeLandmarksInFilter();

  // And update landmark positions which is only necessary when
  // (1) landmark coordinates are used to predict the points projection in
  // new frames OR (2) to visualize the points.
  for (auto it = landmarksMap_.begin(); it != landmarksMap_.end(); ++it) {
    if (it->second.inState()) {
      // SLAM features
      it->second.quality = 1.0;
      uint64_t toFind = it->first;
      auto landmarkIter = std::find_if(
          orderedLandmarks_.begin(), orderedLandmarks_.end(),
          [toFind](const PointLandmark &x) {
            return x.id() == toFind;
          });
      if (it->second.anchorStateId == 0u) {
        it->second.pointHomog = landmarkIter->estimate();
      } else {
        it->second.pointHomog = anchoredInverseDepthToWorldCoordinates(
            landmarkIter->estimate(), it->second.anchorStateId,
            it->second.anchorCameraId);
      }
      double depth = it->second.pointHomog[2];
      if (depth < 1e-6) {
        it->second.quality = 0.0;
      }
      it->second.setInitialized(true);
    } else {  // update landmark positions for visualization.
      constexpr bool showPrematureLandmarks = false;
      if (showPrematureLandmarks) {
        if (it->second.observations.size() < 3u) {
          continue;
        }

        Eigen::AlignedVector<Eigen::Vector2d> obsInPixel;
        std::vector<uint64_t> frameIds;
        std::vector<double> keypointNoises;

        swift_vio::PointLandmark pointLandmark(
            it->first,
            okvis::ceres::HomogeneousPointLocalParameterization::kModelId,
            &homogeneousLandmarkParamization_);
        swift_vio::PointSharedData psd;
        swift_vio::TriangulationStatus status =
            triangulateMapPoint(it->second, obsInPixel, pointLandmark,
                                keypointNoises, &psd, nullptr, false);
        if (status.triangulationOk) {
          it->second.quality = 1.0;
          it->second.pointHomog = pointLandmark.estimate();
        } else {
          it->second.quality = 0.0;
        }
      }
    }
  }
}

void HybridFilter::initializeLandmarksInFilter() {
  updateLandmarksTimer.start();
  Eigen::Matrix<double, Eigen::Dynamic, 1> r_i;
  Eigen::MatrixXd H_i;
  Eigen::MatrixXd R_i;
  Eigen::Matrix<double, Eigen::Dynamic, 3> H_fi;
  Eigen::MatrixXd Q2;  // nullspace of H_fi
  Eigen::MatrixXd Q1;  // column space of H_fi

  Eigen::Matrix<double, Eigen::Dynamic, 1> z_o;
  Eigen::MatrixXd H_o;
  Eigen::MatrixXd R_o;

  Eigen::AlignedVector<Eigen::VectorXd> vz_1;
  Eigen::AlignedVector<Eigen::VectorXd> vz_o;
  Eigen::AlignedVector<Eigen::Matrix<double, 3, -1>> vH_1;
  Eigen::AlignedVector<Eigen::Matrix3d> vH_2;
  Eigen::AlignedVector<Eigen::Matrix3d> vR_1;

  Eigen::AlignedVector<Eigen::MatrixXd> vH_o;  // Each entry has a size say (2n-3)x(13+9m),
  // where n is the number of observations, and m is the number of cloned state
  // variables in the sliding window.
  Eigen::AlignedVector<Eigen::MatrixXd> vR_o;  // Each entry has a size (2n-3)x(2n-3).

  size_t totalObsDim = 0u;  // Total dimensions of all features' observations.
  const uint64_t currFrameId = currentFrameId();
  size_t navAndImuParamsDim = navStateAndImuParamsMinimalDim();
  size_t numCamPosePointStates = cameraParamPoseAndLandmarkMinimalDim();
  const size_t numCamPoseStates = numCamPosePointStates - 3 * orderedLandmarks_.size();
  Eigen::MatrixXd variableCov = covariance_.block(
      navAndImuParamsDim, navAndImuParamsDim, numCamPoseStates,
      numCamPoseStates); // covariance of camera and pose copy states

  int capacity = pointLandmarkOptions_.maxInStateLandmarks - (int)(orderedLandmarks_.size());
  int numQualified = 0;
  std::vector<PointLandmark> landmarksToAdd;
  landmarksToAdd.reserve(16);
  for (okvis::PointMap::iterator pit = landmarksMap_.begin();
       pit != landmarksMap_.end(); ++pit) {
    if (pit->second.measurementType() == FeatureTrackStatus::kSlamInitialization) {
      if (capacity <= numQualified) {
        pit->second.setMeasurementFate(FeatureTrackStatus::kLeftOver);
        continue;
      }
      swift_vio::PointLandmark pointLandmark(
          pit->first, pointLandmarkOptions_.landmarkModelId,
          landmarkParamizationPtr_.get());
      std::shared_ptr<swift_vio::PointSharedData> pointSharedData(new swift_vio::PointSharedData());
      FeatureJacobianStatus jacStatus =
          featureJacobian(pit->second, &pointLandmark, pointSharedData.get(), H_i, r_i, R_i, &H_fi);
      if (!jacStatus.successful || jacStatus.triangulationStatus.raysParallel) {
        // We do not initialize points at infinity to the state vector which causes numerical problems.
        pit->second.setMeasurementFate(
            FeatureTrackStatus::kComputingJacobiansFailed);
        continue;
      }

      // jhuai: We assume that H_fi has full column rank. That is, the landmark is well observed.
      vio::leftNullspaceAndColumnSpace(H_fi, &Q2, &Q1);
      z_o = Q2.transpose() * r_i;
      H_o = Q2.transpose() * H_i;
      R_o = Q2.transpose() * R_i * Q2;

      if (!FilterHelper::gatingTest(H_o, z_o, R_o, variableCov, estimatorOptions_.useMahalanobisGating)) {
        pit->second.setMeasurementFate(FeatureTrackStatus::kPotentialOutlier);
        continue;
      }

      if (pointLandmarkOptions_.landmarkModelId ==
          swift_vio::InverseDepthParameterization::kModelId) {
        // use the earliest camera frame as the anchor image.
        int anchorCameraId = -1;
        for (auto observationIter = pit->second.observations.rbegin();
             observationIter != pit->second.observations.rend();
             ++observationIter) {
          if (observationIter->first.frameId == currFrameId) {
            anchorCameraId = observationIter->first.cameraIndex;
          } else {
            break;
          }
        }
        OKVIS_ASSERT_NE(Exception, anchorCameraId, -1,
                        "Anchor image not found!");
        pit->second.anchorStateId = currFrameId;
        pit->second.anchorCameraId = anchorCameraId;
        OKVIS_ASSERT_EQ(Exception, currFrameId, pointSharedData->anchorIds()[0].frameId_, "Jacobian is computed using different anchor nframe!");
        OKVIS_ASSERT_EQ(Exception, anchorCameraId, (int)(pointSharedData->anchorIds()[0].cameraIndex_), "Jacobian is computed using different anchor camera!");
      }

      pit->second.setInState(true);
      pit->second.setMeasurementFate(FeatureTrackStatus::kSuccessful);
      ++numQualified;
      landmarksToAdd.emplace_back(pointLandmark);

      vz_1.push_back(Q1.transpose() * r_i);
      vz_o.push_back(z_o);
      vH_1.push_back(Q1.transpose() * H_i);
      vH_2.push_back(Q1.transpose() * H_fi);
      vH_o.push_back(H_o);
      vR_o.push_back(R_o);
      vR_1.push_back(Q1.transpose() * R_i * Q1);
      totalObsDim += H_i.rows();
    }
  }

  // augment and update the covariance matrix.
  size_t nNewFeatures = landmarksToAdd.size();
//  LOG(INFO) << "Initializing " << nNewFeatures << " landmarks into the state vector of "
//            << orderedLandmarks_.size() << " landmarks!";
  if (nNewFeatures) {
    Eigen::MatrixXd H_o(totalObsDim - 3 * nNewFeatures, numCamPoseStates);
    Eigen::MatrixXd H_1(3 * nNewFeatures, numCamPoseStates);
    Eigen::MatrixXd invH_2 =
        Eigen::MatrixXd::Zero(3 * nNewFeatures, 3 * nNewFeatures);
    Eigen::MatrixXd R_o = Eigen::MatrixXd::Zero(
        totalObsDim - 3 * nNewFeatures, totalObsDim - 3 * nNewFeatures);
    Eigen::MatrixXd R_1 =
        Eigen::MatrixXd::Zero(3 * nNewFeatures, 3 * nNewFeatures);
    Eigen::Matrix<double, Eigen::Dynamic, 1> z_1(nNewFeatures * 3, 1);
    Eigen::Matrix<double, Eigen::Dynamic, 1> z_o(
        totalObsDim - nNewFeatures * 3, 1);

    size_t startRow = 0u;
    for (size_t featureIndex = 0u; featureIndex < nNewFeatures; ++featureIndex) {
      H_o.block(startRow, 0, vH_o[featureIndex].rows(), numCamPoseStates) =
          vH_o[featureIndex];
      H_1.block(3 * featureIndex, 0, 3, numCamPoseStates) = vH_1[featureIndex];
      invH_2.block<3, 3>(3 * featureIndex, 3 * featureIndex) =
          vH_2[featureIndex].inverse();
      R_o.block(startRow, startRow, vH_o[featureIndex].rows(),
                vH_o[featureIndex].rows()) = vR_o[featureIndex];
      R_1.block<3, 3>(3 * featureIndex, 3 * featureIndex) = vR_1[featureIndex];
      z_1.segment<3>(3 * featureIndex) = vz_1[featureIndex];
      z_o.segment(startRow, vH_o[featureIndex].rows()) = vz_o[featureIndex];
      startRow += vH_o[featureIndex].rows();
    }

    // initialize features into the state vector with z_1, R_1, H_1, H_2.
    // also correct the landmark parameters
    updateCovarianceTimer.start();
    int covDim = covariance_.rows();
    Eigen::MatrixXd Paug(covDim + nNewFeatures * 3,
                         covDim + nNewFeatures * 3);
    Paug.topLeftCorner(covDim, covDim) = covariance_;
    Eigen::MatrixXd invH2H1 = invH_2 * H_1;
    Paug.block(covDim, 0, 3 * nNewFeatures, covDim) =
        -invH2H1 * Paug.block(navAndImuParamsDim, 0,
                              numCamPoseStates, covDim);
    Paug.block(0, covDim, covDim, 3 * nNewFeatures) =
        Paug.block(covDim, 0, 3 * nNewFeatures, covDim).transpose();
    Paug.bottomRightCorner(3 * nNewFeatures, 3 * nNewFeatures) =
        -Paug.block(covDim, navAndImuParamsDim,
                    3 * nNewFeatures, numCamPoseStates) *
            invH2H1.transpose() +
        invH_2 * R_1 * invH_2.transpose();
    covariance_ = Paug;
    updateCovarianceTimer.stop();

    Eigen::Matrix<double, Eigen::Dynamic, 1> deltaLandmarks = invH_2 * z_1;
    for (size_t j = 0u; j < nNewFeatures; ++j) {
      landmarksToAdd[j].Plus(deltaLandmarks.data() + j * 3);
    }

    orderedLandmarks_.insert(orderedLandmarks_.end(), landmarksToAdd.begin(),
                       landmarksToAdd.end());

    // For now, we add homogeneous point parameter block to satisfy setLandmark
    // which potentially needs point blocks to be registered in the map.
    // This would be unnecessary if the frontend refers to the backendInterface
    // instead of the concrete EstimatorBase class.
    for (auto landmark : landmarksToAdd) {
      uint64_t landmarkId = landmark.id();
      const okvis::MapPoint &mp = landmarksMap_.at(landmarkId);
      Eigen::Vector4d hpW;
      if (mp.anchorStateId == 0u) {
        hpW = landmark.estimate();
      } else {
        hpW = anchoredInverseDepthToWorldCoordinates(
            landmark.estimate(), mp.anchorStateId, mp.anchorCameraId);
      }
      std::shared_ptr<okvis::ceres::HomogeneousPointParameterBlock>
          pointParameterBlock(
              new okvis::ceres::HomogeneousPointParameterBlock(hpW, landmark.id()));
      if (!mapPtr_->addParameterBlock(pointParameterBlock,
                                      okvis::ceres::Map::HomogeneousPoint)) {
//        LOG(WARNING) << "Failed to add block for landmark " << landmark.id()
//                     << ". This is OK at the start!";
        continue;
      }
    }

    // update the state vector with z_o, R_o, H_o.
    DefaultEkfUpdater updater(covariance_, navAndImuParamsDim, numCamPoseStates);
    computeKalmanGainTimer.start();
    Eigen::Matrix<double, Eigen::Dynamic, 1> deltaX =
        updater.computeCorrection(H_o, z_o, R_o);
    computeKalmanGainTimer.stop();
    updateStatesTimer.start();
    updateStates(deltaX);
    updateStatesTimer.stop();
    updateCovarianceTimer.start();
    updater.updateCovariance(&covariance_);
    updateCovarianceTimer.stop();

    if (pointLandmarkOptions_.landmarkModelId ==
            okvis::ceres::HomogeneousPointLocalParameterization::kModelId &&
        FLAGS_use_first_estimate) {
      for (size_t j = 0u; j < nNewFeatures; ++j) {
        landmarksToAdd[j].fixLinPoint();
      }
    }
  }
  updateLandmarksTimer.stop();
}

uint64_t HybridFilter::mergeTwoLandmarks(uint64_t lmIdA, uint64_t lmIdB) {
  // jhuai: We simply remove the covariance entries for the removed landmark.
  uint64_t removedLandmark = EstimatorBase::mergeTwoLandmarks(lmIdA, lmIdB);
  if (hasLandmarkParameterBlock(removedLandmark)) {
    decimateCovarianceForLandmarks({removedLandmark});
  }
  return lmIdA;
}

size_t HybridFilter::gatherMapPointObservations(
    const okvis::MapPoint& mp,
    swift_vio::PointSharedData* pointDataPtr,
    std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>*
        obsDirections,
    std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>>*
        obsInPixel,
    std::vector<double>* imageNoiseStd,
    std::vector<std::pair<uint64_t, int>>* orderedBadFrameIds,
    RetrieveObsSeqType seqType) const {
  obsDirections->clear();
  obsInPixel->clear();
  imageNoiseStd->clear();
  const std::map<okvis::KeypointIdentifier, uint64_t>* observations =
      &mp.observations;
  std::map<okvis::KeypointIdentifier, uint64_t> obsPair;
  std::map<okvis::KeypointIdentifier, uint64_t>::const_reverse_iterator riter =
      mp.observations.rbegin();
  std::map<okvis::KeypointIdentifier, uint64_t>::const_reverse_iterator
      second_riter = ++mp.observations.rbegin();

  switch (seqType) {
  case HEAD_TAIL:
      obsPair[observations->begin()->first] = observations->begin()->second;
      obsPair[riter->first] = riter->second;
      observations = &obsPair;
      break;
  case LATEST_TWO:
      obsPair[riter->first] = riter->second;
      obsPair[second_riter->first] = second_riter->second;
      observations = &obsPair;
      break;
  case ENTIRE_TRACK:
  default:
      break;
  }

  for (auto itObs = observations->begin(), iteObs = observations->end();
       itObs != iteObs; ++itObs) {
    uint64_t poseId = itObs->first.frameId;
    Eigen::Vector2d measurement;
    auto multiFrameIter = multiFramePtrMap_.find(poseId);
//    OKVIS_ASSERT_TRUE(Exception, multiFrameIter != multiFramePtrMap_.end(), "multiframe not found");
    okvis::MultiFramePtr multiFramePtr = multiFrameIter->second;
    multiFramePtr->getKeypoint(itObs->first.cameraIndex,
                               itObs->first.keypointIndex, measurement);
    okvis::Time imageTimestamp = multiFramePtr->timestamp(itObs->first.cameraIndex);
    // use the latest estimates for camera intrinsic parameters
    Eigen::Vector3d backProjectionDirection;
    std::shared_ptr<const okvis::cameras::CameraBase> cameraGeometry =
        cameraRig_.cameraGeometry(itObs->first.cameraIndex);
    bool validDirection = cameraGeometry->backProject(measurement, &backProjectionDirection);
    if (!validDirection) {
        orderedBadFrameIds->emplace_back(poseId, itObs->first.cameraIndex);
        continue;
    }
    obsDirections->push_back(backProjectionDirection);

    obsInPixel->push_back(measurement);

    double kpSize = 1.0;
    multiFramePtr->getKeypointSize(itObs->first.cameraIndex,
                                   itObs->first.keypointIndex, kpSize);

    imageNoiseStd->push_back(kpSize / 8);
    imageNoiseStd->push_back(kpSize / 8);

    std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr;
    getGlobalStateParameterBlockPtr(poseId, GlobalStates::T_WS, parameterBlockPtr);
    uint32_t imageHeight = cameraGeometry->imageHeight();
    double kpN = measurement[1] / imageHeight - 0.5;
    pointDataPtr->addKeypointObservation(
          itObs->first, std::dynamic_pointer_cast<const okvis::ceres::PoseParameterBlock>(parameterBlockPtr),
          kpN, imageTimestamp);
  }
  return pointDataPtr->numObservations();
}

void HybridFilter::propagatePoseAndVelocityForMapPoint(
    swift_vio::PointSharedData* pointDataPtr) const {
  std::vector<std::pair<uint64_t, size_t>> frameIds = pointDataPtr->frameIds();
  int observationIndex = 0;
  for (const std::pair<uint64_t, size_t>& frameAndCameraIndex : frameIds) {
    uint64_t frameId = frameAndCameraIndex.first;
    auto statesIter = statesMap_.find(frameId);
    pointDataPtr->setImuInfo(observationIndex, statesIter->second.timestamp,
                             statesIter->second.imuReadingWindow);

    std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr;
    const int imuIdx = 0;
    getSensorStateParameterBlockPtr(frameId, imuIdx, SensorStates::Imu,
                                    ImuSensorStates::SpeedAndBias,
                                    parameterBlockPtr);
    pointDataPtr->setVelocityAndBiasParameterBlockPtr(observationIndex,
                                                      parameterBlockPtr);
    ++observationIndex;
  }

  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
      cameraDelayParameterPtrs;
  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
      cameraReadoutTimeParameterPtrs;
  getCameraTimeParameterPtrs(&cameraDelayParameterPtrs,
                             &cameraReadoutTimeParameterPtrs);
  pointDataPtr->setCameraTimeParameterPtrs(cameraDelayParameterPtrs,
                                           cameraReadoutTimeParameterPtrs);

  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
      imuAugmentedParameterPtrs = getImuAugmentedParameterPtrs(statesMap_.rbegin()->first, 0);
  pointDataPtr->setImuAugmentedParameterPtrs(imuAugmentedParameterPtrs,
                                             imuParametersVec_.at(0));
  pointDataPtr->computePoseAndVelocityAtObservation();
}

swift_vio::TriangulationStatus HybridFilter::triangulateMapPoint(
    const okvis::MapPoint& mp,
    std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>>&
        obsInPixel,
    swift_vio::PointLandmark& pointLandmark,
    std::vector<double>& imageNoiseStd,
    swift_vio::PointSharedData* pointDataPtr,
    std::vector<uint64_t>* orderedCulledFrameIds,
    bool checkDisparity) const {
  triangulateTimer.start();

  // each entry is undistorted coordinates in image plane at
  // z=1 in the specific camera frame, [\bar{x},\bar{y},1]
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>
      obsDirections;
  std::vector<std::pair<uint64_t, int>> badObservationIdentifiers;
  size_t numObs = gatherMapPointObservations(
      mp, pointDataPtr, &obsDirections, &obsInPixel,
      &imageNoiseStd, &badObservationIdentifiers);

  swift_vio::TriangulationStatus status;
  if (numObs < pointLandmarkOptions_.minTrackLengthForMsckf) {
      triangulateTimer.stop();
      status.lackObservations = true;
      return status;
  }

  propagatePoseAndVelocityForMapPoint(pointDataPtr);

  std::vector<okvis::kinematics::Transformation,
              Eigen::aligned_allocator<okvis::kinematics::Transformation>>
      T_WSs = pointDataPtr->poseAtObservationList();

  std::vector<size_t> camIndices = pointDataPtr->cameraIndexList();
  size_t numCameras = cameraRig_.numCameras();
  Eigen::AlignedVector<okvis::kinematics::Transformation> T_BCs;
  T_BCs.reserve(numCameras);
  for (size_t j = 0u; j < numCameras; ++j) {
    T_BCs.push_back(cameraRig_.getCameraExtrinsic(j));
  }
  if (checkDisparity) {
    if (hasLowDisparity(obsDirections, T_WSs, T_BCs, camIndices)) {
      triangulateTimer.stop();
      status.raysParallel = true;
      return status;
    }
  }

  std::vector<std::pair<uint64_t, size_t>> frameIds = pointDataPtr->frameIds();
  std::vector<AnchorFrameIdentifier> anchorIds;

  if (orderedCulledFrameIds) {
    swift_vio::eraseBadObservations(badObservationIdentifiers, orderedCulledFrameIds);
    if (orderedCulledFrameIds->size() < minCulledFrames_) {
      triangulateTimer.stop();
      status.lackObservations = true;
      return status;
    }
    swift_vio::decideAnchors(frameIds, *orderedCulledFrameIds, pointLandmark.modelId(),
                         &anchorIds);
  } else {
    swift_vio::decideAnchors(frameIds, pointLandmark.modelId(), &anchorIds);
  }
  pointDataPtr->setAnchors(anchorIds);
  std::vector<size_t> anchorSeqIds;
  anchorSeqIds.reserve(anchorIds.size());

  for (auto anchorId : anchorIds) {
    size_t anchorObsIndex = anchorId.observationIndex_;
    anchorSeqIds.push_back(anchorObsIndex);
  }

  std::vector<
      okvis::kinematics::Transformation,
      Eigen::aligned_allocator<okvis::kinematics::Transformation>> T_WCa_list;
  T_WCa_list.reserve(anchorIds.size());

  // anchor body frame is at the state epoch, so its pose does not depend on td and tr any more.
  for (auto anchorId : anchorIds) {
    size_t anchorObsIndex = anchorId.observationIndex_;
    okvis::kinematics::Transformation T_WB =
        pointDataPtr->poseParameterBlockPtr(anchorObsIndex)->estimate();
    T_WCa_list.push_back(T_WB * T_BCs[camIndices[anchorObsIndex]]);
  }

  status = pointLandmark.initialize(T_WSs, obsDirections, T_BCs, T_WCa_list,
                                    camIndices, anchorSeqIds);
  triangulateTimer.stop();
  return status;
}

bool HybridFilter::printStatesAndStdevs(std::ostream& stream, const Eigen::MatrixXd *covariance) const {
  uint64_t currentPoseId = statesMap_.rbegin()->first;
  printNavStateAndBiases(stream, currentPoseId);
  Eigen::Matrix<double, Eigen::Dynamic, 1> extraParams;
  getImuAugmentedStatesEstimate(statesMap_.rbegin()->first, 0u, &extraParams);
  if (extraParams.size() > 0) {
    stream << " " << extraParams.transpose().format(kSpaceInitFmt);
  }
  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    uint64_t id = statesMap_.rbegin()
                      ->second.global.at(GlobalStates::GravityDirection)
                      .id;
    Eigen::Vector3d gravity =
        std::static_pointer_cast<okvis::ceres::NormalVectorParameterBlock>(
            mapPtr_->parameterBlockPtr(id))
            ->estimate();
    gravity *= imuParametersVec_.at(0)->g;
    stream << " " << gravity.transpose().format(kSpaceInitFmt);
  }

  size_t numCameras = cameraRig_.numCameras();
  for (size_t camIdx = 0u; camIdx < numCameras; ++camIdx) {
    Eigen::VectorXd extrinsicParams;
    getVariableCameraExtrinsics(currentPoseId, camIdx, &extrinsicParams);
    stream << " " << extrinsicParams.transpose().format(kSpaceInitFmt);

    Eigen::VectorXd cameraParams;
    getVariableCameraIntrinsics(currentPoseId, camIdx, &cameraParams);
    stream << " " << cameraParams.transpose().format(kSpaceInitFmt);
  }

  const int stateDim = startIndexOfClonedStatesFast();
  Eigen::Matrix<double, Eigen::Dynamic, 1> variances;
  if (covariance) {
    variances = covariance->topLeftCorner(stateDim, stateDim).diagonal();
  } else {
    variances = covariance_.topLeftCorner(stateDim, stateDim).diagonal();
  }
  stream << " " << variances.cwiseSqrt().transpose().format(kSpaceInitFmt) << "\n";
  return true;
}

std::vector<std::string> HybridFilter::variableLabels() const {
  std::vector<std::string> variableList{
      "p_WB_W_x(m)",   "p_WB_W_y(m)",   "p_WB_W_z(m)",  "q_WB_x",
      "q_WB_y",        "q_WB_z",        "q_WB_w",       "v_WB_W_x(m/s)",
      "v_WB_W_y(m/s)", "v_WB_W_z(m/s)", "b_g_x(rad/s)", "b_g_y(rad/s)",
      "b_g_z(rad/s)",  "b_a_x(m/s^2)",  "b_a_y(m/s^2)", "b_a_z(m/s^2)"};

  std::vector<std::string> imuParameterNames;
  ImuModelToAugmentedDimensionLabels(
      ImuModelNameToId(imuParametersVec_.at(0)->model_name), &imuParameterNames);
  variableList.insert(variableList.end(), imuParameterNames.begin(),
                      imuParameterNames.end());
  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    variableList.push_back("Gravity_x");
    variableList.push_back("Gravity_y");
    variableList.push_back("Gravity_z");
  }

  std::vector<std::string> camParameterNames = getCameraParamLabels();
  variableList.insert(variableList.end(), camParameterNames.begin(),
                      camParameterNames.end());
  return variableList;
}

std::vector<std::string> HybridFilter::perturbationLabels() const {
  std::vector<std::string> minVarList{
      "p_WB_W_x(m)",   "p_WB_W_y(m)",
      "p_WB_W_z(m)",    "theta_WB_x",        "theta_WB_y",        "theta_WB_z",
      "v_WB_W_x(m/s)", "v_WB_W_y(m/s)", "v_WB_W_z(m/s)",
      "b_g_x(rad/s)",   "b_g_y(rad/s)",  "b_g_z(rad/s)",  "b_a_x(m/s^2)",
      "b_a_y(m/s^2)",   "b_a_z(m/s^2)"};

  std::vector<std::string> imuParameterNames;
  ImuModelToAugmentedDimensionLabels(
      ImuModelNameToId(imuParametersVec_.at(0)->model_name), &imuParameterNames);
  minVarList.insert(minVarList.end(), imuParameterNames.begin(),
                      imuParameterNames.end());
  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    minVarList.push_back("delta_gx");
    minVarList.push_back("delta_gy");
  }

  std::vector<std::string> camParameterNames = getCameraParamLabels(true);
  minVarList.insert(minVarList.end(), camParameterNames.begin(),
                    camParameterNames.end());
  return minVarList;
}

void HybridFilter::printTrackLengthHistogram(std::ostream &stream) const {
  stream << "Track length histogram in one test with bins 0, 1, 2...\n";
  for (size_t bin = 0u; bin < mTrackLengthAccumulator.size(); ++bin) {
    stream << bin << "\t";
  }
  stream << std::endl;
  for (auto it = mTrackLengthAccumulator.begin();
       it != mTrackLengthAccumulator.end(); ++it) {
    stream << *it << "\t";
  }
  stream << std::endl;
}

void HybridFilter::getVariableCameraIntrinsics(uint64_t poseId, size_t camIdx,
    Eigen::Matrix<double, Eigen::Dynamic, 1> *cameraParams) const {
  Eigen::VectorXd projectionIntrinsics;
  Eigen::VectorXd distortionCoeffs;
  if (!cameraNoiseParametersVec_.at(camIdx).isIntrinsicsFixed()) {
    getSensorStateEstimateAs<okvis::ceres::EuclideanParamBlock>(
        poseId, camIdx, SensorStates::Camera,
        okvis::EstimatorBase::CameraSensorStates::Intrinsics, projectionIntrinsics);
    getSensorStateEstimateAs<okvis::ceres::EuclideanParamBlock>(
        poseId, camIdx, SensorStates::Camera,
        okvis::EstimatorBase::CameraSensorStates::Distortion, distortionCoeffs);
  }
  cameraParams->resize(
      projectionIntrinsics.size() + distortionCoeffs.size() + 2, 1);
  cameraParams->head(projectionIntrinsics.size()) = projectionIntrinsics;
  cameraParams->segment(projectionIntrinsics.size(), distortionCoeffs.size()) =
      distortionCoeffs;
  double tdEstimate(0), trEstimate(0);
  getSensorStateEstimateAs<okvis::ceres::CameraTimeParamBlock>(
      poseId, camIdx, SensorStates::Camera,
      okvis::EstimatorBase::CameraSensorStates::TD, tdEstimate);
  getSensorStateEstimateAs<okvis::ceres::CameraTimeParamBlock>(
      poseId, camIdx, SensorStates::Camera,
      okvis::EstimatorBase::CameraSensorStates::TR, trEstimate);
  cameraParams->tail<2>() = Eigen::Vector2d(tdEstimate, trEstimate);
}

void HybridFilter::getCameraTimeParameterPtrs(
    std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
        *cameraDelayParameterPtrs,
    std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
        *cameraReadoutTimeParameterPtrs) const {
  size_t numCameras = cameraRig_.numCameras();
  cameraDelayParameterPtrs->reserve(numCameras);
  cameraReadoutTimeParameterPtrs->reserve(numCameras);

  const States& oneState = statesMap_.rbegin()->second;
  for (size_t camIdx = 0u; camIdx < numCameras; ++camIdx) {
    uint64_t tdId = oneState.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TD)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> tdParamBlockPtr =
        mapPtr_->parameterBlockPtr(tdId);
    uint64_t trId = oneState.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TR)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> trParamBlockPtr =
        mapPtr_->parameterBlockPtr(trId);
    cameraDelayParameterPtrs->push_back(tdParamBlockPtr);
    cameraReadoutTimeParameterPtrs->push_back(trParamBlockPtr);
  }
}

std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
HybridFilter::getImuAugmentedParameterPtrs(uint64_t poseId, size_t imuIdx) const {
  int imuModelId = imuRig_.getModelId(imuIdx);
  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
      imuParameterPtrs;
  const States currentState = statesMap_.at(poseId);
  switch (imuModelId) {
    case Imu_BG_BA::kModelId:
      break;
    case Imu_BG_BA_TG_TS_TA::kModelId: {
      imuParameterPtrs.reserve(3);

      uint64_t TGId = currentState.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TG)
                          .id;
      imuParameterPtrs.push_back(mapPtr_->parameterBlockPtr(TGId));
      uint64_t TSId = currentState.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TS)
                          .id;
      imuParameterPtrs.push_back(mapPtr_->parameterBlockPtr(TSId));

      uint64_t TAId = currentState.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TA)
                          .id;
      imuParameterPtrs.push_back(mapPtr_->parameterBlockPtr(TAId));
    } break;
    default:
      LOG(WARNING) << "Imu Augmented parameter ptrs not implemented for model "
                   << imuModelId;
      break;
  }
  return imuParameterPtrs;
}

void HybridFilter::getImuAugmentedStatesEstimate(
    uint64_t poseId, size_t imuId,
    Eigen::Matrix<double, Eigen::Dynamic, 1>* extraParams) const {
  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>> imuAugmentedParamPtrs =
      getImuAugmentedParameterPtrs(poseId, imuId);
  swift_vio::getImuAugmentedStatesEstimate(imuAugmentedParamPtrs, extraParams, imuRig_.getModelId(imuId));
}

bool HybridFilter::getStateStd(
    Eigen::Matrix<double, Eigen::Dynamic, 1>* stateStd) const {
  const int dim = startIndexOfClonedStatesFast();
  *stateStd = covariance_.topLeftCorner(dim, dim).diagonal().cwiseSqrt();
  return true;
}

Eigen::VectorXd HybridFilter::getDesiredImuAugmentedParamStdevs() const {
  Eigen::VectorXd desiredImuIntrinsicStdevs;
  ImuModelToAugmentedDesiredStdevs(
      ImuModelNameToId(imuParametersVec_.at(0)->model_name),
      &desiredImuIntrinsicStdevs);
  return desiredImuIntrinsicStdevs;
}

Eigen::VectorXd HybridFilter::getDesiredCameraParamStdevs() const {
  Eigen::VectorXd desiredCameraParamStdevs;
  desiredCameraParamStdevs.resize(minimalDimOfAllCameraParams());
  int index = 0;
  size_t numCameras = cameraNoiseParametersVec_.size();
  for (size_t j = 0u; j < numCameras; ++j) {
    if (!cameraNoiseParametersVec_.at(j).isExtrinsicsFixed()) {
      Eigen::VectorXd camExtrinsicStdevs;
      ExtrinsicRepToDesiredStdevs(cameraRig_.getExtrinsicRepId(j),
                                    &camExtrinsicStdevs);
      desiredCameraParamStdevs.segment(index, camExtrinsicStdevs.size()) =
          camExtrinsicStdevs;
      index += camExtrinsicStdevs.size();
    }

    if (!cameraNoiseParametersVec_.at(j).isIntrinsicsFixed()) {
      Eigen::VectorXd camProjectionIntrinsicStdevs;
      ProjIntrinsicRepToDesiredStdevs(cameraRig_.getProjectionIntrinsicRepId(j),
                                   &camProjectionIntrinsicStdevs);
      Eigen::VectorXd camDistortionStdevs;
      swift_vio::DistortionTypeToDesiredStdevs(
          cameraRig_.distortionType(j), &camDistortionStdevs);

      desiredCameraParamStdevs.segment(index,
                                       camProjectionIntrinsicStdevs.size()) =
          camProjectionIntrinsicStdevs;
      index += camProjectionIntrinsicStdevs.size();
      desiredCameraParamStdevs.segment(index, camDistortionStdevs.size()) =
          camDistortionStdevs;
      index += camDistortionStdevs.size();
    }
    desiredCameraParamStdevs[index] = 1e-3;
    index++;
    desiredCameraParamStdevs[index] = 1e-3;
    index++;
  }
  return desiredCameraParamStdevs;
}

std::vector<std::string> HybridFilter::getCameraParamLabels(bool minimal) const {
  std::vector<std::string> cameraParamLabels;
  size_t numCameras = cameraNoiseParametersVec_.size();
  for (size_t j = 0u; j < numCameras; ++j) {
    if (!cameraNoiseParametersVec_.at(j).isExtrinsicsFixed()) {
      std::vector<std::string> camExtrinsicLabels;
      if (minimal) {
        ExtrinsicRepToMinDimensionLabels(cameraRig_.getExtrinsicRepId(j),
                                           &camExtrinsicLabels);
      } else {
        ExtrinsicRepToDimensionLabels(cameraRig_.getExtrinsicRepId(j),
                                        &camExtrinsicLabels);
      }
      cameraParamLabels.insert(cameraParamLabels.end(),
                               camExtrinsicLabels.begin(),
                               camExtrinsicLabels.end());
    }

    if (!cameraNoiseParametersVec_.at(j).isIntrinsicsFixed()) {
      std::vector<std::string> camProjectionIntrinsicLabels;
      ProjIntrinsicRepToDimensionLabels(cameraRig_.getProjectionIntrinsicRepId(j),
                                     &camProjectionIntrinsicLabels);
      std::vector<std::string> camDistortionLabels;
      swift_vio::DistortionTypeToDimensionLabels(
          cameraRig_.distortionType(j), &camDistortionLabels);
      cameraParamLabels.insert(cameraParamLabels.end(),
                               camProjectionIntrinsicLabels.begin(),
                               camProjectionIntrinsicLabels.end());
      cameraParamLabels.insert(cameraParamLabels.end(),
                               camDistortionLabels.begin(),
                               camDistortionLabels.end());
    }
    cameraParamLabels.push_back("td[s]");
    cameraParamLabels.push_back("tr[s]");
  }
  return cameraParamLabels;
}

bool HybridFilter::getDesiredStdevs(Eigen::VectorXd *desiredStdevs) const {
  EstimatorBase::getDesiredStdevs(desiredStdevs);

  desiredStdevs->conservativeResize(startIndexOfClonedStates());
  Eigen::VectorXd desiredImuIntrinsicStdevs =
      getDesiredImuAugmentedParamStdevs();
  Eigen::VectorXd desiredCameraParamStdevs = getDesiredCameraParamStdevs();
  OKVIS_ASSERT_EQ(Exception,
                  (int)navStateAndImuParamsGravityMinDim() +
                      desiredCameraParamStdevs.size(),
                  desiredStdevs->size(), "Wrong stdev vector dimension!");
  desiredStdevs->segment(15, desiredImuIntrinsicStdevs.size()) =
      desiredImuIntrinsicStdevs;
  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    desiredStdevs->segment<2>(navStateAndImuParamsMinimalDim())
        .setConstant(0.01);
  }
  desiredStdevs->segment(navStateAndImuParamsGravityMinDim(),
                         desiredCameraParamStdevs.size()) =
      desiredCameraParamStdevs;
  return true;
}

bool HybridFilter::computeErrors(
    const okvis::kinematics::Transformation &ref_T_WS,
    const Eigen::Vector3d &ref_v_WS, const Eigen::Matrix<double, 6, 1> &biases,
    const okvis::ImuParameters &refImuParams,
    std::shared_ptr<const swift_vio::CameraRig> refCameraSystem,
    Eigen::VectorXd *errors) const {
  EstimatorBase::computeErrors(ref_T_WS, ref_v_WS, biases, refImuParams, refCameraSystem, errors);

  Eigen::VectorXd imuIntrinsicsError = imuRig_.computeImuAugmentedParamsError(0);

  std::map<uint64_t, States>::const_reverse_iterator lastElementIterator =
      statesMap_.rbegin();
  const States& currentState = lastElementIterator->second;
  Eigen::VectorXd cameraParamsError = computeCameraParamsError(currentState, refCameraSystem);

  errors->conservativeResize(startIndexOfClonedStates(), 1);
  OKVIS_ASSERT_EQ(Exception, (int)navStateAndImuParamsGravityMinDim() + cameraParamsError.size(),
                  errors->size(), "Wrong error vector dimension!");
  errors->segment(15, imuIntrinsicsError.size()) = imuIntrinsicsError;
  if (imuParametersVec_.at(0)->isGravityDirectionVariable()) {
    uint64_t gWId = statesMap_.rbegin()
                        ->second.global.at(GlobalStates::GravityDirection)
                        .id;
    std::shared_ptr<const okvis::ceres::NormalVectorParameterBlock>
        paramBlockPtr = std::static_pointer_cast<
            const okvis::ceres::NormalVectorParameterBlock>(
            mapPtr_->parameterBlockPtr(gWId));
    errors->segment<2>(navStateAndImuParamsMinimalDim()) =
        NormalVectorElement::boxMinus(refImuParams.gravityDirection(),
                                      paramBlockPtr->estimate()) *
        refImuParams.g;
  }

  errors->segment(navStateAndImuParamsGravityMinDim(),
                  cameraParamsError.size()) = cameraParamsError;
  return true;
}

Eigen::VectorXd HybridFilter::computeCameraParamsError(
    const States &currentState,
    std::shared_ptr<const CameraRig> refCameraSystem)
    const {
  okvis::kinematics::Transformation ref_T_BC0 = refCameraSystem->getCameraExtrinsic(0);
  int paramIndex = 0;
  Eigen::Matrix<double, -1, 1> cameraErrors(minimalDimOfAllCameraParams());
  for (size_t camIdx = 0u; camIdx < cameraRig_.numCameras(); ++camIdx) {
    if (!cameraNoiseParametersVec_.at(camIdx).isExtrinsicsFixed()) {
      int extrinsicRepId = cameraRig_.getExtrinsicRepId(camIdx);
      okvis::kinematics::Transformation ref_T_BCi =
          refCameraSystem->getCameraExtrinsic(camIdx);
      okvis::kinematics::Transformation ref_T_XCi;
      switch (extrinsicRepId) {
      case Extrinsic_p_C0C_q_C0C::kModelId:
        ref_T_XCi = ref_T_BC0.inverse() * ref_T_BCi;
        break;
      default:
        ref_T_XCi = ref_T_BCi;
        break;
      }

      uint64_t extrinsicId =
          currentState.sensors.at(SensorStates::Camera)
              .at(camIdx)
              .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
              .id;
      std::shared_ptr<okvis::ceres::PoseParameterBlock> extrinsicParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
              mapPtr_->parameterBlockPtr(extrinsicId));

      okvis::kinematics::Transformation T_XCi =
          extrinsicParamBlockPtr->estimate();

      int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDim(camIdx);
      Eigen::VectorXd delta(minExtrinsicDim);
      ExtrinsicRepOminus(extrinsicRepId, T_XCi.parameterPtr(),
                           ref_T_XCi.parameterPtr(), delta.data());
      cameraErrors.segment(paramIndex, minExtrinsicDim) = delta;
      paramIndex += minExtrinsicDim;
    }

    if (!cameraNoiseParametersVec_.at(camIdx).isIntrinsicsFixed()) {
      const int minProjectionIntrinsicDim = cameraRig_.getMinimalProjectionIntrinsicDim(camIdx);
      uint64_t intrinsicId =
          currentState.sensors.at(SensorStates::Camera)
              .at(camIdx)
              .at(okvis::EstimatorBase::CameraSensorStates::Intrinsics)
              .id;
      std::shared_ptr<okvis::ceres::EuclideanParamBlock>
          intrinsicParamBlockPtr =
              std::static_pointer_cast<okvis::ceres::EuclideanParamBlock>(
                  mapPtr_->parameterBlockPtr(intrinsicId));
      Eigen::VectorXd projectionIntrinsics = intrinsicParamBlockPtr->estimate();

      Eigen::VectorXd allIntrinsics;
      refCameraSystem->cameraGeometry(camIdx)->getIntrinsics(allIntrinsics);
      int projIntrinsicRepId = cameraRig_.getProjectionIntrinsicRepId(camIdx);

      Eigen::VectorXd refProjectionIntrinsics;
      ProjIntrinsicRepGlobalToLocal(projIntrinsicRepId, allIntrinsics,
                                 &refProjectionIntrinsics);
      cameraErrors.segment(paramIndex, minProjectionIntrinsicDim) = refProjectionIntrinsics - projectionIntrinsics;
      paramIndex += minProjectionIntrinsicDim;

      const int distortionDim = cameraRig_.getDistortionDim(camIdx);
      uint64_t distortionId =
          currentState.sensors.at(SensorStates::Camera)
              .at(camIdx)
              .at(okvis::EstimatorBase::CameraSensorStates::Distortion)
              .id;
      std::shared_ptr<okvis::ceres::EuclideanParamBlock>
          distortionParamBlockPtr =
              std::static_pointer_cast<okvis::ceres::EuclideanParamBlock>(
                  mapPtr_->parameterBlockPtr(distortionId));
      Eigen::VectorXd cameraDistortion = distortionParamBlockPtr->estimate();

      cameraErrors.segment(paramIndex, distortionDim) =
          allIntrinsics.tail(distortionDim) - cameraDistortion;
      paramIndex += distortionDim;
    }

    uint64_t tdId = currentState.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TD)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> tdParamBlockPtr =
        mapPtr_->parameterBlockPtr(tdId);
    cameraErrors[paramIndex] =
        refCameraSystem->cameraGeometry(camIdx)->imageDelay() -
            tdParamBlockPtr->parameters()[0];
    paramIndex += 1;

    uint64_t trId = currentState.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TR)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> trParamBlockPtr =
        mapPtr_->parameterBlockPtr(trId);
    cameraErrors[paramIndex] = refCameraSystem->cameraGeometry(camIdx)->readoutTime() -
            trParamBlockPtr->parameters()[0];
    paramIndex += 1;
  }
  return cameraErrors;
}

bool HybridFilter::getOdometryConstraintsForKeyframe(
    std::shared_ptr<LoopQueryKeyframeMessage> queryKeyframe) const {
  int j = 0;
  std::vector<std::shared_ptr<NeighborConstraintMessage>>&
      odometryConstraintList = queryKeyframe->odometryConstraintListMutable();
  odometryConstraintList.reserve(
      poseGraphOptions_.maxOdometryConstraintForAKeyframe);
  okvis::kinematics::Transformation T_WBr = queryKeyframe->T_WB_;
  auto kfCovIndexIter = statesMap_.find(queryKeyframe->id_);
  int cov_T_WBr_start = kfCovIndexIter->second.global.at(GlobalStates::T_WS).startIndexInCov;
  queryKeyframe->setCovariance(covariance_.block<6, 6>(cov_T_WBr_start, cov_T_WBr_start));
  auto riter = statesMap_.rbegin();
  for (++riter;  // skip the last frame which is queryKeyframe.
       riter != statesMap_.rend() && j < poseGraphOptions_.maxOdometryConstraintForAKeyframe;
       ++riter) {
    if (riter->second.isKeyframe) {
      okvis::kinematics::Transformation T_WBn;
      get_T_WS(riter->first, T_WBn);
      okvis::kinematics::Transformation T_BnBr = T_WBn.inverse() * T_WBr;
      std::shared_ptr<NeighborConstraintMessage> odometryConstraint(
          new NeighborConstraintMessage(
              riter->first, riter->second.timestamp, T_BnBr, T_WBn));
      odometryConstraint->core_.squareRootInfo_.setIdentity();

      auto poseCovIndexIter = statesMap_.find(riter->first);
      int cov_T_WBn_start =
          poseCovIndexIter->second.global.at(GlobalStates::T_WS)
              .startIndexInCov;

      odometryConstraint->cov_T_WB_ = covariance_.block<6, 6>(
            cov_T_WBn_start, cov_T_WBn_start);
      odometryConstraint->cov_T_WBr_T_WB_ = covariance_.block<6, 6>(
            cov_T_WBr_start, cov_T_WBn_start);
      odometryConstraintList.emplace_back(odometryConstraint);
      ++j;
    }
  }
  return true;
}

}  // namespace swift_vio
