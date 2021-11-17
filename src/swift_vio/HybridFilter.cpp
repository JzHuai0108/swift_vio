#include <swift_vio/HybridFilter.hpp>

#include <swift_vio/FeatureTriangulation.hpp>
#include <glog/logging.h>

#include <io_wrap/StreamHelper.hpp>

#include <okvis/assert_macros.hpp>
#include <okvis/CameraModelSwitch.hpp>
#include <okvis/ceres/PoseError.hpp>
#include <okvis/ceres/PoseLocalParameterization.hpp>
#include <okvis/ceres/PoseParameterBlock.hpp>
#include <okvis/ceres/RelativePoseError.hpp>
#include <okvis/ceres/SpeedAndBiasError.hpp>
#include <okvis/IdProvider.hpp>
#include <okvis/MultiFrame.hpp>
#include <okvis/timing/Timer.hpp>
#include <okvis/triangulation/stereo_triangulation.hpp>

#include <swift_vio/ceres/CameraTimeParamBlock.hpp>
#include <swift_vio/ceres/ChordalDistance.hpp>
#include <swift_vio/ceres/EuclideanParamBlock.hpp>
#include <swift_vio/ceres/NormalVectorParameterBlock.hpp>
#include <swift_vio/ceres/ReprojectionErrorWithPap.hpp>
#include <swift_vio/ceres/RSCameraReprojectionError.hpp>
#include <swift_vio/ceres/RsReprojectionError.hpp>
#include <swift_vio/EpipolarJacobian.hpp>
#include <swift_vio/EkfUpdater.h>
#include <swift_vio/ExtrinsicModels.hpp>
#include <swift_vio/FilterHelper.hpp>
#include <swift_vio/FrameTypedefs.hpp>

#include <swift_vio/IoUtil.hpp>
#include <swift_vio/MultipleTransformPointJacobian.hpp>
#include <swift_vio/imu/ImuOdometry.h>
#include <swift_vio/ParallaxAnglePoint.hpp>
#include <swift_vio/PointLandmark.hpp>
#include <swift_vio/PointLandmarkModels.hpp>
#include <swift_vio/PointSharedData.hpp>
#include <swift_vio/RelativeMotionJacobian.hpp>
#include <swift_vio/imu/SimpleImuPropagationJacobian.hpp>
#include <swift_vio/TwoViewPair.hpp>
#include <swift_vio/memory.h>

#include <vio/eigen_utils.h>

DEFINE_bool(use_RK4, false,
            "use 4th order runge-kutta or the trapezoidal "
            "rule for integrating IMU data and computing"
            " Jacobians");
DEFINE_bool(use_first_estimate, true,
            "use first estimates to compute covariance?");

DEFINE_double(image_noise_cov_multiplier, 5.0,
              "Enlarge the image observation noise covariance by this "
              "multiplier for epipolar constraints to weaken their effect.");

DEFINE_double(
    epipolar_sigma_keypoint_size, 2.0,
    "The keypoint size for checking low disparity when epipolar constraints "
    "are enabled. The bigger this value, the more likely a feature track is "
    "deemed to have low disparity and to contribute epipolar constraints. "
    "Lower this value from reference 8.0 to achieve the effect of "
    "fiber-reinforced concrete for MSCKF. 1.0 - 2.0 is recommended ");

namespace swift_vio {
// Constructor if a ceres map is already available.
HybridFilter::HybridFilter(std::shared_ptr<okvis::ceres::Map> mapPtr)
    : okvis::EstimatorBase(mapPtr),
      triangulateTimer("3.1.1.1 triangulateMapPoint", true),
      computeHTimer("3.1.1 featureJacobian", true),
      updateLandmarksTimer("3.1.5 updateLandmarks", true),
      mTrackLengthAccumulator(100, 0u),
      minCulledFrames_(3u),
      modal_(Initializing) {
}

// The default constructor.
HybridFilter::HybridFilter()
    : okvis::EstimatorBase(),
      triangulateTimer("3.1.1.1 triangulateMapPoint", true),
      computeHTimer("3.1.1 featureJacobian", true),
      updateLandmarksTimer("3.1.5 updateLandmarks", true),
      mTrackLengthAccumulator(100, 0u),
      minCulledFrames_(3u),
      modal_(Initializing) {
}

HybridFilter::~HybridFilter() {
  LOG(INFO) << "Destructing HybridFilter";
}

void HybridFilter::setPointLandmarkOptions(const swift_vio::PointLandmarkOptions& plOptions) {
  pointLandmarkOptions_ = plOptions;
  swift_vio::Feature::optimization_config.max_depth =
      plOptions.triangulationMaxDepth;
  landmarkParamizationPtr_ = createLandmarkLocalParameterization(pointLandmarkOptions_.landmarkModelId);
}

void HybridFilter::addImuAugmentedStates(const okvis::Time stateTime,
                                         int imu_id,
                                         okvis::EstimatorBase::SpecificSensorStatesContainer* imuInfo) {
  imuInfo->at(ImuSensorStates::TG).exists = true;
  imuInfo->at(ImuSensorStates::TS).exists = true;
  imuInfo->at(ImuSensorStates::TA).exists = true;
  // Use the same block for those parameters that are assumed constant and updated in the filter.
  if (statesMap_.size() > 1) {
    std::map<uint64_t, States>::reverse_iterator lastElementIterator =
        statesMap_.rbegin();
    lastElementIterator++;
    const okvis::EstimatorBase::SpecificSensorStatesContainer& prevImuInfo =
        lastElementIterator->second.sensors.at(SensorStates::Imu).at(imu_id);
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
  } else {
    Eigen::VectorXd imuAugmentedParams =
        imuRig_.getImuAugmentedParams();
    int imuModelId = imuRig_.getModelId(0);
    switch (imuModelId) {
      case Imu_BG_BA_TG_TS_TA::kModelId: {
        Eigen::Matrix<double, 9, 1> TG = imuAugmentedParams.head<9>();
        uint64_t id = okvis::IdProvider::instance().newId();
        std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tgBlockPtr(
            new okvis::ceres::ShapeMatrixParamBlock(TG, id, stateTime));
        mapPtr_->addParameterBlock(tgBlockPtr, okvis::ceres::Map::Trivial);
        imuInfo->at(ImuSensorStates::TG).id = id;

        const Eigen::Matrix<double, 9, 1> TS = imuAugmentedParams.segment<9>(9);
        id = okvis::IdProvider::instance().newId();
        std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tsBlockPtr(
            new okvis::ceres::ShapeMatrixParamBlock(TS, id, stateTime));
        mapPtr_->addParameterBlock(tsBlockPtr, okvis::ceres::Map::Trivial);
        imuInfo->at(ImuSensorStates::TS).id = id;

        Eigen::Matrix<double, 9, 1> TA = imuAugmentedParams.tail<9>();
        id = okvis::IdProvider::instance().newId();
        std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> taBlockPtr(
            new okvis::ceres::ShapeMatrixParamBlock(TA, id, stateTime));
        mapPtr_->addParameterBlock(taBlockPtr, okvis::ceres::Map::Trivial);
        imuInfo->at(ImuSensorStates::TA).id = id;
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
  switch (cameraRig_.getExtrinsicOptMode(cameraIndex)) {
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
  mapPtr_->addParameterBlock(extrinsicsParameterBlockPtr, okvis::ceres::Map::Pose6d);
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::T_XCi).id = id;

  Eigen::VectorXd allIntrinsics;
  cameraRig_.getCameraGeometry(cameraIndex)->getIntrinsics(allIntrinsics);
  id = okvis::IdProvider::instance().newId();
  int projOptModelId = cameraRig_.getProjectionOptMode(cameraIndex);
  const int minProjectionDim =
      cameraRig_.getMinimalProjectionDimen(cameraIndex);
  if (!fixCameraIntrinsicParams_[cameraIndex]) {
    Eigen::VectorXd optProjIntrinsics;
    ProjectionOptGlobalToLocal(projOptModelId, allIntrinsics,
                               &optProjIntrinsics);
    std::shared_ptr<okvis::ceres::EuclideanParamBlock>
        projIntrinsicParamBlockPtr(new okvis::ceres::EuclideanParamBlock(
            optProjIntrinsics, id, stateEpoch, minProjectionDim));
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
  const int distortionDim = cameraRig_.getDistortionDimen(cameraIndex);
  std::shared_ptr<okvis::ceres::EuclideanParamBlock> distortionParamBlockPtr(
      new okvis::ceres::EuclideanParamBlock(allIntrinsics.tail(distortionDim),
                                            id, stateEpoch,
                                            distortionDim));
  mapPtr_->addParameterBlock(distortionParamBlockPtr,
                             okvis::ceres::Map::Parameterization::Trivial);
  cameraInfos->at(okvis::EstimatorBase::CameraSensorStates::Distortion).id = id;
  if (fixCameraIntrinsicParams_[cameraIndex]) {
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
  minCulledFrames_ = 4u > cameraRig_.numberCameras() ? 4u - cameraRig_.numberCameras() : 1u;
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
      bool success0 = swift_vio::initPoseFromImu(imuMeasurements, T_WS);
      OKVIS_ASSERT_TRUE_DBG(
          Exception, success0,
          "pose could not be initialized from imu measurements.");
      if (!success0) return false;
      initialNavState_.updatePose(T_WS, correctedStateTime);
    }

    speedAndBias.head<3>() = initialNavState_.v_WS;
    speedAndBias.segment<3>(3) = imuParametersVec_.at(0)->g0;
    speedAndBias.tail<3>() = imuParametersVec_.at(0)->a0;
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
    ImuErrorModel<double> iem(speedAndBias.tail<6>(), imuAugmentedParams);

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
  mapPtr_->addParameterBlock(poseParameterBlock, okvis::ceres::Map::Pose6d);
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

    addImuAugmentedStates(correctedStateTime, i, &imuInfo);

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
    if (imuParametersVec_.at(0)->estimateGravityDirection) {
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
  return true;
}

void HybridFilter::initCovariance() {
  int covDim = startIndexOfClonedStates();
  Eigen::Matrix<double, 6, 6> covPQ =
      Eigen::Matrix<double, 6, 6>::Zero();  // [\delta p_B^G, \delta \theta]

  covPQ.topLeftCorner<3, 3>() = initialNavState_.std_p_WS.cwiseAbs2().asDiagonal();
  covPQ.bottomRightCorner<3, 3>() = initialNavState_.std_q_WS.cwiseAbs2().asDiagonal();

  Eigen::Matrix<double, 9, 9> covSB =
      Eigen::Matrix<double, 9, 9>::Zero();  // $v_B^G, b_g, b_a$

  for (size_t i = 0; i < imuParametersVec_.size(); ++i) {
    // get these from parameter file
    const double sigma_bg = imuParametersVec_.at(0)->sigma_bg;
    const double sigma_ba = imuParametersVec_.at(0)->sigma_ba;
    const double gyrBiasVariance = sigma_bg * sigma_bg,
                 accBiasVariance = sigma_ba * sigma_ba;

    covSB.topLeftCorner<3, 3>() = initialNavState_.std_v_WS.cwiseAbs2().asDiagonal();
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
      const double sigmaTGElement = imuParametersVec_.at(0)->sigma_TGElement;
      const double sigmaTSElement = imuParametersVec_.at(0)->sigma_TSElement;
      const double sigmaTAElement = imuParametersVec_.at(0)->sigma_TAElement;
      covTGTSTA.topLeftCorner<9, 9>() =
          Eigen::Matrix<double, 9, 9>::Identity() * std::pow(sigmaTGElement, 2);
      covTGTSTA.block<9, 9>(9, 9) =
          Eigen::Matrix<double, 9, 9>::Identity() * std::pow(sigmaTSElement, 2);
      covTGTSTA.block<9, 9>(18, 18) =
          Eigen::Matrix<double, 9, 9>::Identity() * std::pow(sigmaTAElement, 2);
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

  if (imuParametersVec_.at(0)->estimateGravityDirection) {
    int gWStartIndex = navStateAndImuParamsMinimalDim();
    statesMap_.rbegin()
        ->second.global.at(GlobalStates::GravityDirection)
        .startIndexInCov = gWStartIndex;
    covariance_.block<2, 2>(gWStartIndex, gWStartIndex) =
        imuParametersVec_.at(0)->sigmaGravityDirection *
        imuParametersVec_.at(0)->sigmaGravityDirection *
        Eigen::Matrix2d::Identity();
  }

  for (size_t j = 0u; j < cameraRig_.numberCameras(); ++j) {
    initCameraParamCovariance(j);
  }
}

void HybridFilter::initCameraParamCovariance(int camIdx) {
  // camera sensor states
  int camParamIndex = startIndexOfCameraParams(camIdx);
  int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDimen(camIdx);
  int minProjectionDim = cameraRig_.getMinimalProjectionDimen(camIdx);
  int distortionDim = cameraRig_.getDistortionDimen(camIdx);

  Eigen::MatrixXd covExtrinsic;
  Eigen::MatrixXd covProjIntrinsics;
  Eigen::MatrixXd covDistortion;
  Eigen::Matrix2d covTDTR;

  okvis::EstimatorBase::SpecificSensorStatesContainer& cameraInfos =
      statesMap_.rbegin()->second.sensors.at(SensorStates::Camera).at(camIdx);

  cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::T_XCi).startIndexInCov = camParamIndex;
  if (!fixCameraExtrinsicParams_[camIdx]) {
    covExtrinsic =
        ExtrinsicModelInitCov(cameraRig_.getExtrinsicOptMode(camIdx),
                              cameraNoiseParametersVec_.at(camIdx)
                                  .sigma_absolute_translation,
                              cameraNoiseParametersVec_.at(camIdx)
                                  .sigma_absolute_orientation);
    covariance_.block(camParamIndex, camParamIndex, minExtrinsicDim,
                      minExtrinsicDim) = covExtrinsic;
    camParamIndex += minExtrinsicDim;
  }
  cameraInfos.at(okvis::EstimatorBase::CameraSensorStates::Intrinsics).startIndexInCov = camParamIndex;
  if (!fixCameraIntrinsicParams_[camIdx]) {
    covProjIntrinsics = ProjectionModelGetInitCov(
        cameraRig_.getProjectionOptMode(camIdx),
        cameraNoiseParametersVec_.at(camIdx).sigma_focal_length,
        cameraNoiseParametersVec_.at(camIdx).sigma_principal_point);

    covDistortion = Eigen::MatrixXd::Identity(distortionDim, distortionDim);
    for (int jack = 0; jack < distortionDim; ++jack)
      covDistortion(jack, jack) *= std::pow(
          cameraNoiseParametersVec_.at(camIdx).sigma_distortion[jack],
          2);

    covariance_.block(camParamIndex, camParamIndex, minProjectionDim,
                      minProjectionDim) = covProjIntrinsics;
    camParamIndex += minProjectionDim;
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

void HybridFilter::findRedundantCamStates(
    std::vector<uint64_t>* toRemoveStateIds,
    size_t numImuFrames) {
  int closeFrames(0), oldFrames(0);
  toRemoveStateIds->clear();
  toRemoveStateIds->reserve(minCulledFrames_);
  auto rit = statesMap_.rbegin();
  for (size_t j = 0; j < numImuFrames; ++j) {
    ++rit;
  }
  for (; rit != statesMap_.rend(); ++rit) {
    if (toRemoveStateIds->size() >= minCulledFrames_) {
      break;
    }
    if (!rit->second.isKeyframe) {
      toRemoveStateIds->push_back(rit->first);
      ++closeFrames;
    }
  }
  if (toRemoveStateIds->size() < minCulledFrames_) {
    for (auto it = statesMap_.begin(); it != --statesMap_.end(); ++it) {
      if (it->second.isKeyframe) {
        toRemoveStateIds->push_back(it->first);
        ++oldFrames;
      }
      if (toRemoveStateIds->size() >= minCulledFrames_) {
        break;
      }
    }
  }

  sort(toRemoveStateIds->begin(), toRemoveStateIds->end());
  return;
}

int HybridFilter::marginalizeRedundantFrames(size_t numKeyframes, size_t numImuFrames) {
  if (statesMap_.size() < numKeyframes + numImuFrames) {
    return 0;
  }
  std::vector<uint64_t> toRemoveStateIds;
  findRedundantCamStates(&toRemoveStateIds, numImuFrames);

  size_t numMsckfLandmarks = 0u;
  const size_t gravityDimInCov = imuParametersVec_.at(0)->estimateGravityDirection ? 2u: 0u;
  int featureVariableDimen = gravityDimInCov + minimalDimOfAllCameraParams() +
      kClonedStateMinimalDimen * (statesMap_.size() - 1);
  int navAndImuParamsDim = navStateAndImuParamsMinimalDim();
  const Eigen::MatrixXd featureVariableCov =
      covariance_.block(navAndImuParamsDim, navAndImuParamsDim,
                        featureVariableDimen, featureVariableDimen);
  int dimH_o[2] = {0, featureVariableDimen};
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

    bool isValidJacobian =
        featureJacobian(it->second, &landmark, H_oi, r_oi, R_oi, nullptr, &involved_cam_state_ids);
    if (!isValidJacobian) {
      // Do we use epipolar constraints for the marginalized feature
      // observations when they do not exhibit enough disparity? It is probably
      // a overkill.
      continue;
    }

    if (!FilterHelper::gatingTest(H_oi, r_oi, R_oi, featureVariableCov, optimizationOptions_.useMahalanobisGating)) {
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
        Eigen::MatrixXd::Zero(dimH_o[0], featureVariableDimen);
    Eigen::Matrix<double, -1, 1> r_o(dimH_o[0], 1);
    Eigen::MatrixXd R_o = Eigen::MatrixXd::Zero(dimH_o[0], dimH_o[0]);
    FilterHelper::stackJacobianAndResidual(vH_o, vr_o, vR_o, &H_o, &r_o, &R_o);
    Eigen::MatrixXd T_H, R_q;
    Eigen::Matrix<double, Eigen::Dynamic, 1> r_q;
    FilterHelper::shrinkResidual(H_o, r_o, R_o, &T_H, &r_q, &R_q);

    DefaultEkfUpdater updater(covariance_, navAndImuParamsDim, featureVariableDimen);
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
                    stateOrder * kClonedStateMinimalDimen +
                        startIndexOfClonedStatesFast(),
                    statesMap_[cam_id].global.at(GlobalStates::T_WS).startIndexInCov,
                    "Inconsistent state order in covariance");
  }

  // remove observations in removed frames
  for (okvis::PointMap::iterator it = landmarksMap_.begin();
       it != landmarksMap_.end();) {
    okvis::MapPoint& mapPoint = it->second;
    bool removeAllEpipolarConstraints = false;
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

        if (obsIter->second) {
          mapPtr_->removeResidualBlock(
              reinterpret_cast<::ceres::ResidualBlockId>(obsIter->second));
        } else {
//          if (obsIter == mapPoint.observations.begin()) {
            // this is a head obs for epipolar constraints, remove all of them
//            removeAllEpipolarConstraints = true;
//          }  // else pass. This can happen if we removed an epipolar
             // constraint in a previous step and up to now the landmark has not
             // been initialized so its observations are not converted to
             // reprojection errors.
        }
        obsIter = mapPoint.observations.erase(obsIter);
      }
    }
    if (removeAllEpipolarConstraints) {
      for (std::map<okvis::KeypointIdentifier, uint64_t>::iterator obsIter =
               mapPoint.observations.begin();
           obsIter != mapPoint.observations.end(); ++obsIter) {
        if (obsIter->second) {
          ::ceres::ResidualBlockId rid =
              reinterpret_cast<::ceres::ResidualBlockId>(obsIter->second);
          std::shared_ptr<const okvis::ceres::ErrorInterface> err =
              mapPtr_->errorInterfacePtr(rid);
          OKVIS_ASSERT_EQ(Exception, err->residualDim(), 1,
                          "Head obs not associated to a residual means that "
                          "the following are all epipolar constraints");
          mapPtr_->removeResidualBlock(rid);
          obsIter->second = 0u;
        }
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
        startIndexOfClonedStatesFast() + kClonedStateMinimalDimen * stateOrder;
    int stateEndIdInCov = stateStartIdInCov + kClonedStateMinimalDimen;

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
        if (iter->second) {
          mapPtr_->removeResidualBlock(
              reinterpret_cast<::ceres::ResidualBlockId>(iter->second));
        }

        // TODO(jhuai): Nullifying recorded landmark id in a multiframe increases coupling and
        // is unnecessary if the frontend checks whether the landmark exists in the backend
        // when adding a new observation to the landmark. This condition is probably satisfied.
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

  int mainExtrinsicModelId =
      cameraRig_.getExtrinsicOptMode(kMainCameraIndex);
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
      getCameraSensorExtrinsics(newAnchorFrameId, mapPoint.anchorCameraId, T_BCa);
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
      getCameraSensorExtrinsics(newAnchorFrameId, newAnchorCameraId, T_BCj);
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

      for (size_t ja = 0; ja < camIndices.size(); ++ja) {
        // Extrinsic Jacobians.
        if (!fixCameraExtrinsicParams_[camIndices[ja]]) {
          Eigen::Matrix<double, 4, 6> dpoint_dT_BC =
              mtpj.dp_dT(mtpjExtrinsicIndices[ja]);
          std::vector<size_t> involvedCameraIndices;
          Eigen::AlignedVector<Eigen::MatrixXd> dT_BC_dExtrinsics;
          int extrinsicModelId =
              cameraRig_.getExtrinsicOptMode(camIndices[ja]);
          computeExtrinsicJacobians(T_BC_list[ja], T_BC0, extrinsicModelId,
                                    mainExtrinsicModelId, 
                                    camIndices[ja], kMainCameraIndex,
                                    &dT_BC_dExtrinsics,
                                    &involvedCameraIndices);
          size_t camParamIdx = 0u;
          for (auto idx : involvedCameraIndices) {
            size_t extrinsicStartIndex = startIndexOfCameraParamsFast(idx);
            size_t extrinsicDim = cameraRig_.getMinimalExtrinsicDimen(idx);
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
//    LOG(INFO) << "Reanchored " << reparamJacobianList.size() << " landmarks!";
  }
}

bool HybridFilter::applyMarginalizationStrategy(okvis::MapPointVector& removedLandmarks) {
  marginalizeRedundantFrames(optimizationOptions_.numKeyframes,
                             optimizationOptions_.numImuFrames);

  // remove features no longer tracked which can be in or out of the state vector.
  std::vector<uint64_t> toRemoveLmIds;
  toRemoveLmIds.reserve(10);
  for (okvis::PointMap::iterator pit = landmarksMap_.begin();
       pit != landmarksMap_.end();) {
    FeatureTrackStatus status = pit->second.status;
    if (pit->second.shouldRemove(pointLandmarkOptions_.maxHibernationFrames)) {
      ++mTrackLengthAccumulator[pit->second.observations.size()];
      std::map<okvis::KeypointIdentifier, uint64_t> &observationList =
          pit->second.observations;
      for (auto iter = observationList.begin(); iter != observationList.end();
           ++iter) {
        if (iter->second) {
          mapPtr_->removeResidualBlock(
              reinterpret_cast<::ceres::ResidualBlockId>(iter->second));
        }

        // TODO(jhuai): Nullifying recorded landmark id in a multiframe increases coupling and
        // is unnecessary if the frontend checks whether the landmark exists in the backend
        // when adding a new observation to the landmark. This condition is probably satisfied.
        const okvis::KeypointIdentifier &kpi = iter->first;
        auto mfp = multiFramePtrMap_.find(kpi.frameId);
        mfp->second->setLandmarkId(kpi.cameraIndex, kpi.keypointIndex, 0);
      }

      if (status.inState) {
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
  getImuAugmentedStatesEstimate(&extraParams);
  imuRig_.setImuAugmentedParams(0, extraParams);
}

void HybridFilter::updateCovarianceIndex() {
  size_t nCovIndex = startIndexOfClonedStatesFast();
  for (std::map<uint64_t, States, std::less<uint64_t>,
                Eigen::aligned_allocator<std::pair<const uint64_t, States>>>::
           iterator iter = statesMap_.begin();
       iter != statesMap_.end(); ++iter) {
    iter->second.global.at(GlobalStates::T_WS).startIndexInCov = nCovIndex;
    nCovIndex += kClonedStateMinimalDimen;
  }
}

void HybridFilter::updateSensorRigs() {
  size_t numCameras = cameraRig_.numberCameras();
  const uint64_t currFrameId = currentFrameId();
  okvis::kinematics::Transformation T_BC0;
  getCameraSensorStates(currFrameId, kMainCameraIndex, T_BC0);

  for (size_t camIdx = 0u; camIdx < numCameras; ++camIdx) {
    int extrinsicModelId = cameraRig_.getExtrinsicOptMode(camIdx);
    okvis::kinematics::Transformation T_XCi;
    switch (extrinsicModelId) {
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

bool HybridFilter::measurementJacobian(
    const PointLandmark& homogeneousPoint,
    const Eigen::Vector2d& obs,
    size_t observationIndex,
    std::shared_ptr<const swift_vio::PointSharedData> pointDataPtr,
    Eigen::Matrix<double, 2, Eigen::Dynamic>* J_x,
    Eigen::Matrix<double, 2, 3>* J_pfi, Eigen::Vector2d* residual) const {
  // compute Jacobians for a measurement in current image j of feature i \f$f_i\f$.
  // C_{t(i,j)} is the camera frame at the observation epoch t(i,j).
  // B_{t(i,j)} is the body frame at the observation epoch t(i,j).
  // B_j is the body frame at the state epoch t_j associated with the NFrame of image j.
  // B_a is the body frame at the state epoch t_a associated with the anchor NFrame.

  Eigen::Matrix2Xd
      intrinsicsJacobian;  // \f$\frac{\partial [z_u, z_v]^T}{\partial(intrinsics)}\f$
  Eigen::Matrix<double, 2, 3>
      dz_drhoxpCtj;  // \f$\frac{\partial [z_u, z_v]^T}{\partial
                       // \rho p_i^{C_{t(i,j)}}\f$

  size_t camIdx = pointDataPtr->cameraIndex(observationIndex);
  const okvis::kinematics::Transformation T_BCj = cameraRig_.getCameraExtrinsic(camIdx);
  okvis::kinematics::Transformation T_WBtj = pointDataPtr->T_WBtij(observationIndex);
  okvis::kinematics::Transformation T_BC0 =
      cameraRig_.getCameraExtrinsic(kMainCameraIndex);

  // Entities for computing Jacobians.
  // transformation chain applied to the homogeneous point from left to right.
  Eigen::AlignedVector<okvis::kinematics::Transformation> transformList;
  std::vector<int> exponentList;
  transformList.reserve(4);
  exponentList.reserve(4);
  transformList.push_back(T_BCj);
  exponentList.push_back(-1);

  okvis::kinematics::Transformation T_WBtj_lin =
      pointDataPtr->T_WBtij_ForJacobian(observationIndex);
  transformList.push_back(T_WBtj_lin);
  exponentList.push_back(-1);

  std::vector<size_t> camIndices{camIdx};  // indices of cameras in the transformation chain.
  std::vector<size_t> mtpjExtrinsicIndices{0u};  // indices of extrinsics in the transformation chain.
  std::vector<size_t> mtpjPoseIndices{1u};  // indices of poses in the transformation chain.
  // extrinsics in the transformation chain from left to right.
  Eigen::AlignedVector<okvis::kinematics::Transformation> T_BC_list{T_BCj};
  int extrinsicModelId = cameraRig_.getExtrinsicOptMode(camIdx);
  std::vector<int> extrinsicModelIdList{extrinsicModelId};
  std::vector<size_t> observationIndices{observationIndex};

  uint64_t poseId = pointDataPtr->frameId(observationIndex);
  // frames involved in the transformation chain from left to right.
  std::vector<uint64_t> frameIndices{poseId};
  // state poses involved in the transformation chain from left to right.
  Eigen::AlignedVector<okvis::kinematics::Transformation> T_WBt_list{T_WBtj};

  Eigen::Matrix<double, 4, 3, Eigen::RowMajor> dhp_dparams;
  homogeneousPoint.ComputeJacobian(dhp_dparams.data());

  okvis::kinematics::Transformation T_CtjX; // X is W for HPP or \f$C_{t(a)}\f$ for AIDP.

  if (pointLandmarkOptions_.landmarkModelId ==
      swift_vio::InverseDepthParameterization::kModelId) {
    size_t anchorCamIdx = pointDataPtr->anchorIds()[0].cameraIndex_;
    const okvis::kinematics::Transformation T_BCa =
        cameraRig_.getCameraExtrinsic(anchorCamIdx);

    okvis::kinematics::Transformation T_WBta;
    size_t anchorObservationIndex = pointDataPtr->anchorIds()[0].observationIndex_;
    okvis::kinematics::Transformation T_WBta_lin;

    T_WBta = pointDataPtr->T_WB_mainAnchorStateEpoch();
    T_WBta_lin = pointDataPtr->T_WB_mainAnchorStateEpochForJacobian();

    okvis::kinematics::Transformation T_WCta = T_WBta * T_BCa;
    T_CtjX = (T_WBtj * T_BCj).inverse() * T_WCta;

    transformList.push_back(T_WBta_lin);
    exponentList.push_back(1);

    transformList.push_back(T_BCa);
    exponentList.push_back(1);

    camIndices.push_back(anchorCamIdx);
    mtpjExtrinsicIndices.push_back(3u);
    mtpjPoseIndices.push_back(2u);
    T_BC_list.push_back(T_BCa);

    int anchorExtrinsicModelId = cameraRig_.getExtrinsicOptMode(anchorCamIdx);
    extrinsicModelIdList.push_back(anchorExtrinsicModelId);
    observationIndices.push_back(anchorObservationIndex);
    frameIndices.push_back(pointDataPtr->anchorIds()[0].frameId_);
    T_WBt_list.push_back(T_WBta_lin);
  } else {
    T_CtjX = (T_WBtj * T_BCj).inverse();
  }

  std::shared_ptr<const okvis::cameras::CameraBase> cameraGeometry =
      cameraRig_.getCameraGeometry(camIdx);
  Eigen::Vector3d rhoxpCtj = (T_CtjX * homogeneousPoint.estimate()).head<3>();

  Eigen::Vector4d homogeneousPointLin =
      homogeneousPoint.getLinearizationPoint();
  swift_vio::MultipleTransformPointJacobian mtpj(transformList, exponentList,
                                                 homogeneousPointLin);
  Eigen::Vector3d rhoxpCtjLin = mtpj.evaluate().head<3>();
  okvis::cameras::CameraBase::ProjectionStatus residualStatus;
  okvis::cameras::CameraBase::ProjectionStatus projectionJacStatus;
  constexpr bool mixProjectionJac = true;

  Eigen::Vector2d imagePoint;
  if (mixProjectionJac) {
    residualStatus = cameraGeometry->project(
        rhoxpCtj, &imagePoint, &dz_drhoxpCtj, &intrinsicsJacobian);
    *residual = obs - imagePoint;
    projectionJacStatus = residualStatus;
  } else {
    residualStatus = cameraGeometry->project(rhoxpCtj, &imagePoint);
    *residual = obs - imagePoint;
    projectionJacStatus = cameraGeometry->project(
        rhoxpCtjLin, &imagePoint, &dz_drhoxpCtj, &intrinsicsJacobian);
  }
  if (residualStatus != okvis::cameras::CameraBase::ProjectionStatus::Successful ||
      projectionJacStatus != okvis::cameras::CameraBase::ProjectionStatus::Successful) {
    return false;
  }

  if (!optimizationOptions_.useMahalanobisGating) {
    if (std::fabs((*residual)[0]) > optimizationOptions_.maxProjectionErrorTol ||
        std::fabs((*residual)[1]) > optimizationOptions_.maxProjectionErrorTol) {
      return false;
    }
  }

  std::vector<std::pair<size_t, size_t>> startIndexToMinDim;  // start index of sub Jacobians of J_x relative to the covariance matrix and their number of columns.
  Eigen::AlignedVector<Eigen::MatrixXd> dpoint_dX; // drhoxpCtj_dParameters
  // compute drhoxpCtj_dParameters
  size_t gravityDimInCov =
      imuParametersVec_.at(0)->estimateGravityDirection ? 2u : 0u;
  size_t cameraParamStartIndex =
      startIndexOfCameraParamsFast(kMainCameraIndex);
  size_t intactDim = cameraParamStartIndex - gravityDimInCov;
  for (size_t ja = 0; ja < camIndices.size(); ++ja) { // observing camera and/or anchor camera.
    // Extrinsic Jacobians.
    int mainExtrinsicModelId =
        cameraRig_.getExtrinsicOptMode(kMainCameraIndex);
    if (!fixCameraExtrinsicParams_[camIndices[ja]]) {
      Eigen::Matrix<double, 4, 6> dpoint_dT_BC = mtpj.dp_dT(mtpjExtrinsicIndices[ja]);
      std::vector<size_t> involvedCameraIndices;
      Eigen::AlignedVector<Eigen::MatrixXd> dT_BC_dExtrinsics;
      computeExtrinsicJacobians(T_BC_list[ja], T_BC0, extrinsicModelIdList[ja],
                                mainExtrinsicModelId, camIndices[ja], kMainCameraIndex,
                                &dT_BC_dExtrinsics, &involvedCameraIndices);
      size_t camParamIdx = 0u;
      for (auto idx : involvedCameraIndices) {
        size_t extrinsicStartIndex = startIndexOfCameraParamsFast(idx);
        size_t extrinsicDim = cameraRig_.getMinimalExtrinsicDimen(idx);
        startIndexToMinDim.emplace_back(extrinsicStartIndex, extrinsicDim);
        dpoint_dX.emplace_back(dpoint_dT_BC * dT_BC_dExtrinsics[camParamIdx]);
        ++camParamIdx;
      }
    }

    // Jacobians relative to nav states
    Eigen::Matrix<double, 4, 6> dpoint_dT_WBt = mtpj.dp_dT(mtpjPoseIndices[ja]);
    auto stateIter = statesMap_.find(frameIndices[ja]);
    int navStateIndex = stateIter->second.global.at(GlobalStates::T_WS).startIndexInCov;
    startIndexToMinDim.emplace_back(navStateIndex, 6u);

    // Jacobians relative to time parameters, velocity, and gravity.
    if (ja == 1u) {
      // Because the anchor frame is at the known state epoch, the Jacobians of its
      // pose relative to time and velocity are zero.
      dpoint_dX.emplace_back(dpoint_dT_WBt);
    } else {
      Eigen::Matrix3d Phi_pq_tij_tj = pointDataPtr->Phi_pq_feature(observationIndices[ja]);
      dpoint_dT_WBt.rightCols(3) += dpoint_dT_WBt.leftCols(3) * Phi_pq_tij_tj;
      dpoint_dX.emplace_back(dpoint_dT_WBt);
      Eigen::Vector3d v_WBt =
          pointDataPtr->v_WBtij_ForJacobian(observationIndices[ja]);
      Eigen::Matrix<double, 6, 1> dT_WBt_dt;
      dT_WBt_dt.head<3>() =
          swift_vio::SimpleImuPropagationJacobian::dp_dt(v_WBt);
      Eigen::Vector3d omega_Btij =
          pointDataPtr->omega_Btij(observationIndices[ja]);
      dT_WBt_dt.tail<3>() = swift_vio::SimpleImuPropagationJacobian::dtheta_dt(
          omega_Btij, T_WBt_list[ja].q());

      Eigen::Vector2d dt_dtdtr(1, 1);
      dt_dtdtr[1] = pointDataPtr->normalizedRow(observationIndices[ja]);
      size_t cameraDelayIndex =
          startIndexOfCameraParamsFast(camIndices[ja], okvis::EstimatorBase::CameraSensorStates::TD);
      startIndexToMinDim.emplace_back(cameraDelayIndex, 2u);
      dpoint_dX.emplace_back(dpoint_dT_WBt * dT_WBt_dt * dt_dtdtr.transpose());

      double featureDelay =
          pointDataPtr->normalizedFeatureTime(observationIndices[ja]);
      startIndexToMinDim.emplace_back(navStateIndex + 6u, 3u);
      dpoint_dX.emplace_back(dpoint_dT_WBt.leftCols(3) * featureDelay);

      if (gravityDimInCov > 0u) {
        Eigen::Matrix<double, 6, 2> dT_WBt_dunitgW;
        dT_WBt_dunitgW.topRows<3>() =
            swift_vio::SimpleImuPropagationJacobian::dp_dunitgW(
                featureDelay, imuParametersVec_.at(0)->gravityDirection(),
                imuParametersVec_.at(0)->g);
        startIndexToMinDim.emplace_back(intactDim, gravityDimInCov);
        dpoint_dX.emplace_back(dpoint_dT_WBt.leftCols(3) *
                               dT_WBt_dunitgW.topRows<3>());
      }
    }
  }
  // Accumulate Jacobians relative to nav states.
  J_x->setZero();
  size_t iterIndex = 0u;
  for (auto& startAndLen : startIndexToMinDim) {
    J_x->block(0, startAndLen.first - intactDim, 2, startAndLen.second) +=
        dz_drhoxpCtj * dpoint_dX[iterIndex].topRows<3>();
    ++iterIndex;
  }
  // Jacobian relative to camera parameters.
  if (!fixCameraIntrinsicParams_[camIdx]) {
    int projOptModelId = cameraRig_.getProjectionOptMode(camIdx);
    ProjectionOptMinimalIntrinsicJacobian(projOptModelId, &intrinsicsJacobian);
    size_t startIndex =
        startIndexOfCameraParamsFast(
            camIdx, okvis::EstimatorBase::CameraSensorStates::Intrinsics) -
        intactDim;
    J_x->block(0, startIndex, 2, intrinsicsJacobian.cols()) =
        intrinsicsJacobian;
  }
  // Jacobian relative to landmark parameters.
  (*J_pfi) = dz_drhoxpCtj * mtpj.dp_dpoint().topRows<3>() * dhp_dparams;
  return true;
}

swift_vio::MeasurementJacobianStatus HybridFilter::measurementJacobianAutoDiff(
    const PointLandmark &pointLandmark, const Eigen::Vector2d &obs,
    size_t observationIndex,
    std::shared_ptr<const swift_vio::PointSharedData> pointDataPtr,
    Eigen::MatrixXd *J_X, Eigen::Matrix<double, -1, 3> *J_pfi,
    Eigen::VectorXd *residual) const {
  // Refer to http://ceres-solver.org/interfacing_with_autodiff.html
  // http://ceres-solver.org/nnls_modeling.html?highlight=costfunctiontofunctor#costfunctiontofunctor

  // subscript t for target, 0 for main camera, h for host.
  uint64_t poseId = pointDataPtr->frameId(observationIndex);
  size_t camIdx = pointDataPtr->cameraIndex(observationIndex);
  okvis::cameras::NCameraSystem::DistortionType distortionType =
      cameraRig_.getDistortionType(camIdx);
  int projOptModelId = cameraRig_.getProjectionOptMode(camIdx);
  int extrinsicModelId = cameraRig_.getExtrinsicOptMode(camIdx);
  int mainCameraExtrinsicModelId =
      cameraRig_.getExtrinsicOptMode(kMainCameraIndex);

  swift_vio::MeasurementJacobianStatus status =
      swift_vio::MeasurementJacobianStatus::GeneralProjectionFailed;
  Eigen::Matrix2d obsCov =
      Eigen::Matrix2d::Identity(); // identity weight to get raw Jacobians.
  std::shared_ptr<const okvis::cameras::CameraBase> baseCameraGeometry =
      cameraRig_.getCameraGeometry(camIdx);

  std::shared_ptr<okvis::ceres::ErrorInterface> observationError;
  std::shared_ptr<const okvis::ceres::ParameterBlock> poseParamBlockPtr =
      pointDataPtr->poseParameterBlockPtr(observationIndex);
  std::shared_ptr<const okvis::ceres::ParameterBlock> sbParamBlockPtr =
      pointDataPtr->speedAndBiasParameterBlockPtr(observationIndex);

  auto statesIter = statesMap_.find(poseId);
  const okvis::EstimatorBase::States &targetState = statesIter->second;

  okvis::kinematics::Transformation T_BCt =
      cameraRig_.getCameraExtrinsic(camIdx);
  okvis::kinematics::Transformation T_BC0 =
      cameraRig_.getCameraExtrinsic(kMainCameraIndex);

  Eigen::VectorXd intrinsicParams;
  cameraRig_.getCameraGeometry(camIdx)->getIntrinsics(intrinsicParams);
  int intrinsicDim = intrinsicParams.size();
  int distortionDim =
      cameraRig_.getCameraGeometry(camIdx)->noDistortionParameters();
  int projIntrinsicDim = intrinsicDim - distortionDim;

  std::shared_ptr<const okvis::ceres::ParameterBlock> tdParamBlockPtr =
      pointDataPtr->cameraTimeDelayParameterBlockPtr(camIdx);
  std::shared_ptr<const okvis::ceres::ParameterBlock> trParamBlockPtr =
      pointDataPtr->frameReadoutTimeParameterBlockPtr(camIdx);

  switch (optimizationOptions_.cameraObservationModelId) {
  case okvis::ceres::RsReprojectionErrorBase::kModelId: {
    // create cost function.
    std::shared_ptr<const okvis::ImuMeasurementDeque> imuMeasDequePtr =
        targetState.imuReadingWindow;
    std::shared_ptr<const Eigen::Matrix<double, 6, 1>> posVelLin =
        targetState.positionVelocityLin;
    okvis::Time stateEpoch = targetState.timestamp;
    okvis::Time imageTime = pointDataPtr->imageTime(observationIndex);
    double gravityNorm = pointDataPtr->gravityNorm();
    switch (distortionType) {
#define DISTORTION_MODEL_CASE(CameraGeometry)                                  \
  {                                                                            \
    std::shared_ptr<const CameraGeometry> targetCamera =                       \
        std::static_pointer_cast<const CameraGeometry>(baseCameraGeometry);    \
    observationError.reset(                                                    \
        new okvis::ceres::RsReprojectionError<CameraGeometry>(                 \
            targetCamera, obs, obsCov, imuMeasDequePtr, posVelLin, stateEpoch, \
            imageTime, gravityNorm));                                          \
  }

      DISTORTION_MODEL_NO_NODISTORTION_SWITCH_CASES

#undef DISTORTION_MODEL_CASE
    }

    uint64_t gWId = targetState.global.at(GlobalStates::GravityDirection).id;
    std::shared_ptr<const okvis::ceres::ParameterBlock> unitgWBlockPtr =
        mapPtr_->parameterBlockPtr(gWId);

    // compute residual with the latest estimate.
    double const *parameters[] = {poseParamBlockPtr->parameters(),
                                  pointLandmark.data(),
                                  T_BCt.parameterPtr(),
                                  intrinsicParams.data(),
                                  trParamBlockPtr->parameters(),
                                  tdParamBlockPtr->parameters(),
                                  sbParamBlockPtr->parameters(),
                                  unitgWBlockPtr->parameters()};
    bool resEvaluateOk = observationError->EvaluateWithMinimalJacobians(
        parameters, residual->data(), nullptr, nullptr);

    // compute Jacobians with the specified linearization points.
    Eigen::Map<const Eigen::Quaterniond> q_WBt(poseParamBlockPtr->parameters() +
                                               3);
    okvis::kinematics::Transformation T_WBt_lin(posVelLin->head<3>(), q_WBt);
    parameters[0] = T_WBt_lin.parameterPtr();
    Eigen::Map<const Eigen::Matrix<double, 9, 1>> latestSpeedAndBias(
        sbParamBlockPtr->parameters());
    okvis::SpeedAndBiases speedAndBiasLin = latestSpeedAndBias;
    speedAndBiasLin.head<3>() = posVelLin->tail<3>();
    parameters[7] = speedAndBiasLin.data();

    Eigen::Matrix<double, 2, 7, Eigen::RowMajor> duv_dT_WBt;
    Eigen::Matrix<double, 2, 6, Eigen::RowMajor> duv_dT_WBt_minimal;
    Eigen::Matrix<double, 2, 4, Eigen::RowMajor> duv_dhpW;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> duv_dhpW_minimal;
    Eigen::Matrix<double, 2, 7, Eigen::RowMajor> duv_dT_BCt;
    Eigen::Matrix<double, 2, Extrinsic_p_BC_q_BC::kNumParams, Eigen::RowMajor>
        duv_dT_BCt_minimal;
    Eigen::Matrix<double, 2, -1, Eigen::RowMajor> duv_dIntrinsic(2, intrinsicDim);
    Eigen::Matrix<double, 2, -1, Eigen::RowMajor> duv_ddistortion(
        2, distortionDim);
    Eigen::Matrix<double, 2, 1> duv_dtr;
    Eigen::Matrix<double, 2, 1> duv_dtd;
    Eigen::Matrix<double, 2, 9, Eigen::RowMajor> duv_dsb;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> duv_dunitgW;
    Eigen::Matrix<double, 2, 2, Eigen::RowMajor> duv_dunitgW_minimal;

    double *jacobians[] = {duv_dT_WBt.data(), duv_dhpW.data(),
                           duv_dT_BCt.data(), duv_dIntrinsic.data(),
                           duv_dtr.data(),    duv_dtd.data(),
                           duv_dsb.data(),    duv_dunitgW.data()};
    double *jacobiansMinimal[] = {duv_dT_WBt_minimal.data(),
                                  duv_dhpW_minimal.data(),
                                  duv_dT_BCt_minimal.data(),
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  nullptr,
                                  duv_dunitgW_minimal.data()};
    Eigen::Vector2d residualUnused;
    bool jacEvaluateOk = observationError->EvaluateWithMinimalJacobians(
        parameters, residualUnused.data(), jacobians, jacobiansMinimal);
    if (resEvaluateOk && jacEvaluateOk) {
      status = swift_vio::MeasurementJacobianStatus::Successful;
    }

    // project Jacobians to minimal extrinsic and intrinsic parameterization.
    Eigen::AlignedVector<Eigen::MatrixXd> dT_BCi_dExtrinsics;
    std::vector<size_t> involvedCameraIndices;
    computeExtrinsicJacobians(
        T_BCt, T_BC0, extrinsicModelId, mainCameraExtrinsicModelId, camIdx,
        kMainCameraIndex, &dT_BCi_dExtrinsics, &involvedCameraIndices);

    Eigen::Matrix<double, 2, -1> duv_dProjIntrinsic_minimal =
        duv_dIntrinsic.topLeftCorner<2, 4>();
    ProjectionOptMinimalIntrinsicJacobian(projOptModelId,
                                          &duv_dProjIntrinsic_minimal);
    duv_ddistortion = duv_dIntrinsic.topRightCorner(2, distortionDim);

    // find indices in the covariance matrix for these Jacobian blocks.
    std::vector<std::pair<int, size_t>> startIndexToMinDim;
    startIndexToMinDim.reserve(10);
    Eigen::AlignedVector<Eigen::Matrix<double, 2, -1>> duv_dX_list;

    size_t gravityDimInCov =
        imuParametersVec_.at(0)->estimateGravityDirection ? 2u : 0u;
    size_t cameraParamStartIndex =
        startIndexOfCameraParamsFast(kMainCameraIndex);
    size_t intactDim = cameraParamStartIndex - gravityDimInCov;
    // gravity.
    if (gravityDimInCov) {
      startIndexToMinDim.emplace_back(intactDim, gravityDimInCov);
      double featureDelay =
          pointDataPtr->normalizedFeatureTime(observationIndex);
      Eigen::Matrix<double, 6, 2> dT_WBt_dunitgW;
      dT_WBt_dunitgW.topRows<3>() =
          swift_vio::SimpleImuPropagationJacobian::dp_dunitgW(
              featureDelay, imuParametersVec_.at(0)->gravityDirection(),
              imuParametersVec_.at(0)->g);
      duv_dX_list.emplace_back(duv_dT_WBt_minimal.leftCols(3) *
                               dT_WBt_dunitgW.topRows<3>());
    }

    // camera extrinsics
    if (involvedCameraIndices.size() > 1u &&
        !fixCameraExtrinsicParams_[kMainCameraIndex]) {
      Eigen::Matrix<double, 2, -1> duv_dExtrinsic0_minimal =
          duv_dT_BCt_minimal * dT_BCi_dExtrinsics[1];
      startIndexToMinDim.emplace_back(
          startIndexOfCameraParamsFast(kMainCameraIndex),
          duv_dExtrinsic0_minimal.cols());
      duv_dX_list.emplace_back(duv_dExtrinsic0_minimal);
    }

    if (!fixCameraExtrinsicParams_[camIdx]) {
      Eigen::Matrix<double, 2, -1> duv_dExtrinsici_minimal =
          duv_dT_BCt_minimal * dT_BCi_dExtrinsics[0];
      startIndexToMinDim.emplace_back(startIndexOfCameraParamsFast(camIdx),
                                      duv_dExtrinsici_minimal.cols());
      duv_dX_list.emplace_back(duv_dExtrinsici_minimal);
    }
    // camera intrinsics including distortion for the target camera
    if (!fixCameraIntrinsicParams_[camIdx]) {
      startIndexToMinDim.emplace_back(
          startIndexOfCameraParamsFast(
              camIdx, okvis::EstimatorBase::CameraSensorStates::Intrinsics),
          duv_dProjIntrinsic_minimal.cols());
      duv_dX_list.emplace_back(duv_dProjIntrinsic_minimal);
      startIndexToMinDim.emplace_back(
          startIndexOfCameraParamsFast(
              camIdx, okvis::EstimatorBase::CameraSensorStates::Distortion),
          duv_ddistortion.cols());
      duv_dX_list.emplace_back(duv_ddistortion);
    }
    // camera time offset and readout time
    startIndexToMinDim.emplace_back(
        startIndexOfCameraParamsFast(camIdx,
                                     okvis::EstimatorBase::CameraSensorStates::TR),
        duv_dtr.cols());
    duv_dX_list.emplace_back(duv_dtr);
    startIndexToMinDim.emplace_back(
        startIndexOfCameraParamsFast(camIdx,
                                     okvis::EstimatorBase::CameraSensorStates::TD),
        duv_dtd.cols());
    duv_dX_list.emplace_back(duv_dtd);

    // nav state for the target camera
    int orderInCov = targetState.global.at(GlobalStates::T_WS).startIndexInCov;
    startIndexToMinDim.emplace_back(orderInCov, duv_dT_WBt_minimal.cols());
    duv_dX_list.emplace_back(duv_dT_WBt_minimal);

    startIndexToMinDim.emplace_back(orderInCov + 6, 3);
    duv_dX_list.emplace_back(duv_dsb.leftCols<3>());

    // We discard Jacobians relative to biases and IMU intrinsic parameters
    // as the current filter design does not support them.

    // assemble the whole Jacobian with blocks.
    J_X->setZero();
    int j = 0;
    for (const auto &indexToDim : startIndexToMinDim) {
      J_X->block(0, indexToDim.first - intactDim, 2, indexToDim.second) +=
          duv_dX_list.at(j);
      ++j;
    }
    *J_pfi = duv_dhpW.topLeftCorner<2, 3>();
    *residual = -(*residual);
    break;
  }

  case okvis::ceres::RSCameraReprojectionErrorBase::kModelId: {
    // create cost function.
    std::shared_ptr<const okvis::ImuMeasurementDeque> imuMeasDequePtr =
        targetState.imuReadingWindow;
    std::shared_ptr<const Eigen::Matrix<double, 6, 1>> posVelLin =
        targetState.positionVelocityLin;

    okvis::Time stateEpoch = targetState.timestamp;
    okvis::Time imageTime = pointDataPtr->imageTime(observationIndex);
    switch (distortionType) {
#define DISTORTION_MODEL_CASE(CameraGeometry)                                  \
  {                                                                            \
    std::shared_ptr<const CameraGeometry> targetCamera =                       \
        std::static_pointer_cast<const CameraGeometry>(baseCameraGeometry);    \
    observationError.reset(                                                    \
        new okvis::ceres::RSCameraReprojectionError<CameraGeometry>(           \
            obs, obsCov, targetCamera, imuMeasDequePtr,                        \
            imuParametersVec_.at(0), stateEpoch, imageTime));                  \
  }

      DISTORTION_MODEL_NO_NODISTORTION_SWITCH_CASES

#undef DISTORTION_MODEL_CASE
    }

    uint64_t anchorFrameId = pointDataPtr->anchorIds().at(0).frameId_;
    size_t anchorCameraId = pointDataPtr->anchorIds().at(0).cameraIndex_;
    size_t anchorObservationId =
        pointDataPtr->anchorIds().at(0).observationIndex_;
    std::shared_ptr<const okvis::ceres::ParameterBlock> hostPoseParamBlockPtr =
        pointDataPtr->poseParameterBlockPtr(anchorObservationId);
    okvis::kinematics::Transformation T_BCh =
        cameraRig_.getCameraExtrinsic(anchorCameraId);
    const std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
        &imuAugmentedParameterPtrs = pointDataPtr->imuAugmentedParameterPtrs();
    // compute residual with the latest estimate.
    double const *parameters[] = {poseParamBlockPtr->parameters(),
                                  pointLandmark.data(),
                                  hostPoseParamBlockPtr->parameters(),
                                  T_BCt.parameterPtr(),
                                  T_BCh.parameterPtr(),
                                  intrinsicParams.data(),
                                  trParamBlockPtr->parameters(),
                                  tdParamBlockPtr->parameters(),
                                  sbParamBlockPtr->parameters(),
                                  imuAugmentedParameterPtrs[0]->parameters(),
                                  imuAugmentedParameterPtrs[1]->parameters(),
                                  imuAugmentedParameterPtrs[2]->parameters()};
    bool resEvaluateOk = observationError->EvaluateWithMinimalJacobians(
        parameters, residual->data(), nullptr, nullptr);

    // compute Jacobians with the specified linearization points.
    Eigen::Map<const Eigen::Quaterniond> q_WBt(poseParamBlockPtr->parameters() +
                                               3);
    okvis::kinematics::Transformation T_WBt_lin(posVelLin->head<3>(), q_WBt);
    parameters[0] = T_WBt_lin.parameterPtr();

    const auto &hostStateIter = statesMap_.find(anchorFrameId);
    std::shared_ptr<const Eigen::Matrix<double, 6, 1>> hostPosVelLin =
        hostStateIter->second.positionVelocityLin;

    Eigen::Map<const Eigen::Quaterniond> q_WBh(
        hostPoseParamBlockPtr->parameters() + 3);
    okvis::kinematics::Transformation T_WBh_lin(hostPosVelLin->head<3>(),
                                                q_WBh);
    parameters[2] = T_WBh_lin.parameterPtr();

    Eigen::Map<const Eigen::Matrix<double, 9, 1>> latestSpeedAndBias(
        sbParamBlockPtr->parameters());
    okvis::SpeedAndBiases speedAndBiasLin = latestSpeedAndBias;
    speedAndBiasLin.head<3>() = posVelLin->tail<3>();
    parameters[8] = speedAndBiasLin.data();

    Eigen::Matrix<double, 2, 7, Eigen::RowMajor> duv_dT_WBt;
    Eigen::Matrix<double, 2, 6, Eigen::RowMajor> duv_dT_WBt_minimal;
    Eigen::Matrix<double, 2, 4, Eigen::RowMajor> duv_dhpW;
    Eigen::Matrix<double, 2, 3, Eigen::RowMajor> duv_dhpW_minimal;
    Eigen::Matrix<double, 2, 7, Eigen::RowMajor> duv_dT_WBh;
    Eigen::Matrix<double, 2, 6, Eigen::RowMajor> duv_dT_WBh_minimal;
    Eigen::Matrix<double, 2, 7, Eigen::RowMajor>
        duv_dT_BC[2]; // for target and host respectively.
    Eigen::Matrix<double, 2, 6, Eigen::RowMajor> duv_dT_BC_minimal[2];

    Eigen::Matrix<double, 2, -1, Eigen::RowMajor> duv_dIntrinsic(2,
                                                                 intrinsicDim);
    Eigen::Matrix<double, 2, -1, Eigen::RowMajor> duv_dIntrinsic_minimal(
        2, intrinsicDim);

    Eigen::Matrix<double, 2, 1> duv_dtr;
    Eigen::Matrix<double, 2, 1> duv_dtr_minimal;
    Eigen::Matrix<double, 2, 1> duv_dtd;
    Eigen::Matrix<double, 2, 1> duv_dtd_minimal;
    Eigen::Matrix<double, 2, 9, Eigen::RowMajor> duv_dsb;
    Eigen::Matrix<double, 2, 9, Eigen::RowMajor> duv_dsb_minimal;

    double *jacobians[] = {duv_dT_WBt.data(),
                           duv_dhpW.data(),
                           duv_dT_WBh.data(),
                           duv_dT_BC[0].data(),
                           duv_dT_BC[1].data(),
                           duv_dIntrinsic.data(),
                           duv_dtr.data(),
                           duv_dtd.data(),
                           duv_dsb.data(),
                           nullptr,
                           nullptr,
                           nullptr};
    double *jacobiansMinimal[] = {duv_dT_WBt_minimal.data(),
                                  duv_dhpW_minimal.data(),
                                  duv_dT_WBh_minimal.data(),
                                  duv_dT_BC_minimal[0].data(),
                                  duv_dT_BC_minimal[1].data(),
                                  duv_dIntrinsic_minimal.data(),
                                  duv_dtr_minimal.data(),
                                  duv_dtd_minimal.data(),
                                  duv_dsb_minimal.data(),
                                  nullptr,
                                  nullptr,
                                  nullptr};
    Eigen::Vector2d residualUnused;
    bool jacEvaluateOk = observationError->EvaluateWithMinimalJacobians(
        parameters, residualUnused.data(), jacobians, jacobiansMinimal);
    if (resEvaluateOk && jacEvaluateOk) {
      status = swift_vio::MeasurementJacobianStatus::Successful;
    }

    // project Jacobians to minimal extrinsic and intrinsic parameterization.
    Eigen::AlignedVector<Eigen::MatrixXd>
        dT_BC_dExtrinsics[2]; // two components correspond to target and host
                              // extrinsics.
    std::vector<size_t> involvedCameraIndices[2];
    computeExtrinsicJacobians(
        T_BCt, T_BC0, extrinsicModelId, mainCameraExtrinsicModelId, camIdx,
        kMainCameraIndex, &dT_BC_dExtrinsics[0], &involvedCameraIndices[0]);
    int hostExtrinsicModelId = cameraRig_.getExtrinsicOptMode(anchorCameraId);
    computeExtrinsicJacobians(T_BCh, T_BC0, hostExtrinsicModelId,
                              mainCameraExtrinsicModelId, anchorCameraId,
                              kMainCameraIndex, &dT_BC_dExtrinsics[1],
                              &involvedCameraIndices[1]);

    Eigen::Matrix<double, 2, -1> duv_dIntrinsic_reduced =
        duv_dIntrinsic_minimal;
    ProjectionOptMinimalIntrinsicJacobian(projOptModelId,
                                          &duv_dIntrinsic_reduced);

    // find indices in the covariance matrix for these Jacobian blocks.
    std::vector<std::pair<int, size_t>> startIndexToMinDim;
    startIndexToMinDim.reserve(10);
    Eigen::AlignedVector<Eigen::Matrix<double, 2, -1>> duv_dX_list;

    size_t gravityDimInCov =
        imuParametersVec_.at(0)->estimateGravityDirection ? 2u : 0u;
    size_t cameraParamStartIndex =
        startIndexOfCameraParamsFast(kMainCameraIndex);
    size_t intactDim = cameraParamStartIndex - gravityDimInCov;
    // gravity.
    if (gravityDimInCov) {
      startIndexToMinDim.emplace_back(intactDim, gravityDimInCov);
      double featureDelay =
          pointDataPtr->normalizedFeatureTime(observationIndex);
      Eigen::Matrix<double, 6, 2> dT_WBt_dunitgW;
      dT_WBt_dunitgW.topRows<3>() =
          swift_vio::SimpleImuPropagationJacobian::dp_dunitgW(
              featureDelay, imuParametersVec_.at(0)->gravityDirection(),
              imuParametersVec_.at(0)->g);
      duv_dX_list.emplace_back(duv_dT_WBt_minimal.leftCols(3) *
                               dT_WBt_dunitgW.topRows<3>());
    }

    // camera extrinsics
    std::vector<size_t> targetHostCameraIds{camIdx, anchorCameraId};
    for (int e = 0; e < 2; ++e) {
      if (involvedCameraIndices[e].size() > 1u &&
          !fixCameraExtrinsicParams_[kMainCameraIndex]) {
        Eigen::Matrix<double, 2, -1> duv_dExtrinsic0_minimal =
            duv_dT_BC_minimal[e] * dT_BC_dExtrinsics[e][1];
        startIndexToMinDim.emplace_back(
            startIndexOfCameraParamsFast(kMainCameraIndex),
            duv_dExtrinsic0_minimal.cols());
        duv_dX_list.emplace_back(duv_dExtrinsic0_minimal);
      }

      if (!fixCameraExtrinsicParams_[targetHostCameraIds[e]]) {
        Eigen::Matrix<double, 2, -1> duv_dExtrinsici_minimal =
            duv_dT_BC_minimal[e] * dT_BC_dExtrinsics[e][0];
        startIndexToMinDim.emplace_back(
            startIndexOfCameraParamsFast(targetHostCameraIds[e]),
            duv_dExtrinsici_minimal.cols());
        duv_dX_list.emplace_back(duv_dExtrinsici_minimal);
      }
    }
    // camera intrinsics including distortion for the target camera
    if (!fixCameraIntrinsicParams_[camIdx]) {
      startIndexToMinDim.emplace_back(
          startIndexOfCameraParamsFast(
              camIdx, okvis::EstimatorBase::CameraSensorStates::Intrinsics),
          duv_dIntrinsic_reduced.cols());
      duv_dX_list.emplace_back(duv_dIntrinsic_reduced);
    }
    // camera time offsets and readout times
    startIndexToMinDim.emplace_back(
        startIndexOfCameraParamsFast(camIdx,
                                     okvis::EstimatorBase::CameraSensorStates::TR),
        duv_dtr_minimal.cols());
    duv_dX_list.emplace_back(duv_dtr_minimal);
    startIndexToMinDim.emplace_back(
        startIndexOfCameraParamsFast(camIdx,
                                     okvis::EstimatorBase::CameraSensorStates::TD),
        duv_dtd_minimal.cols());
    duv_dX_list.emplace_back(duv_dtd_minimal);

    // nav state for the target camera
    int orderInCov = targetState.global.at(GlobalStates::T_WS).startIndexInCov;
    startIndexToMinDim.emplace_back(orderInCov, duv_dT_WBt_minimal.cols());
    duv_dX_list.emplace_back(duv_dT_WBt_minimal);

    startIndexToMinDim.emplace_back(orderInCov + 6, 3);
    duv_dX_list.emplace_back(duv_dsb_minimal.leftCols<3>());

    // We discard Jacobians relative to biases and IMU intrinsic parameters
    // as the filter design does not support them.

    // nav state for the host camera.
    int hostOrderInCov =
        hostStateIter->second.global.at(GlobalStates::T_WS).startIndexInCov;
    startIndexToMinDim.emplace_back(hostOrderInCov, duv_dT_WBh_minimal.cols());
    duv_dX_list.emplace_back(duv_dT_WBh_minimal);

    // assemble the whole Jacobian with blocks.
    J_X->setZero();
    int j = 0;
    for (const auto &indexToDim : startIndexToMinDim) {
      J_X->block(0, indexToDim.first - intactDim, 2, indexToDim.second) +=
          duv_dX_list.at(j);
      ++j;
    }
    Eigen::Matrix<double, 4, 3, Eigen::RowMajor> dhp_dparams;
    InverseDepthParameterization::plusJacobian(nullptr, dhp_dparams.data());

    *J_pfi = duv_dhpW * dhp_dparams;
    *residual = -(*residual);
    break;
  }

  case okvis::ceres::ChordalDistanceBase::kModelId: {
    // create cost function.
    bool R_WCnmf = false;
    int distortionDim;
    switch (distortionType) {
#define DISTORTION_MODEL_CASE(CameraGeometry)                                  \
  {                                                                            \
    std::shared_ptr<const CameraGeometry> targetCamera =                       \
        std::static_pointer_cast<const CameraGeometry>(baseCameraGeometry);    \
    observationError.reset(                                                    \
        new okvis::ceres::ChordalDistance<                                     \
            CameraGeometry, ProjectionOptFXY_CXY, Extrinsic_p_BC_q_BC>(        \
            targetCamera, obs, obsCov, observationIndex, pointDataPtr,         \
            R_WCnmf));                                                         \
    distortionDim = CameraGeometry::distortion_t::NumDistortionIntrinsics;     \
  }

      DISTORTION_MODEL_NO_NODISTORTION_SWITCH_CASES

#undef DISTORTION_MODEL_CASE
    }
    OKVIS_ASSERT_TRUE(
        Exception, false,
        "ChordalDistance Jacobian computation is not maintained!");

    std::vector<int> anchorObservationIndices =
        pointDataPtr->anchorObservationIds();
    std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
        anchorPoseBlockPtrs;
    anchorPoseBlockPtrs.reserve(2);
    std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
        anchorSpeedAndBiasBlockPtrs;
    anchorSpeedAndBiasBlockPtrs.reserve(2);
    for (auto anchorObsId : anchorObservationIndices) {
      anchorPoseBlockPtrs.push_back(
          pointDataPtr->poseParameterBlockPtr(anchorObsId));
      anchorSpeedAndBiasBlockPtrs.push_back(
          pointDataPtr->speedAndBiasParameterBlockPtr(anchorObsId));
    }

    double const *const parameters[] = {
        poseParamBlockPtr->parameters(),
        anchorPoseBlockPtrs[0]->parameters(),
        anchorPoseBlockPtrs[1]->parameters(),
        pointLandmark.data(),
        T_BCt.parameterPtr(),
        intrinsicParams.data(),
        intrinsicParams.data() + projIntrinsicDim,
        trParamBlockPtr->parameters(),
        tdParamBlockPtr->parameters(),
        sbParamBlockPtr->parameters(),
        anchorSpeedAndBiasBlockPtrs[0]->parameters(),
        anchorSpeedAndBiasBlockPtrs[1]->parameters()};

    const int krd = okvis::ceres::ChordalDistanceBase::kNumResiduals;
    const int kPoseNumber = 3;
    // The elements are de_dTWBj, de_dTWBmi, de_dTWBai.
    std::vector<Eigen::Matrix<double, krd, 7, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 7, Eigen::RowMajor>>>
        de_dTWB(kPoseNumber);
    std::vector<Eigen::Matrix<double, krd, 6, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 6, Eigen::RowMajor>>>
        de_dTWB_minimal(kPoseNumber);
    std::vector<Eigen::Matrix<double, krd, 9, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 9, Eigen::RowMajor>>>
        de_dSpeedAndBias(kPoseNumber);
    std::vector<Eigen::Matrix<double, krd, 9, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 9, Eigen::RowMajor>>>
        de_dSpeedAndBias_minimal(kPoseNumber);

    Eigen::Matrix<double, krd, 4, Eigen::RowMajor> de_dPoint;
    Eigen::Matrix<double, krd, 3, Eigen::RowMajor> de_dPoint_minimal;
    Eigen::Matrix<double, krd, Extrinsic_p_BC_q_BC::kGlobalDim, Eigen::RowMajor>
        de_dExtrinsic;
    Eigen::Matrix<double, krd, Extrinsic_p_BC_q_BC::kNumParams, Eigen::RowMajor>
        de_dExtrinsic_minimal;

    Eigen::Matrix<double, krd, ProjectionOptFXY_CXY::kNumParams,
                  Eigen::RowMajor>
        de_dproj_intrinsic;
    Eigen::Matrix<double, krd, ProjectionOptFXY_CXY::kNumParams,
                  Eigen::RowMajor>
        de_dproj_intrinsic_minimal;
    Eigen::Matrix<double, krd, -1, Eigen::RowMajor> de_ddistortion(
        krd, distortionDim);
    Eigen::Matrix<double, krd, -1, Eigen::RowMajor> de_ddistortion_minimal(
        krd, distortionDim);
    Eigen::Matrix<double, krd, 1> de_dtr;
    Eigen::Matrix<double, krd, 1> de_dtr_minimal;
    Eigen::Matrix<double, krd, 1> de_dtd;
    Eigen::Matrix<double, krd, 1> de_dtd_minimal;

    double *jacobians[] = {de_dTWB[0].data(),
                           de_dTWB[1].data(),
                           de_dTWB[2].data(),
                           de_dPoint.data(),
                           de_dExtrinsic.data(),
                           de_dproj_intrinsic.data(),
                           de_ddistortion.data(),
                           de_dtr.data(),
                           de_dtd.data(),
                           de_dSpeedAndBias[0].data(),
                           de_dSpeedAndBias[1].data(),
                           de_dSpeedAndBias[2].data()};
    double *jacobiansMinimal[] = {de_dTWB_minimal[0].data(),
                                  de_dTWB_minimal[1].data(),
                                  de_dTWB_minimal[2].data(),
                                  de_dPoint_minimal.data(),
                                  de_dExtrinsic_minimal.data(),
                                  de_dproj_intrinsic_minimal.data(),
                                  de_ddistortion_minimal.data(),
                                  de_dtr_minimal.data(),
                                  de_dtd_minimal.data(),
                                  de_dSpeedAndBias_minimal[0].data(),
                                  de_dSpeedAndBias_minimal[1].data(),
                                  de_dSpeedAndBias_minimal[2].data()};
    bool evaluateOk = observationError->EvaluateWithMinimalJacobians(
        parameters, residual->data(), jacobians, jacobiansMinimal);
    const std::vector<AnchorFrameIdentifier> &anchorIds =
        pointDataPtr->anchorIds();
    if (evaluateOk) {
      status = swift_vio::MeasurementJacobianStatus::Successful;
    } else {
      if (anchorIds[0].frameId_ == poseId) {
        status =
            swift_vio::MeasurementJacobianStatus::MainAnchorProjectionFailed;
      } else if (anchorIds[1].frameId_ == poseId) {
        status = swift_vio::MeasurementJacobianStatus::
            AssociateAnchorProjectionFailed;
      }
    }
    int cameraParamsDim = cameraParamsMinimalDimen(camIdx);
    J_X->setZero();
    if (fixCameraExtrinsicParams_[camIdx]) {
      if (fixCameraIntrinsicParams_[camIdx]) {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dtd_minimal,
            de_dtr_minimal;
      } else {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dproj_intrinsic_minimal,
            de_ddistortion_minimal, de_dtd_minimal, de_dtr_minimal;
      }
    } else {
      if (fixCameraIntrinsicParams_[camIdx]) {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dExtrinsic_minimal,
            de_dtd_minimal, de_dtr_minimal;
      } else {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dExtrinsic_minimal,
            de_dproj_intrinsic_minimal, de_ddistortion_minimal, de_dtd_minimal,
            de_dtr_minimal;
      }
    }

    size_t cameraParamStartIndex =
        startIndexOfCameraParamsFast(kMainCameraIndex);
    std::vector<uint64_t> jmaFrameIds{poseId, anchorIds[0].frameId_,
                                      anchorIds[1].frameId_};
    for (int f = 0; f < 3; ++f) {
      uint64_t frameId = jmaFrameIds[f];
      auto smIter = statesMap_.find(frameId);
      size_t orderInCov =
          smIter->second.global.at(GlobalStates::T_WS).startIndexInCov;
      J_X->block<krd, kClonedStateMinimalDimen>(0, orderInCov -
                                                       cameraParamStartIndex)
          << de_dTWB_minimal[f],
          de_dSpeedAndBias_minimal[f].template topLeftCorner<krd, 3>();
    }

    *J_pfi = de_dPoint_minimal;
    *residual = -(*residual);
    break;
  }

  case okvis::ceres::ReprojectionErrorWithPapBase::kModelId: {
    int distortionDim;
    switch (distortionType) {
#define DISTORTION_MODEL_CASE(CameraGeometry)                                  \
  {                                                                            \
    std::shared_ptr<const CameraGeometry> targetCamera =                       \
        std::static_pointer_cast<const CameraGeometry>(baseCameraGeometry);    \
    observationError.reset(                                                    \
        new okvis::ceres::ReprojectionErrorWithPap<                            \
            CameraGeometry, ProjectionOptFXY_CXY, Extrinsic_p_BC_q_BC>(        \
            targetCamera, obs, obsCov, observationIndex, pointDataPtr));       \
    distortionDim = CameraGeometry::distortion_t::NumDistortionIntrinsics;     \
  }

      DISTORTION_MODEL_NO_NODISTORTION_SWITCH_CASES

#undef DISTORTION_MODEL_CASE
    }
    OKVIS_ASSERT_TRUE(
        Exception, false,
        "ReprojectionErrorWithPap Jacobian computation is not maintained!");

    std::vector<int> anchorObservationIndices =
        pointDataPtr->anchorObservationIds();
    std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
        anchorPoseBlockPtrs;
    anchorPoseBlockPtrs.reserve(2);
    std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
        anchorSpeedAndBiasBlockPtrs;
    anchorSpeedAndBiasBlockPtrs.reserve(2);
    for (auto anchorObsId : anchorObservationIndices) {
      anchorPoseBlockPtrs.push_back(
          pointDataPtr->poseParameterBlockPtr(anchorObsId));
      anchorSpeedAndBiasBlockPtrs.push_back(
          pointDataPtr->speedAndBiasParameterBlockPtr(anchorObsId));
    }

    double const *const parameters[] = {
        poseParamBlockPtr->parameters(),
        anchorPoseBlockPtrs[0]->parameters(),
        anchorPoseBlockPtrs[1]->parameters(),
        pointLandmark.data(),
        T_BCt.parameterPtr(),
        intrinsicParams.data(),
        intrinsicParams.data() + projIntrinsicDim,
        trParamBlockPtr->parameters(),
        tdParamBlockPtr->parameters(),
        sbParamBlockPtr->parameters(),
        anchorSpeedAndBiasBlockPtrs[0]->parameters(),
        anchorSpeedAndBiasBlockPtrs[1]->parameters()};

    const int krd = okvis::ceres::ReprojectionErrorWithPapBase::kNumResiduals;
    const int kPoseNumber = 3;
    // The elements are de_dTWBj, de_dTWBmi, de_dTWBai.
    std::vector<Eigen::Matrix<double, krd, 7, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 7, Eigen::RowMajor>>>
        de_dTWB(kPoseNumber);
    std::vector<Eigen::Matrix<double, krd, 6, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 6, Eigen::RowMajor>>>
        de_dTWB_minimal(kPoseNumber);
    std::vector<Eigen::Matrix<double, krd, 9, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 9, Eigen::RowMajor>>>
        de_dSpeedAndBias(kPoseNumber);
    std::vector<Eigen::Matrix<double, krd, 9, Eigen::RowMajor>,
                Eigen::aligned_allocator<
                    Eigen::Matrix<double, krd, 9, Eigen::RowMajor>>>
        de_dSpeedAndBias_minimal(kPoseNumber);

    Eigen::Matrix<double, krd, 4, Eigen::RowMajor> de_dPoint;
    Eigen::Matrix<double, krd, 3, Eigen::RowMajor> de_dPoint_minimal;
    Eigen::Matrix<double, krd, Extrinsic_p_BC_q_BC::kGlobalDim, Eigen::RowMajor>
        de_dExtrinsic;
    Eigen::Matrix<double, krd, Extrinsic_p_BC_q_BC::kNumParams, Eigen::RowMajor>
        de_dExtrinsic_minimal;

    Eigen::Matrix<double, krd, ProjectionOptFXY_CXY::kNumParams,
                  Eigen::RowMajor>
        de_dproj_intrinsic;
    Eigen::Matrix<double, krd, ProjectionOptFXY_CXY::kNumParams,
                  Eigen::RowMajor>
        de_dproj_intrinsic_minimal;
    Eigen::Matrix<double, krd, -1, Eigen::RowMajor> de_ddistortion(
        krd, distortionDim);
    Eigen::Matrix<double, krd, -1, Eigen::RowMajor> de_ddistortion_minimal(
        krd, distortionDim);
    Eigen::Matrix<double, krd, 1> de_dtr;
    Eigen::Matrix<double, krd, 1> de_dtr_minimal;
    Eigen::Matrix<double, krd, 1> de_dtd;
    Eigen::Matrix<double, krd, 1> de_dtd_minimal;

    double *jacobians[] = {de_dTWB[0].data(),
                           de_dTWB[1].data(),
                           de_dTWB[2].data(),
                           de_dPoint.data(),
                           de_dExtrinsic.data(),
                           de_dproj_intrinsic.data(),
                           de_ddistortion.data(),
                           de_dtr.data(),
                           de_dtd.data(),
                           de_dSpeedAndBias[0].data(),
                           de_dSpeedAndBias[1].data(),
                           de_dSpeedAndBias[2].data()};
    double *jacobiansMinimal[] = {de_dTWB_minimal[0].data(),
                                  de_dTWB_minimal[1].data(),
                                  de_dTWB_minimal[2].data(),
                                  de_dPoint_minimal.data(),
                                  de_dExtrinsic_minimal.data(),
                                  de_dproj_intrinsic_minimal.data(),
                                  de_ddistortion_minimal.data(),
                                  de_dtr_minimal.data(),
                                  de_dtd_minimal.data(),
                                  de_dSpeedAndBias_minimal[0].data(),
                                  de_dSpeedAndBias_minimal[1].data(),
                                  de_dSpeedAndBias_minimal[2].data()};
    bool evaluateOk = observationError->EvaluateWithMinimalJacobians(
        parameters, residual->data(), jacobians, jacobiansMinimal);
    const std::vector<AnchorFrameIdentifier> &anchorIds =
        pointDataPtr->anchorIds();
    if (evaluateOk) {
      status = swift_vio::MeasurementJacobianStatus::Successful;
    } else {
      if (anchorIds[0].frameId_ == poseId) {
        status =
            swift_vio::MeasurementJacobianStatus::MainAnchorProjectionFailed;
      } else if (anchorIds[1].frameId_ == poseId) {
        status = swift_vio::MeasurementJacobianStatus::
            AssociateAnchorProjectionFailed;
      }
    }
    int cameraParamsDim = cameraParamsMinimalDimen();
    J_X->setZero();
    if (fixCameraExtrinsicParams_[camIdx]) {
      if (fixCameraIntrinsicParams_[camIdx]) {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dtd_minimal,
            de_dtr_minimal;
      } else {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dproj_intrinsic_minimal,
            de_ddistortion_minimal, de_dtd_minimal, de_dtr_minimal;
      }
    } else {
      if (fixCameraIntrinsicParams_[camIdx]) {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dExtrinsic_minimal,
            de_dtd_minimal, de_dtr_minimal;
      } else {
        J_X->topLeftCorner(krd, cameraParamsDim) << de_dExtrinsic_minimal,
            de_dproj_intrinsic_minimal, de_ddistortion_minimal, de_dtd_minimal,
            de_dtr_minimal;
      }
    }

    size_t cameraParamStartIndex =
        startIndexOfCameraParamsFast(kMainCameraIndex);
    std::vector<uint64_t> jmaFrameIds{poseId, anchorIds[0].frameId_,
                                      anchorIds[1].frameId_};
    for (int f = 0; f < 3; ++f) {
      uint64_t frameId = jmaFrameIds[f];
      auto smIter = statesMap_.find(frameId);
      size_t orderInCov =
          smIter->second.global.at(GlobalStates::T_WS).startIndexInCov;
      J_X->block<krd, kClonedStateMinimalDimen>(0, orderInCov -
                                                       cameraParamStartIndex)
          << de_dTWB_minimal[f],
          de_dSpeedAndBias_minimal[f].template topLeftCorner<krd, 3>();
    }

    *J_pfi = de_dPoint_minimal;
    *residual = -(*residual);
    break;
  }
  default:
    MODEL_DOES_NOT_EXIST_EXCEPTION
    break;
  }
  return status;
}

bool HybridFilter::featureJacobian(
    const okvis::MapPoint &mp, swift_vio::PointLandmark *pointLandmark,
    Eigen::MatrixXd &H_oi, Eigen::Matrix<double, Eigen::Dynamic, 1> &r_oi,
    Eigen::MatrixXd &R_oi, Eigen::Matrix<double, Eigen::Dynamic, 3> *pH_fi,
    std::vector<uint64_t> *orderedCulledFrameIds) const {
  // all observations for this feature point
  Eigen::AlignedVector<Eigen::Vector2d> obsInPixel;
  std::vector<double> imageNoiseStd; // std noise in pixels

  std::shared_ptr<swift_vio::PointSharedData> pointDataPtr(new swift_vio::PointSharedData());
  swift_vio::TriangulationStatus status = triangulateMapPoint(
      mp, obsInPixel, *pointLandmark, imageNoiseStd,
      pointDataPtr.get(), orderedCulledFrameIds, optimizationOptions_.useEpipolarConstraint);
  if (!status.triangulationOk) {
    return false;
  }

  if (orderedCulledFrameIds) {
    pointDataPtr->removeExtraObservations(*orderedCulledFrameIds, &imageNoiseStd);
  }

  computeHTimer.start();
  const size_t gravityDimInCov = imuParametersVec_.at(0)->estimateGravityDirection ? 2u : 0u;
  // dimension of variables used in computing feature Jacobians, including
  // gravity direction, camera intrinsics and cloned states except the most recent one
  // in which an observation should never occur for a MSCKF feature.
  int featureVariableDimen = gravityDimInCov + minimalDimOfAllCameraParams() +
                             kClonedStateMinimalDimen * (statesMap_.size() - 1);
  if (pH_fi == NULL) {
    CHECK_NE(statesMap_.rbegin()->first, pointDataPtr->lastFrameId())
        << "The landmark should not be observed by the latest frame for an "
           "MSCKF feature.";
  } else {
    featureVariableDimen += 9;
  }
  pointDataPtr->computePoseAndVelocityForJacobians();
  pointDataPtr->computeSharedJacobians(optimizationOptions_.cameraObservationModelId);

  size_t numObservations = pointDataPtr->numObservations();
  Eigen::AlignedVector<Eigen::Matrix<double, 2, 3>> vJ_pfi;
  Eigen::AlignedVector<Eigen::Matrix<double, 2, 1>> vri;  // residuals for feature i
  vJ_pfi.reserve(numObservations);
  vri.reserve(numObservations);

  // containers of the above Jacobians for all observations of a mappoint
  Eigen::AlignedVector<Eigen::Matrix<double, 2, Eigen::Dynamic>> vJ_X;
  vJ_X.reserve(numObservations);

  size_t numValidObs = 0u;
  auto observationIter = pointDataPtr->begin();
  auto imageNoiseIter = imageNoiseStd.begin();
  // compute Jacobians for a measurement in image j of the current feature i
  for (size_t observationIndex = 0; observationIndex < numObservations; ++observationIndex) {
    Eigen::Matrix<double, 2, Eigen::Dynamic> J_x(2, featureVariableDimen);
    Eigen::Matrix<double, 2, 3> J_pfi;
    Eigen::Vector2d residual;
    bool validJacobian = measurementJacobian(
        *pointLandmark, obsInPixel[observationIndex],
        observationIndex, pointDataPtr, &J_x, &J_pfi, &residual);
    if (!validJacobian) {
        ++observationIter;
        imageNoiseIter = imageNoiseStd.erase(imageNoiseIter);
        imageNoiseIter = imageNoiseStd.erase(imageNoiseIter);
        continue;
    }

    vri.push_back(residual);
    vJ_X.push_back(J_x);
    vJ_pfi.push_back(J_pfi);

    ++numValidObs;
    ++observationIter;
    imageNoiseIter += 2;
  }
  if (numValidObs < pointLandmarkOptions_.minTrackLengthForMsckf) {
    computeHTimer.stop();
    return false;
  }

  // Now we stack the Jacobians and marginalize the point position related
  // dimensions by projecting \f$H_{x_i}\f$ onto the nullspace of $H_{f^i}$.
  Eigen::MatrixXd H_xi(2 * numValidObs, featureVariableDimen);
  Eigen::MatrixXd H_fi(2 * numValidObs, 3);
  Eigen::Matrix<double, Eigen::Dynamic, 1> ri(2 * numValidObs, 1);
  Eigen::MatrixXd Ri =
      Eigen::MatrixXd::Identity(2 * numValidObs, 2 * numValidObs);
  for (size_t saga = 0; saga < numValidObs; ++saga) {
    size_t saga2 = saga * 2;
    H_xi.block(saga2, 0, 2, featureVariableDimen) = vJ_X[saga];
    H_fi.block<2, 3>(saga2, 0) = vJ_pfi[saga];
    ri.segment<2>(saga2) = vri[saga];
    Ri(saga2, saga2) = imageNoiseStd[saga2] * imageNoiseStd[saga2];
    Ri(saga2 + 1, saga2 + 1) = imageNoiseStd[saga2 + 1] * imageNoiseStd[saga2 + 1];
  }

  if (pH_fi) { // this point is to be included in the state vector.
    r_oi = ri;
    H_oi = H_xi;
    R_oi = Ri;
    *pH_fi = H_fi;
  } else {
    int columnRankHf = status.raysParallel ? 2 : 3;
    // 2nx(2n-ColumnRank), n==numValidObs
    Eigen::MatrixXd nullQ = FilterHelper::leftNullspaceWithRankCheck(H_fi, columnRankHf);

    r_oi.noalias() = nullQ.transpose() * ri;
    H_oi.noalias() = nullQ.transpose() * H_xi;
    R_oi = nullQ.transpose() * (Ri * nullQ).eval();
  }

  vri.clear();
  vJ_pfi.clear();
  vJ_X.clear();
  computeHTimer.stop();
  return true;
}

bool HybridFilter::slamFeatureJacobian(const okvis::MapPoint &mp,
                                       const PointLandmark &homoPointRep,
                                       Eigen::MatrixXd &H_x,
                                       Eigen::Matrix<double, -1, 1> &r_i,
                                       Eigen::MatrixXd &R_i,
                                       Eigen::MatrixXd &subH_f) const {
  std::shared_ptr<swift_vio::PointSharedData> pointDataPtr(new swift_vio::PointSharedData());

  std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>> obsInPixel;
  obsInPixel.reserve(2);
  std::vector<double> imageNoiseStd;
  imageNoiseStd.reserve(4);

  if (pointLandmarkOptions_.landmarkModelId ==
      swift_vio::InverseDepthParameterization::kModelId) {
    // add the observation for anchor camera frame to simplify computing Jacobians.
    okvis::KeypointIdentifier anchorFrameId(mp.anchorStateId, mp.anchorCameraId, 0u);
    auto itObs = std::find_if(
        mp.observations.begin(), mp.observations.end(),
        [anchorFrameId](const std::pair<okvis::KeypointIdentifier, uint64_t> &v) {
          return v.first.frameId == anchorFrameId.frameId &&
                 v.first.cameraIndex == anchorFrameId.cameraIndex;
        });
    OKVIS_ASSERT_FALSE(Exception, itObs == mp.observations.end(),
                       "Anchor observation not found!");

    uint64_t poseId = mp.anchorStateId;
    Eigen::Vector2d measurement;
    auto multiFrameIter = multiFramePtrMap_.find(poseId);
    okvis::MultiFramePtr multiFramePtr = multiFrameIter->second;
    multiFramePtr->getKeypoint(itObs->first.cameraIndex,
                               itObs->first.keypointIndex, measurement);
    okvis::Time imageTimestamp =
        multiFramePtr->timestamp(itObs->first.cameraIndex);
    std::shared_ptr<const okvis::cameras::CameraBase> cameraGeometry =
        cameraRig_.getCameraGeometry(itObs->first.cameraIndex);
    uint32_t imageHeight = cameraGeometry->imageHeight();
    obsInPixel.push_back(measurement);

    double kpSize = 1.0;
    multiFramePtr->getKeypointSize(itObs->first.cameraIndex,
                                   itObs->first.keypointIndex, kpSize);
    double sigma = kpSize / 8;
    imageNoiseStd.push_back(sigma);
    imageNoiseStd.push_back(sigma);

    std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr;
    getGlobalStateParameterBlockPtr(poseId, GlobalStates::T_WS,
                                    parameterBlockPtr);

    double kpN = measurement[1] / imageHeight - 0.5;
    pointDataPtr->addKeypointObservation(itObs->first, parameterBlockPtr, kpN,
                                         imageTimestamp);

    AnchorFrameIdentifier anchorId{mp.anchorStateId, mp.anchorCameraId, 0u};
    pointDataPtr->setAnchors({anchorId});
  }

  // add observations in images of the current frame.
  uint64_t currFrameId = currentFrameId();
  int cameraId = -1;
  size_t numNewObservations = 0u;
  for (auto itObs = mp.observations.rbegin(), iteObs = mp.observations.rend();
       itObs != iteObs; ++itObs) {
    if (itObs->first.frameId == currFrameId) {
      if (static_cast<int>(itObs->first.cameraIndex) == cameraId) { // avoid double observations.
//        LOG(WARNING) << "The OKVIS frontend may associate one landmark with two observations in the same image!";
        continue;
      }
      uint64_t poseId = itObs->first.frameId;
      cameraId = itObs->first.cameraIndex;
      Eigen::Vector2d measurement;
      auto multiFrameIter = multiFramePtrMap_.find(poseId);
      okvis::MultiFramePtr multiFramePtr = multiFrameIter->second;
      multiFramePtr->getKeypoint(itObs->first.cameraIndex,
                                 itObs->first.keypointIndex, measurement);
      okvis::Time imageTimestamp = multiFramePtr->timestamp(itObs->first.cameraIndex);
      obsInPixel.push_back(measurement);

      double kpSize = 1.0;
      multiFramePtr->getKeypointSize(itObs->first.cameraIndex,
                                     itObs->first.keypointIndex, kpSize);

      double sigma = kpSize / 8;
      imageNoiseStd.push_back(sigma);
      imageNoiseStd.push_back(sigma);

      std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr;
      getGlobalStateParameterBlockPtr(poseId, GlobalStates::T_WS, parameterBlockPtr);

      std::shared_ptr<const okvis::cameras::CameraBase> cameraGeometry =
          cameraRig_.getCameraGeometry(itObs->first.cameraIndex);
      uint32_t imageHeight = cameraGeometry->imageHeight();
      double kpN = measurement[1] / imageHeight - 0.5;
      pointDataPtr->addKeypointObservation(
            itObs->first, parameterBlockPtr, kpN, imageTimestamp);
      ++numNewObservations;
    } else {
      break;
    }
  }

  OKVIS_ASSERT_TRUE_DBG(Exception,
                        1u <= numNewObservations &&
                            numNewObservations <= cameraRig_.numberCameras(),
                        "Landmark observations " << numNewObservations
                                                 << " unexpected!");

  propagatePoseAndVelocityForMapPoint(pointDataPtr.get());

  computeHTimer.start();
  const size_t gravityDimInCov = imuParametersVec_.at(0)->estimateGravityDirection ? 2u : 0u;
  // dimension of variables used in computing feature Jacobians, including
  // gravity direction, camera intrinsics, and all cloned states.
  int featureVariableDimen = gravityDimInCov + minimalDimOfAllCameraParams() +
                             kClonedStateMinimalDimen * statesMap_.size();

  pointDataPtr->computePoseAndVelocityForJacobians();
  pointDataPtr->computeSharedJacobians(optimizationOptions_.cameraObservationModelId);

  auto observationIter = pointDataPtr->begin();
  auto imageNoiseIter = imageNoiseStd.begin();
  size_t observationIndex = 0u;

  if (pointLandmarkOptions_.landmarkModelId ==
      swift_vio::InverseDepthParameterization::kModelId) {
    // skip the anchor frame observation.
    ++observationIter;
    imageNoiseIter += 2;
    ++observationIndex;
  } // else pass
  size_t numObservations = pointDataPtr->numObservations();
  // compute Jacobians for all observations in the current frame.
  Eigen::AlignedVector<Eigen::Matrix<double, 2, Eigen::Dynamic>> vJ_X;
  vJ_X.reserve(numObservations);
  Eigen::AlignedVector<Eigen::Matrix<double, 2, 3>> vJ_pfi;
  Eigen::AlignedVector<Eigen::Matrix<double, 2, 1>> vri;
  vJ_pfi.reserve(numObservations);
  vri.reserve(numObservations);

  size_t numValidObs = 0u;
  for (; observationIndex < numObservations; ++observationIndex) {
    Eigen::Matrix<double, 2, Eigen::Dynamic> J_x(2, featureVariableDimen);
    Eigen::Matrix<double, 2, 3> J_pfi;
    Eigen::Vector2d residual;
    // TODO(jhuai): A point in the state vector and expressed in the world frame should
    // use its first estimate in computing Jacobians for consistency.
    // An earlier linearization point is not needed for anchored inverse depth parameterization.
    bool validJacobian = measurementJacobian(
        homoPointRep, obsInPixel[observationIndex],
        observationIndex, pointDataPtr, &J_x, &J_pfi, &residual);
    if (!validJacobian) {
        ++observationIter;
        imageNoiseIter = imageNoiseStd.erase(imageNoiseIter);
        imageNoiseIter = imageNoiseStd.erase(imageNoiseIter);
        continue;
    }
    vri.push_back(residual);
    vJ_X.push_back(J_x);
    vJ_pfi.push_back(J_pfi);

    ++numValidObs;
    ++observationIter;
    imageNoiseIter += 2;
  }

  H_x.resize(2 * numValidObs, featureVariableDimen);
  subH_f.resize(2 * numValidObs, 3);
  r_i.resize(2 * numValidObs, 1);
  R_i = Eigen::MatrixXd::Identity(2 * numValidObs, 2 * numValidObs);
  for (size_t saga = 0; saga < numValidObs; ++saga) {
    size_t saga2 = saga * 2;
    H_x.block(saga2, 0, 2, featureVariableDimen) = vJ_X[saga];
    subH_f.block<2, 3>(saga2, 0) = vJ_pfi[saga];
    r_i.segment<2>(saga2) = vri[saga];
    R_i(saga2, saga2) = imageNoiseStd[saga2] * imageNoiseStd[saga2];
    R_i(saga2 + 1, saga2 + 1) = imageNoiseStd[saga2 + 1] * imageNoiseStd[saga2 + 1];
  }

  vri.clear();
  vJ_pfi.clear();
  vJ_X.clear();
  computeHTimer.stop();
  return numValidObs > 0;
}

void HybridFilter::updateImuAugmentedStates(
    const States& stateInQuestion, const Eigen::VectorXd deltaAugmentedParams) {
  const int imuIdx = 0;
  int imuModelId = imuRig_.getModelId(imuIdx);
  switch (imuModelId) {
    case Imu_BG_BA::kModelId:
      return;
    case Imu_BG_BA_TG_TS_TA::kModelId: {
      uint64_t TGId = stateInQuestion.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TG)
                          .id;
      std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tgParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::ShapeMatrixParamBlock>(
              mapPtr_->parameterBlockPtr(TGId));
      Eigen::Matrix<double, 9, 1> sm = tgParamBlockPtr->estimate();
      tgParamBlockPtr->setEstimate(sm + deltaAugmentedParams.head<9>());

      uint64_t TSId = stateInQuestion.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TS)
                          .id;
      std::shared_ptr<okvis::ceres::ShapeMatrixParamBlock> tsParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::ShapeMatrixParamBlock>(
              mapPtr_->parameterBlockPtr(TSId));
      sm = tsParamBlockPtr->estimate();
      tsParamBlockPtr->setEstimate(sm + deltaAugmentedParams.segment<9>(9));

      uint64_t TAId = stateInQuestion.sensors.at(SensorStates::Imu)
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
    const States &stateInQuestion,
    StatePointerAndEstimateList *currentStates) const {
  const int imuIdx = 0;
  int imuModelId = imuRig_.getModelId(imuIdx);
  switch (imuModelId) {
  case Imu_BG_BA::kModelId:
    break;
  case Imu_BG_BA_TG_TS_TA::kModelId: {
    uint64_t TGId = stateInQuestion.sensors.at(SensorStates::Imu)
                        .at(imuIdx)
                        .at(ImuSensorStates::TG)
                        .id;
    std::shared_ptr<const okvis::ceres::ShapeMatrixParamBlock> tgParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::ShapeMatrixParamBlock>(
            mapPtr_->parameterBlockPtr(TGId));
    currentStates->emplace_back(tgParamBlockPtr, tgParamBlockPtr->estimate());
    uint64_t TSId = stateInQuestion.sensors.at(SensorStates::Imu)
                        .at(imuIdx)
                        .at(ImuSensorStates::TS)
                        .id;
    std::shared_ptr<const okvis::ceres::ShapeMatrixParamBlock> tsParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::ShapeMatrixParamBlock>(
            mapPtr_->parameterBlockPtr(TSId));
    currentStates->emplace_back(tsParamBlockPtr, tsParamBlockPtr->estimate());
    uint64_t TAId = stateInQuestion.sensors.at(SensorStates::Imu)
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

void HybridFilter::updateCameraSensorStates(const States& stateInQuestion,
                                            const Eigen::VectorXd& deltaX) {
  size_t camParamIndex = startIndexOfCameraParamsFast(0u);
  const int numCameras = cameraRig_.numberCameras();
  for (int camIdx = 0; camIdx < numCameras; ++camIdx) {
    // It has been shown that estimating the extrinsic parameter T_ClCr performs
    // better than estimating T_SCr. see eq(5) in A comparative analysis of
    // tightly-coupled monocular, binocular, and stereo VINS.
    // Therefore, we may save T_C0Ci in place of T_SCi.
    if (!fixCameraExtrinsicParams_[camIdx]) {
      uint64_t extrinsicId = stateInQuestion.sensors.at(SensorStates::Camera)
                                 .at(camIdx)
                                 .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
                                 .id;
      std::shared_ptr<okvis::ceres::PoseParameterBlock> extrinsicParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
              mapPtr_->parameterBlockPtr(extrinsicId));

      okvis::kinematics::Transformation T_XC = extrinsicParamBlockPtr->estimate();
      int extrinsicOptModelId = cameraRig_.getExtrinsicOptMode(camIdx);
      int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDimen(camIdx);
//      Eigen::Vector3d t_XC;
//      Eigen::Quaterniond q_XC;
//      ExtrinsicModelUpdateState(extrinsicOptModelId, T_XC.r(), T_XC.q(),
//                                deltaX.segment(camParamIndex, minExtrinsicDim),
//                                &t_XC, &q_XC);

      ExtrinsicModelOplus(extrinsicOptModelId, deltaX.data() + camParamIndex, &T_XC);

      extrinsicParamBlockPtr->setEstimate(T_XC);
      camParamIndex += minExtrinsicDim;
    }

    if (!fixCameraIntrinsicParams_[camIdx]) {
      const int minProjectionDim =
          cameraRig_.getMinimalProjectionDimen(camIdx);
      uint64_t intrinsicId = stateInQuestion.sensors.at(SensorStates::Camera)
                                 .at(camIdx)
                                 .at(okvis::EstimatorBase::CameraSensorStates::Intrinsics)
                                 .id;
      std::shared_ptr<okvis::ceres::EuclideanParamBlock> intrinsicParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::EuclideanParamBlock>(
              mapPtr_->parameterBlockPtr(intrinsicId));
      Eigen::VectorXd cameraIntrinsics =
          intrinsicParamBlockPtr->estimate() +
          deltaX.segment(camParamIndex, minProjectionDim);
      intrinsicParamBlockPtr->setEstimate(cameraIntrinsics);
      camParamIndex += minProjectionDim;

      const int nDistortionCoeffDim = cameraRig_.getDistortionDimen(camIdx);
      uint64_t distortionId = stateInQuestion.sensors.at(SensorStates::Camera)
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

    uint64_t tdId = stateInQuestion.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TD)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> tdParamBlockPtr =
        mapPtr_->parameterBlockPtr(tdId);
    tdParamBlockPtr->parameters()[0] += deltaX(camParamIndex);
    camParamIndex += 1;

    uint64_t trId = stateInQuestion.sensors.at(SensorStates::Camera)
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
    const States& stateInQuestion, StatePointerAndEstimateList* currentStates,
    size_t camIdx) const {
  if (!fixCameraExtrinsicParams_[camIdx]) {
    uint64_t extrinsicId = stateInQuestion.sensors.at(SensorStates::Camera)
                               .at(camIdx)
                               .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
                               .id;
    std::shared_ptr<const okvis::ceres::ParameterBlock> extrinsicBlockPtr =
            mapPtr_->parameterBlockPtr(extrinsicId);
    Eigen::Map<const Eigen::Matrix<double, 7, 1>> T_XC(
        extrinsicBlockPtr->parameters());
    currentStates->emplace_back(extrinsicBlockPtr, T_XC);
  }

  if (!fixCameraIntrinsicParams_[camIdx]) {
    uint64_t intrinsicId = stateInQuestion.sensors.at(SensorStates::Camera)
                               .at(camIdx)
                               .at(okvis::EstimatorBase::CameraSensorStates::Intrinsics)
                               .id;
    std::shared_ptr<const okvis::ceres::EuclideanParamBlock> intrinsicParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::EuclideanParamBlock>(
            mapPtr_->parameterBlockPtr(intrinsicId));
    currentStates->emplace_back(intrinsicParamBlockPtr, intrinsicParamBlockPtr->estimate());

    uint64_t distortionId = stateInQuestion.sensors.at(SensorStates::Camera)
                                .at(camIdx)
                                .at(okvis::EstimatorBase::CameraSensorStates::Distortion)
                                .id;
    std::shared_ptr<const okvis::ceres::EuclideanParamBlock> distortionParamBlockPtr =
        std::static_pointer_cast<const okvis::ceres::EuclideanParamBlock>(
            mapPtr_->parameterBlockPtr(distortionId));
    currentStates->emplace_back(distortionParamBlockPtr, distortionParamBlockPtr->estimate());
  }

  uint64_t tdId = stateInQuestion.sensors.at(SensorStates::Camera)
                      .at(camIdx)
                      .at(okvis::EstimatorBase::CameraSensorStates::TD)
                      .id;
  std::shared_ptr<const okvis::ceres::ParameterBlock> tdParamBlockPtr =
          mapPtr_->parameterBlockPtr(tdId);
  currentStates->emplace_back(tdParamBlockPtr, Eigen::Matrix<double, 1, 1>(tdParamBlockPtr->parameters()));

  uint64_t trId = stateInQuestion.sensors.at(SensorStates::Camera)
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
  const States& stateInQuestion = lastElementIterator->second;
  uint64_t stateId = stateInQuestion.id;

  // nav states
  std::shared_ptr<const okvis::ceres::ParameterBlock> poseParamBlockPtr =
          mapPtr_->parameterBlockPtr(stateId);
  Eigen::Map<const Eigen::Matrix<double, 7, 1>> T_WS(
      poseParamBlockPtr->parameters());
  currentStates->emplace_back(poseParamBlockPtr, T_WS);
  const int imuIdx = 0;
  uint64_t SBId = stateInQuestion.sensors.at(SensorStates::Imu)
                      .at(imuIdx)
                      .at(ImuSensorStates::SpeedAndBias)
                      .id;
  std::shared_ptr<const okvis::ceres::SpeedAndBiasParameterBlock> sbParamBlockPtr =
      std::static_pointer_cast<const okvis::ceres::SpeedAndBiasParameterBlock>(
          mapPtr_->parameterBlockPtr(SBId));
  currentStates->emplace_back(sbParamBlockPtr, sbParamBlockPtr->estimate());

  cloneImuAugmentedStates(stateInQuestion, currentStates);

  if (imuParametersVec_.at(0)->estimateGravityDirection) {
    uint64_t gWId =
        stateInQuestion.global.at(GlobalStates::GravityDirection).id;
    std::shared_ptr<const okvis::ceres::NormalVectorParameterBlock>
        paramBlockPtr = std::static_pointer_cast<
            const okvis::ceres::NormalVectorParameterBlock>(
            mapPtr_->parameterBlockPtr(gWId));
    currentStates->emplace_back(paramBlockPtr, paramBlockPtr->estimate());
  }

  for (size_t j = 0u; j < cameraRig_.numberCameras(); ++j) {
    cloneCameraParameterStates(stateInQuestion, currentStates, j);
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
  okvis::ceres::PoseLocalParameterization::minus(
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

  if (imuParametersVec_.at(0)->estimateGravityDirection) {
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
  for (size_t camIdx = 0u; camIdx < cameraRig_.numberCameras(); ++camIdx) {
    if (!fixCameraExtrinsicParams_[camIdx]) {
      int extrinsicOptModelId = cameraRig_.getExtrinsicOptMode(camIdx);
      int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDimen(camIdx);
      Eigen::VectorXd delta(minExtrinsicDim);
      ExtrinsicModelOminus(
          extrinsicOptModelId,
          refStates.at(stateBlockIndex).parameterBlockPtr->parameters(),
          refStates.at(stateBlockIndex).parameterEstimate.data(), delta.data());
      deltaX->segment(covStateIndex, minExtrinsicDim) = delta;
      covStateIndex += minExtrinsicDim;
      ++stateBlockIndex;
    }

    if (!fixCameraIntrinsicParams_[camIdx]) {
      const int minProjectionDim =
          cameraRig_.getMinimalProjectionDimen(camIdx);
      Eigen::Map<const Eigen::VectorXd> cameraIntrinsics(
          refStates.at(stateBlockIndex).parameterBlockPtr->parameters(),
          minProjectionDim);
      deltaX->segment(covStateIndex, minProjectionDim) =
          refStates.at(stateBlockIndex).parameterEstimate - cameraIntrinsics;
      covStateIndex += minProjectionDim;
      ++stateBlockIndex;

      const int distortionCoeffDim = cameraRig_.getDistortionDimen(camIdx);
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
    okvis::ceres::PoseLocalParameterization::minus(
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
  const States& stateInQuestion = lastElementIterator->second;
  uint64_t stateId = stateInQuestion.id;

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
  uint64_t SBId = stateInQuestion.sensors.at(SensorStates::Imu)
                      .at(imuIdx)
                      .at(ImuSensorStates::SpeedAndBias)
                      .id;
  std::shared_ptr<okvis::ceres::SpeedAndBiasParameterBlock> sbParamBlockPtr =
      std::static_pointer_cast<okvis::ceres::SpeedAndBiasParameterBlock>(
          mapPtr_->parameterBlockPtr(SBId));
  okvis::SpeedAndBiases sb = sbParamBlockPtr->estimate();
  sbParamBlockPtr->setEstimate(sb + deltaX.segment<9>(6));

  int imuIntrinsicDim = imuRig_.getAugmentedMinimalDim(0);
  updateImuAugmentedStates(stateInQuestion, deltaX.segment(15, imuIntrinsicDim));

  if (imuParametersVec_.at(0)->estimateGravityDirection) {
    uint64_t gWId = stateInQuestion.global.at(GlobalStates::GravityDirection).id;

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

  updateCameraSensorStates(stateInQuestion, deltaX);

  // Update cloned states except for the last one, the current state,
  // which is already updated early on.
  size_t jack = 0;
  auto finalIter = statesMap_.end();
  --finalIter;

  for (auto iter = statesMap_.begin(); iter != finalIter; ++iter, ++jack) {
    stateId = iter->first;
    size_t pOffset = startIndexOfClonedStatesFast() + kClonedStateMinimalDimen * jack;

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

  // update feature states.
  int numberLandmarks = 0;
  size_t lkStart = startIndexOfClonedStatesFast() + kClonedStateMinimalDimen * statesMap_.size();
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

bool HybridFilter::isWellInitialized() const {
  return modal_ == RunningNonlinEst;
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
        Exception, mapPoint.status.inState,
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

        if (obsIter->second) {
          mapPtr_->removeResidualBlock(
              reinterpret_cast<::ceres::ResidualBlockId>(obsIter->second));
        }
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
                          kClonedStateMinimalDimen * stateOrder;
    int stateEndIdInCov = stateStartIdInCov + kClonedStateMinimalDimen;

    FilterHelper::pruneSquareMatrix(stateStartIdInCov, stateEndIdInCov,
                                    &covariance_);
    removeState(frameid);
  }
  updateCovarianceIndex();
}

bool HybridFilter::tryToInitialize(
    std::shared_ptr<const okvis::MultiFrame> multiFrame, bool translationOccurred) {
  OKVIS_ASSERT_LE(Exception, (int)modal_, (int)Initializing,
                  "Why trying to initialize again?");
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
      if (frameCount >= optimizationOptions_.numImuFrames) {
        nonkeyframes.push_back(it->first);
      }
    }
  }

  LOG(INFO) << "#Keyframes " << keyframeCount << " dud nonkeyframes " << nonkeyframes.size();
  if (!translationOccurred) {
    removeExtraneousStatesAtStart(nonkeyframes);
    return false;
  }

  // compute optic flow for keypoint matches between frames.
  std::vector<std::pair<okvis::Duration, float>> meanDisparity;
  computeKeypointOpticFlow(kMainCameraIndex, &meanDisparity);
  float disparityAtStart = 0.f; // accumulate disparity in the first few frames.
  float accumTime = 0.f;
  int count = 0;
  int numCheckFrames = std::min(3, optimizationOptions_.numImuFrames - 1); // minus 1 for the relative motion.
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

  // remove redundant states and frames to avoid low disparity landmark matches.
  int numStates = static_cast<int>(statesMap_.size());
  int toRemove = numStates - (pointLandmarkOptions_.minTrackLengthForMsckf + 1);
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
  LOG(INFO) << "Remaining states " << statesMap_.size();

  // initialize the biases according to the disparity.
  // If the beginning frames have small disparities, then initialize biases by average IMU data.
  // Otherwise, we keep intact the biases initialized from external input which are usually zeros.
  float motionDisparityTol = 3.f; // of unit pixels.
  if (disparityAtStart < motionDisparityTol) {
    LOG(INFO) << "Small disparity at start. Update velocity by differencing and biases by averaging!";
    okvis::kinematics::Transformation T_WB0;
    get_T_WS(statesMap_.begin()->first, T_WB0);
    Eigen::Vector3d gravityB =
        T_WB0.C().transpose() * imuParametersVec_.at(0)->gravity();
    okvis::ImuMeasurement biases;
    okvis::ImuMeasurementDeque imuMeas =
        inertialMeasForStates_.find(staticStart, staticEnd);
    swift_vio::initBiasesFromStaticImu(imuMeas, gravityB, &biases);

    // reset the velocity and biases in the state parameter blocks.
    auto lastStateIt = statesMap_.begin();
    auto it = ++statesMap_.begin();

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

  modal_ = RunningNonlinEst;
  LOG(INFO) << "Backend initiailized!";
  return true;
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
          kClonedStateMinimalDimen * statesMap_.size() + 3 * orderedLandmarks_.size(),
      "Inconsistent rows of covariance matrix and number of states");

  int numCamPosePointStates = cameraParamPoseAndLandmarkMinimalDimen();
  size_t dimH_o[2] = {0, numCamPosePointStates - 3 * orderedLandmarks_.size() - kClonedStateMinimalDimen};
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
    if (it->second.status.measurementType == FeatureTrackStatus::kMsckfTrack) {
      msckfLandmarks.emplace_back(it->first, it->second.observations.size());
    } else if (it->second.status.measurementType ==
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
    bool isValidJacobian =
        featureJacobian(mapPoint, &landmark, H_oi, r_oi, R_oi);
    if (!isValidJacobian) {
      mapPoint.setMeasurementFate(
          FeatureTrackStatus::kComputingJacobiansFailed);
      continue;
    }
    if (!FilterHelper::gatingTest(H_oi, r_oi, R_oi, variableCov, optimizationOptions_.useMahalanobisGating)) {
      mapPoint.setMeasurementFate(FeatureTrackStatus::kPotentialOutlier);
      continue;
    }
    mapPoint.status.measurementFate = FeatureTrackStatus::kSuccessful;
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
    if (!FilterHelper::gatingTest(H_xf, r_i, R_i, variableCov2, optimizationOptions_.useMahalanobisGating)) {
      mapPoint.setMeasurementFate(FeatureTrackStatus::kPotentialOutlier);
      continue;
    }
    mapPoint.status.measurementFate = FeatureTrackStatus::kSuccessful;
    vr_i.push_back(r_i);
    vH_x.push_back(H_x);
    vH_f.push_back(H_f);
    vR_i.push_back(R_i);
    numSlamObservations += r_i.size();
  }
  VLOG(0) << "Used #MSCKF landmarks " << numMsckfLandmarks << " out of "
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
    if (it->second.status.inState) {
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
      it->second.initialized = true;
    } else {  // update landmark positions for visualization
      if (it->second.observations.size() < 3u) {
        it->second.pointHomog[3] = 0.0;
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
      swift_vio::TriangulationStatus status = triangulateMapPoint(
          it->second, obsInPixel, pointLandmark, keypointNoises, &psd, nullptr, false);
      if (status.triangulationOk) {
        it->second.initialized = true;
        it->second.quality = 1.0;
        it->second.pointHomog = pointLandmark.estimate();
      } else {
        it->second.quality = 0.0;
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
  size_t numCamPosePointStates = cameraParamPoseAndLandmarkMinimalDimen();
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
    if (pit->second.status.measurementType == FeatureTrackStatus::kSlamInitialization) {
      if (capacity <= numQualified) {
        pit->second.setMeasurementFate(FeatureTrackStatus::kLeftOver);
        continue;
      }
      swift_vio::PointLandmark pointLandmark(
          pit->first, pointLandmarkOptions_.landmarkModelId,
          landmarkParamizationPtr_.get());
      bool isValidJacobian =
          featureJacobian(pit->second, &pointLandmark, H_i, r_i, R_i, &H_fi);
      if (!isValidJacobian) {
        pit->second.setMeasurementFate(
            FeatureTrackStatus::kComputingJacobiansFailed);
        continue;
      }

      // jhuai: We assume that H_fi has full column rank. That is, the landmark is well observed.
      vio::leftNullspaceAndColumnSpace(H_fi, &Q2, &Q1);
      z_o = Q2.transpose() * r_i;
      H_o = Q2.transpose() * H_i;
      R_o = Q2.transpose() * R_i * Q2;

      if (!FilterHelper::gatingTest(H_o, z_o, R_o, variableCov, optimizationOptions_.useMahalanobisGating)) {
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
      }

      pit->second.status.inState = true;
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

    // TODO(jhuai): For now, we add homogeneous point parameter block to satisfy setLandmark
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
        LOG(WARNING) << "Failed to add block for landmark " << landmark.id();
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
        landmarksToAdd[j].setLinearizationPoint();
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
        cameraRig_.getCameraGeometry(itObs->first.cameraIndex);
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
          itObs->first, parameterBlockPtr, kpN, imageTimestamp);
  }
  return pointDataPtr->numObservations();
}

bool HybridFilter::hasLowDisparity(
    const std::vector<Eigen::Vector3d,
                      Eigen::aligned_allocator<Eigen::Vector3d>>& obsDirections,
    const std::vector<
        okvis::kinematics::Transformation,
        Eigen::aligned_allocator<okvis::kinematics::Transformation>>& T_WSs,
    const Eigen::AlignedVector<okvis::kinematics::Transformation>& T_BCs,
    const std::vector<size_t>& camIndices) const {
  Eigen::VectorXd intrinsics;
  cameraRig_.getCameraGeometry(0)->getIntrinsics(intrinsics);
  double focalLength = intrinsics[0];
  double keypointAStdDev = 0.8 * FLAGS_epipolar_sigma_keypoint_size / 12.0;
  const double fourthRoot2 = 1.1892071150;
  double raySigma = fourthRoot2 * keypointAStdDev / focalLength;
  Eigen::Vector3d rayA_inA = obsDirections.front().normalized();
  Eigen::Vector3d rayB_inB = obsDirections.back().normalized();
  size_t frontCamIdx = camIndices.front();
  size_t backCamIdx = camIndices.back();
  Eigen::Vector3d rayB_inA =
      (T_WSs.front().C() * T_BCs.at(frontCamIdx).C()).transpose() *
      T_WSs.back().C() * T_BCs.at(backCamIdx).C() * rayB_inB;
  return okvis::triangulation::hasLowDisparity(rayA_inA, rayB_inB, rayB_inA,
                                               raySigma);
}

void HybridFilter::propagatePoseAndVelocityForMapPoint(
    swift_vio::PointSharedData* pointDataPtr) const {
  std::vector<std::pair<uint64_t, size_t>> frameIds = pointDataPtr->frameIds();
  int observationIndex = 0;
  for (const std::pair<uint64_t, size_t>& frameAndCameraIndex : frameIds) {
    uint64_t frameId = frameAndCameraIndex.first;
    auto statesIter = statesMap_.find(frameId);
    pointDataPtr->setImuInfo(observationIndex, statesIter->second.timestamp,
                             statesIter->second.imuReadingWindow,
                             statesIter->second.positionVelocityLin);

    std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr;
    const int imuIdx = 0;
    getSensorStateParameterBlockPtr(frameId, imuIdx, SensorStates::Imu,
                                    ImuSensorStates::SpeedAndBias,
                                    parameterBlockPtr);
    pointDataPtr->setVelocityParameterBlockPtr(observationIndex,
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
      imuAugmentedParameterPtrs = getImuAugmentedParameterPtrs();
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
  size_t numCameras = cameraRig_.numberCameras();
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

bool HybridFilter::printStatesAndStdevs(std::ostream& stream) const {
  printNavStateAndBiases(stream, statesMap_.rbegin()->first);
  Eigen::Matrix<double, Eigen::Dynamic, 1> extraParams;
  getImuAugmentedStatesEstimate(&extraParams);
  if (extraParams.size() > 0) {
    stream << " " << extraParams.transpose().format(kSpaceInitFmt);
  }
  if (imuParametersVec_.at(0)->estimateGravityDirection) {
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

  size_t numCameras = cameraRig_.numberCameras();
  for (size_t camIdx = 0u; camIdx < numCameras; ++camIdx) {
    Eigen::VectorXd extrinsicParams;
    getVariableCameraExtrinsics(&extrinsicParams, camIdx);
    stream << " " << extrinsicParams.transpose().format(kSpaceInitFmt);

    Eigen::VectorXd cameraParams;
    getVariableCameraIntrinsics(&cameraParams, camIdx);
    stream << " " << cameraParams.transpose().format(kSpaceInitFmt);
  }

  const int stateDim = startIndexOfClonedStatesFast();
  Eigen::Matrix<double, Eigen::Dynamic, 1> variances =
      covariance_.topLeftCorner(stateDim, stateDim).diagonal();
  stream << " " << variances.cwiseSqrt().transpose().format(kSpaceInitFmt);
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
      ImuModelNameToId(imuParametersVec_.at(0)->model_type), &imuParameterNames);
  variableList.insert(variableList.end(), imuParameterNames.begin(),
                      imuParameterNames.end());
  if (imuParametersVec_.at(0)->estimateGravityDirection) {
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
      ImuModelNameToId(imuParametersVec_.at(0)->model_type), &imuParameterNames);
  minVarList.insert(minVarList.end(), imuParameterNames.begin(),
                      imuParameterNames.end());
  if (imuParametersVec_.at(0)->estimateGravityDirection) {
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

void HybridFilter::getVariableCameraIntrinsics(
    Eigen::Matrix<double, Eigen::Dynamic, 1> *cameraParams,
    size_t camIdx) const {
  Eigen::VectorXd projectionIntrinsics;
  Eigen::VectorXd distortionCoeffs;
  const uint64_t poseId = statesMap_.rbegin()->first;
  if (!fixCameraIntrinsicParams_[camIdx]) {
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
  size_t numCameras = cameraRig_.numberCameras();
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
HybridFilter::getImuAugmentedParameterPtrs() const {
  const int imuIdx = 0;
  int imuModelId = imuRig_.getModelId(imuIdx);
  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
      imuParameterPtrs;
  const States stateInQuestion = statesMap_.rbegin()->second;
  switch (imuModelId) {
    case Imu_BG_BA::kModelId:
      break;
    case Imu_BG_BA_TG_TS_TA::kModelId: {
      imuParameterPtrs.reserve(3);

      uint64_t TGId = stateInQuestion.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TG)
                          .id;
      imuParameterPtrs.push_back(mapPtr_->parameterBlockPtr(TGId));
      uint64_t TSId = stateInQuestion.sensors.at(SensorStates::Imu)
                          .at(imuIdx)
                          .at(ImuSensorStates::TS)
                          .id;
      imuParameterPtrs.push_back(mapPtr_->parameterBlockPtr(TSId));

      uint64_t TAId = stateInQuestion.sensors.at(SensorStates::Imu)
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
    Eigen::Matrix<double, Eigen::Dynamic, 1>* extraParams) const {
  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>> imuAugmentedParamPtrs =
      getImuAugmentedParameterPtrs();
  swift_vio::getImuAugmentedStatesEstimate(imuAugmentedParamPtrs, extraParams, imuRig_.getModelId(0));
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
      ImuModelNameToId(imuParametersVec_.at(0)->model_type),
      &desiredImuIntrinsicStdevs);
  return desiredImuIntrinsicStdevs;
}

Eigen::VectorXd HybridFilter::getDesiredCameraParamStdevs() const {
  Eigen::VectorXd desiredCameraParamStdevs;
  desiredCameraParamStdevs.resize(minimalDimOfAllCameraParams());
  int index = 0;
  size_t numCameras = cameraNoiseParametersVec_.size();
  for (size_t j = 0u; j < numCameras; ++j) {
    if (!fixCameraExtrinsicParams_[j]) {
      Eigen::VectorXd camExtrinsicStdevs;
      ExtrinsicModelToDesiredStdevs(cameraRig_.getExtrinsicOptMode(j),
                                    &camExtrinsicStdevs);
      desiredCameraParamStdevs.segment(index, camExtrinsicStdevs.size()) =
          camExtrinsicStdevs;
      index += camExtrinsicStdevs.size();
    }

    if (!fixCameraIntrinsicParams_[j]) {
      Eigen::VectorXd camProjectionIntrinsicStdevs;
      ProjectionOptToDesiredStdevs(cameraRig_.getProjectionOptMode(j),
                                   &camProjectionIntrinsicStdevs);
      Eigen::VectorXd camDistortionStdevs;
      swift_vio::cameras::DistortionTypeToDesiredStdevs(
          cameraRig_.getDistortionType(j), &camDistortionStdevs);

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
    if (!fixCameraExtrinsicParams_[j]) {
      std::vector<std::string> camExtrinsicLabels;
      if (minimal) {
        ExtrinsicModelToMinDimensionLabels(cameraRig_.getExtrinsicOptMode(j),
                                           &camExtrinsicLabels);
      } else {
        ExtrinsicModelToDimensionLabels(cameraRig_.getExtrinsicOptMode(j),
                                        &camExtrinsicLabels);
      }
      cameraParamLabels.insert(cameraParamLabels.end(),
                               camExtrinsicLabels.begin(),
                               camExtrinsicLabels.end());
    }

    if (!fixCameraIntrinsicParams_[j]) {
      std::vector<std::string> camProjectionIntrinsicLabels;
      ProjectionOptToDimensionLabels(cameraRig_.getProjectionOptMode(j),
                                     &camProjectionIntrinsicLabels);
      std::vector<std::string> camDistortionLabels;
      swift_vio::cameras::DistortionTypeToDimensionLabels(
          cameraRig_.getDistortionType(j), &camDistortionLabels);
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
  if (imuParametersVec_.at(0)->estimateGravityDirection) {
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
    const Eigen::Vector3d &ref_v_WS, const okvis::ImuParameters &refImuParams,
    std::shared_ptr<const okvis::cameras::NCameraSystem> refCameraSystem,
    Eigen::VectorXd *errors) const {
  EstimatorBase::computeErrors(ref_T_WS, ref_v_WS, refImuParams, refCameraSystem, errors);

  Eigen::VectorXd imuIntrinsicsError = imuRig_.computeImuAugmentedParamsError(0);

  std::map<uint64_t, States>::const_reverse_iterator lastElementIterator =
      statesMap_.rbegin();
  const States& currentState = lastElementIterator->second;
  Eigen::VectorXd cameraParamsError = computeCameraParamsError(currentState, refCameraSystem);

  errors->conservativeResize(startIndexOfClonedStates(), 1);
  OKVIS_ASSERT_EQ(Exception, (int)navStateAndImuParamsGravityMinDim() + cameraParamsError.size(),
                  errors->size(), "Wrong error vector dimension!");
  errors->segment(15, imuIntrinsicsError.size()) = imuIntrinsicsError;
  if (imuParametersVec_.at(0)->estimateGravityDirection) {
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
        imuParametersVec_.at(0)->g;
  }

  errors->segment(navStateAndImuParamsGravityMinDim(),
                  cameraParamsError.size()) = cameraParamsError;
  return true;
}

Eigen::VectorXd HybridFilter::computeCameraParamsError(
    const States &stateInQuestion,
    std::shared_ptr<const okvis::cameras::NCameraSystem> refCameraSystem)
    const {
  okvis::kinematics::Transformation ref_T_BC0 = *refCameraSystem->T_SC(0);
  int paramIndex = 0;
  Eigen::Matrix<double, -1, 1> cameraErrors(minimalDimOfAllCameraParams());
  for (size_t camIdx = 0u; camIdx < cameraRig_.numberCameras(); ++camIdx) {
    if (!fixCameraExtrinsicParams_[camIdx]) {
      int extrinsicOptModelId = cameraRig_.getExtrinsicOptMode(camIdx);
      okvis::kinematics::Transformation ref_T_BCi =
          *refCameraSystem->T_SC(camIdx);
      okvis::kinematics::Transformation ref_T_XCi;
      switch (extrinsicOptModelId) {
      case Extrinsic_p_C0C_q_C0C::kModelId:
        ref_T_XCi = ref_T_BC0.inverse() * ref_T_BCi;
        break;
      default:
        ref_T_XCi = ref_T_BCi;
        break;
      }

      uint64_t extrinsicId =
          stateInQuestion.sensors.at(SensorStates::Camera)
              .at(camIdx)
              .at(okvis::EstimatorBase::CameraSensorStates::T_XCi)
              .id;
      std::shared_ptr<okvis::ceres::PoseParameterBlock> extrinsicParamBlockPtr =
          std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
              mapPtr_->parameterBlockPtr(extrinsicId));

      okvis::kinematics::Transformation T_XCi =
          extrinsicParamBlockPtr->estimate();

      int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDimen(camIdx);
      Eigen::VectorXd delta(minExtrinsicDim);
      ExtrinsicModelOminus(extrinsicOptModelId, T_XCi.parameterPtr(),
                           ref_T_XCi.parameterPtr(), delta.data());
      cameraErrors.segment(paramIndex, minExtrinsicDim) = delta;
      paramIndex += minExtrinsicDim;
    }

    if (!fixCameraIntrinsicParams_[camIdx]) {
      const int minProjectionDim = cameraRig_.getMinimalProjectionDimen(camIdx);
      uint64_t intrinsicId =
          stateInQuestion.sensors.at(SensorStates::Camera)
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
      int projOptModelId = cameraRig_.getProjectionOptMode(camIdx);

      Eigen::VectorXd refProjectionIntrinsics;
      ProjectionOptGlobalToLocal(projOptModelId, allIntrinsics,
                                 &refProjectionIntrinsics);
      cameraErrors.segment(paramIndex, minProjectionDim) = refProjectionIntrinsics - projectionIntrinsics;
      paramIndex += minProjectionDim;

      const int distortionDim = cameraRig_.getDistortionDimen(camIdx);
      uint64_t distortionId =
          stateInQuestion.sensors.at(SensorStates::Camera)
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

    uint64_t tdId = stateInQuestion.sensors.at(SensorStates::Camera)
                        .at(camIdx)
                        .at(okvis::EstimatorBase::CameraSensorStates::TD)
                        .id;
    std::shared_ptr<okvis::ceres::ParameterBlock> tdParamBlockPtr =
        mapPtr_->parameterBlockPtr(tdId);
    cameraErrors[paramIndex] =
        refCameraSystem->cameraGeometry(camIdx)->imageDelay() -
            tdParamBlockPtr->parameters()[0];
    paramIndex += 1;

    uint64_t trId = stateInQuestion.sensors.at(SensorStates::Camera)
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

HybridFilter::EpipolarMeasurement::EpipolarMeasurement(
    const HybridFilter& filter,
    const uint32_t imageHeight,
    int camIdx, int extrinsicModelId, int minExtrinsicDim, int minProjDim,
    int minDistortDim)
    : filter_(filter),
      camIdx_(camIdx),
      imageHeight_(imageHeight),
      extrinsicModelId_(extrinsicModelId),
      minExtrinsicDim_(minExtrinsicDim),
      minProjDim_(minProjDim),
      minDistortDim_(minDistortDim),
      obsDirection2(2),
      obsInPixel2(2),
      dfj_dXcam2(2) {

}

void HybridFilter::EpipolarMeasurement::prepareTwoViewConstraint(
    const std::vector<Eigen::Vector3d,
                      Eigen::aligned_allocator<Eigen::Vector3d>>& obsDirections,
    const std::vector<Eigen::Vector2d,
                      Eigen::aligned_allocator<Eigen::Vector2d>>& obsInPixels,
    const std::vector<
        Eigen::Matrix<double, 3, Eigen::Dynamic>,
        Eigen::aligned_allocator<Eigen::Matrix<double, 3, Eigen::Dynamic>>>&
        dfj_dXcam,
    const std::vector<int>& index_vec) {
  int j = 0;
  for (auto index : index_vec) {
    obsDirection2[j] = obsDirections[index];
    obsInPixel2[j] = obsInPixels[index];
    dfj_dXcam2[j] = dfj_dXcam[index];
    ++j;
  }
}

bool HybridFilter::EpipolarMeasurement::measurementJacobian(
    std::shared_ptr<const swift_vio::PointSharedData> pointDataPtr,
    const std::vector<int> observationIndexPair,
    Eigen::Matrix<double, 1, Eigen::Dynamic>* H_xjk,
    std::vector<Eigen::Matrix<double, 1, 3>,
                Eigen::aligned_allocator<Eigen::Matrix<double, 1, 3>>>* H_fjk,
    double* residual) const {
  // compute the head and tail pose, velocity, Jacobians, and covariance
  std::vector<okvis::kinematics::Transformation,
              Eigen::aligned_allocator<okvis::kinematics::Transformation>>
      T_WBtij, T_WBtij_lin;
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>
      v_WBtij_lin;
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>
      omega_WBtij;
  double dtij_dtr[2];
  double featureDelay[2];
  for (int j = 0; j < 2; ++j) {
    dtij_dtr[j] = pointDataPtr->normalizedRow(observationIndexPair[j]);
    featureDelay[j] = pointDataPtr->normalizedFeatureTime(observationIndexPair[j]);
    T_WBtij.emplace_back(pointDataPtr->T_WBtij(observationIndexPair[j]));
    omega_WBtij.emplace_back(pointDataPtr->omega_Btij(observationIndexPair[j]));
    T_WBtij_lin.emplace_back(pointDataPtr->T_WBtij_ForJacobian(observationIndexPair[j]));
    v_WBtij_lin.emplace_back(pointDataPtr->v_WBtij_ForJacobian(observationIndexPair[j]));
  }

  // compute residual
  okvis::kinematics::Transformation T_BC0 = filter_.cameraRig_.getCameraExtrinsic(camIdx_);
  okvis::kinematics::Transformation T_Ctij_Ctik =
      (T_WBtij[0] * T_BC0).inverse() * (T_WBtij[1] * T_BC0);
  okvis::kinematics::Transformation T_Ctij_Ctik_lin =
      (T_WBtij_lin[0] * T_BC0).inverse() * (T_WBtij_lin[1] * T_BC0);
  EpipolarJacobian epj(T_Ctij_Ctik.C(), T_Ctij_Ctik.r(), obsDirection2[0],
                       obsDirection2[1]);
  *residual = -epj.evaluate();  // observation is 0

  // compute Jacobians for camera parameters
  EpipolarJacobian epj_lin(T_Ctij_Ctik_lin.C(), T_Ctij_Ctik_lin.r(),
                          obsDirection2[0], obsDirection2[1]);
  Eigen::Matrix<double, 1, 3> de_dfj[2];
  epj_lin.de_dfj(&de_dfj[0]);
  epj_lin.de_dfk(&de_dfj[1]);
  Eigen::Matrix<double, 1, 3> de_dtheta_Ctij_Ctik, de_dt_Ctij_Ctik;
  epj_lin.de_dtheta_CjCk(&de_dtheta_Ctij_Ctik);
  epj_lin.de_dt_CjCk(&de_dt_Ctij_Ctik);
  RelativeMotionJacobian rmj_lin(T_BC0, T_WBtij_lin[0], T_WBtij_lin[1]);
  Eigen::Matrix<double, 3, 3> dtheta_dtheta_BC;
  Eigen::Matrix<double, 3, 3> dp_dtheta_BC;
  Eigen::Matrix<double, 3, 3> dp_dt_BC;
  Eigen::Matrix<double, 3, 3> dp_dt_CB;

  Eigen::Matrix<double, 1, Eigen::Dynamic> de_dExtrinsic;
  switch (extrinsicModelId_) {
    case Extrinsic_p_CB::kModelId:
      rmj_lin.dp_dt_CB(&dp_dt_CB);
      de_dExtrinsic = de_dt_Ctij_Ctik * dp_dt_CB;
      break;
    case Extrinsic_p_BC_q_BC::kModelId:
    default:
      rmj_lin.dtheta_dtheta_BC(&dtheta_dtheta_BC);
      rmj_lin.dp_dtheta_BC(&dp_dtheta_BC);
      rmj_lin.dp_dt_BC(&dp_dt_BC);
      de_dExtrinsic.resize(1, 6);
      de_dExtrinsic.head<3>() = de_dt_Ctij_Ctik * dp_dt_BC;
      de_dExtrinsic.tail<3>() = de_dt_Ctij_Ctik * dp_dtheta_BC +
                                de_dtheta_Ctij_Ctik * dtheta_dtheta_BC;
      break;
  }
  Eigen::Matrix<double, 1, Eigen::Dynamic> de_dxcam =
      de_dfj[0] * dfj_dXcam2[0] + de_dfj[1] * dfj_dXcam2[1];

  // compute Jacobians for time parameters
  Eigen::Matrix<double, 3, 3> dtheta_dtheta_GBtij[2];
  Eigen::Matrix<double, 3, 3> dp_dt_GBtij[2];
  Eigen::Matrix<double, 3, 3> dp_dtheta_GBtij[2];

  rmj_lin.dtheta_dtheta_GBj(&dtheta_dtheta_GBtij[0]);
  rmj_lin.dtheta_dtheta_GBk(&dtheta_dtheta_GBtij[1]);

  rmj_lin.dp_dtheta_GBj(&dp_dtheta_GBtij[0]);
  rmj_lin.dp_dtheta_GBk(&dp_dtheta_GBtij[1]);

  rmj_lin.dp_dt_GBj(&dp_dt_GBtij[0]);
  rmj_lin.dp_dt_GBk(&dp_dt_GBtij[1]);

  Eigen::Matrix<double, 3, 1> dtheta_GBtij_dtij[2];
  Eigen::Matrix<double, 3, 1> dt_GBtij_dtij[2];
  for (int j = 0; j < 2; ++j) {
    dtheta_GBtij_dtij[j] = T_WBtij_lin[j].C() * omega_WBtij[j];
    dt_GBtij_dtij[j] = v_WBtij_lin[j];
  }

  double de_dtj[2];
  for (int j = 0; j < 2; ++j) {
    Eigen::Matrix<double, 1, 1> de_dtj_eigen =
        de_dtheta_Ctij_Ctik * (dtheta_dtheta_GBtij[j] * dtheta_GBtij_dtij[j]) +
        de_dt_Ctij_Ctik * (dp_dt_GBtij[j] * dt_GBtij_dtij[j] +
                           dp_dtheta_GBtij[j] * dtheta_GBtij_dtij[j]);
    de_dtj[j] = de_dtj_eigen[0];
  }
  double de_dtd = de_dtj[0] + de_dtj[1];
  double de_dtr = de_dtj[0] * dtij_dtr[0] + de_dtj[1] * dtij_dtr[1];

  // Jacobians for motion
  Eigen::Matrix<double, 1, 3> de_dp_GBtj[2];
  Eigen::Matrix<double, 1, 3> de_dtheta_GBtj[2];
  Eigen::Matrix<double, 1, 3> de_dv_GBtj[2];

  // TODO(jhuai): let the IMU propagation function provides the Jacobians
  Eigen::Matrix3d dtheta_GBtij_dtheta_GBtj[2];
  Eigen::Matrix<double, 3, 3> dt_GBtij_dt_GBtj[2];
  Eigen::Matrix3d dt_GBtij_dv_GBtj[2];
  for (int j = 0; j < 2; ++j) {
    dtheta_GBtij_dtheta_GBtj[j].setIdentity();
    dt_GBtij_dt_GBtj[j].setIdentity();
    dt_GBtij_dv_GBtj[j] = Eigen::Matrix3d::Identity() * featureDelay[j];
  }

  for (int j = 0; j < 2; ++j) {
    de_dp_GBtj[j] = de_dt_Ctij_Ctik * dp_dt_GBtij[j] * dt_GBtij_dt_GBtj[j];
    de_dtheta_GBtj[j] = (de_dtheta_Ctij_Ctik * dtheta_dtheta_GBtij[j] +
                         de_dt_Ctij_Ctik * dp_dtheta_GBtij[j]) *
                        dtheta_GBtij_dtheta_GBtj[j];
    de_dv_GBtj[j] = de_dt_Ctij_Ctik * dp_dt_GBtij[j] * dt_GBtij_dv_GBtj[j];
  }

  // assemble the Jacobians
  H_xjk->setZero();

  if (minExtrinsicDim_ > 0) {
    H_xjk->topLeftCorner(1, minExtrinsicDim_) = de_dExtrinsic;
  }
  if (minProjDim_ +  minDistortDim_ > 0) {
    H_xjk->block(0, minExtrinsicDim_, 1, minProjDim_ + minDistortDim_) = de_dxcam;
  }
  int startIndex = minExtrinsicDim_ + minProjDim_ + minDistortDim_;
  (*H_xjk)(startIndex) = de_dtd;
  startIndex += 1;
  (*H_xjk)(startIndex) = de_dtr;

  size_t cameraParamStartIndex =
      filter_.startIndexOfCameraParamsFast(filter_.kMainCameraIndex);
  for (int j = 0; j < 2; ++j) {
    uint64_t poseId = pointDataPtr->frameId(observationIndexPair[j]);
    auto poseid_iter =
        filter_.statesMap_.find(poseId);
    int startIndex =
        poseid_iter->second.global.at(GlobalStates::T_WS).startIndexInCov -
        cameraParamStartIndex;
    H_xjk->block<1, 3>(0, startIndex) = de_dp_GBtj[j];
    H_xjk->block<1, 3>(0, startIndex + 3) = de_dtheta_GBtj[j];
    H_xjk->block<1, 3>(0, startIndex + 6) = de_dv_GBtj[j];
    H_fjk->emplace_back(de_dfj[j]);
  }
  return true;
}

bool HybridFilter::featureJacobianEpipolar(
    const okvis::MapPoint& mp,
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>* Hi,
    Eigen::Matrix<double, Eigen::Dynamic, 1>* ri,
    Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic>* Ri,
    RetrieveObsSeqType seqType) const {
  const int camIdx = 0;
  std::shared_ptr<const okvis::cameras::CameraBase> tempCameraGeometry =
      cameraRig_.getCameraGeometry(camIdx);
  // head and tail observations for this feature point
  std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>>
      obsInPixels;
  std::vector<double> imagePointNoiseStds;  // std noise in pixels

  // each entry is undistorted coordinates in image plane at
  // z=1 in the specific camera frame, [\bar{x},\bar{y},1]
  std::vector<Eigen::Vector3d, Eigen::aligned_allocator<Eigen::Vector3d>>
      obsDirections;
  std::shared_ptr<swift_vio::PointSharedData> pointDataPtr(new swift_vio::PointSharedData());
  std::vector<std::pair<uint64_t, int>> badObservationIdentifiers;
  size_t numFeatures = gatherMapPointObservations(
      mp, pointDataPtr.get(), &obsDirections, &obsInPixels,
      &imagePointNoiseStds, &badObservationIdentifiers, seqType);

  // compute obsDirection Jacobians and count the valid ones, and
  // meanwhile resize the relevant data structures
  std::vector<
      Eigen::Matrix<double, 3, Eigen::Dynamic>,
      Eigen::aligned_allocator<Eigen::Matrix<double, 3, Eigen::Dynamic>>>
      dfj_dXcam(numFeatures);
  std::vector<Eigen::Matrix3d, Eigen::aligned_allocator<Eigen::Matrix3d>>
      cov_fij(numFeatures);
  std::vector<bool> projectStatus(numFeatures);
  int projOptModelId = cameraRig_.getProjectionOptMode(camIdx);
  for (size_t j = 0; j < numFeatures; ++j) {
      Eigen::Matrix2d imageObservationCov = Eigen::Matrix2d::Identity();
      double pixelNoiseStd = imagePointNoiseStds[2 * j];
      imageObservationCov(0, 0) *= (pixelNoiseStd * pixelNoiseStd);
      pixelNoiseStd = imagePointNoiseStds[2 * j + 1];
      imageObservationCov(1, 1) *= (pixelNoiseStd * pixelNoiseStd);
      bool projectOk = obsDirectionJacobian(
          obsDirections[j], tempCameraGeometry, projOptModelId, imageObservationCov,
          &dfj_dXcam[j], &cov_fij[j]);
      projectStatus[j]= projectOk;
  }
  pointDataPtr->removeBadObservations(projectStatus);
  swift_vio::removeUnsetMatrices<Eigen::Vector3d>(&obsDirections, projectStatus);
  swift_vio::removeUnsetMatrices<Eigen::Vector2d>(&obsInPixels, projectStatus);
  swift_vio::removeUnsetMatrices<Eigen::Matrix<double, 3, -1>>(&dfj_dXcam, projectStatus);
  swift_vio::removeUnsetMatrices<Eigen::Matrix3d>(&cov_fij, projectStatus);
  size_t numValidDirectionJac = pointDataPtr->numObservations();
  if (numValidDirectionJac < 2u) { // A two view constraint requires at least two obs
      return false;
  }

  propagatePoseAndVelocityForMapPoint(pointDataPtr.get());
  pointDataPtr->computePoseAndVelocityForJacobians();
  pointDataPtr->computeSharedJacobians(optimizationOptions_.cameraObservationModelId);

  // enlarge cov of the head obs to counteract the noise reduction
  // due to correlation in head_tail scheme
  size_t trackLength = mp.observations.size();
  double headObsCovModifier[2] = {1.0, 1.0};
  headObsCovModifier[0] =
      seqType == HEAD_TAIL
          ? (static_cast<double>(trackLength - pointLandmarkOptions_.minTrackLengthForMsckf + 2u))
          : 1.0;

  std::vector<std::pair<int, int>> featurePairs =
      TwoViewPair::getFramePairs(numValidDirectionJac, TwoViewPair::SINGLE_HEAD_TAIL);
  const int numConstraints = featurePairs.size();
  int featureVariableDimen = Hi->cols();
  Hi->resize(numConstraints, Eigen::NoChange);
  ri->resize(numConstraints, 1);

  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> H_fi(numConstraints,
                                                             3 * numValidDirectionJac);
  H_fi.setZero();
  Eigen::Matrix<double, Eigen::Dynamic, Eigen::Dynamic> cov_fi(3 * numValidDirectionJac,
                                                               3 * numValidDirectionJac);
  cov_fi.setZero();

  int extrinsicModelId = cameraRig_.getExtrinsicOptMode(camIdx);
  int minExtrinsicDim = cameraRig_.getMinimalExtrinsicDimen(camIdx);
  int minProjDim = cameraRig_.getMinimalProjectionDimen(camIdx);
  int minDistortDim = cameraRig_.getDistortionDimen(camIdx);
  if (fixCameraIntrinsicParams_[camIdx]) {
    minProjDim = 0;
    minDistortDim = 0;
  }
  if (fixCameraExtrinsicParams_[camIdx]) {
    minExtrinsicDim = 0;
  }
  EpipolarMeasurement epiMeas(*this, tempCameraGeometry->imageHeight(),
                              camIdx, extrinsicModelId,
                              minExtrinsicDim, minProjDim, minDistortDim);
  for (int count = 0; count < numConstraints; ++count) {
    const std::pair<int, int>& feature_pair = featurePairs[count];
    std::vector<int> index_vec{feature_pair.first, feature_pair.second};
    Eigen::Matrix<double, 1, Eigen::Dynamic> H_xjk(1, featureVariableDimen);
    std::vector<Eigen::Matrix<double, 1, 3>,
                Eigen::aligned_allocator<Eigen::Matrix<double, 1, 3>>>
        H_fjk;
    double rjk;
    epiMeas.prepareTwoViewConstraint(obsDirections, obsInPixels, dfj_dXcam, index_vec);
    epiMeas.measurementJacobian(pointDataPtr, index_vec, &H_xjk, &H_fjk, &rjk);
    Hi->row(count) = H_xjk;
    (*ri)(count) = rjk;
    for (int j = 0; j < 2; ++j) {
      int index = index_vec[j];
      H_fi.block<1, 3>(count, index * 3) = H_fjk[j];
      // TODO(jhuai): account for the IMU noise
      cov_fi.block<3, 3>(index * 3, index * 3) =
          cov_fij[index] * FLAGS_image_noise_cov_multiplier * headObsCovModifier[j];
    }
  }

  Ri->resize(numConstraints, numConstraints);
  *Ri = H_fi * cov_fi * H_fi.transpose();
  return true;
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

void computeExtrinsicJacobians(
    const okvis::kinematics::Transformation& T_BCi,
    const okvis::kinematics::Transformation& T_BC0,
    int cameraExtrinsicModelId,
    int mainCameraExtrinsicModelId,
    size_t camiIndex, size_t cam0Index,
    Eigen::AlignedVector<Eigen::MatrixXd>* dT_BCi_dExtrinsics,
    std::vector<size_t>* involvedCameraIndices) {
  dT_BCi_dExtrinsics->reserve(2);
  involvedCameraIndices->clear();
  involvedCameraIndices->reserve(2);
  involvedCameraIndices->push_back(camiIndex);
  switch (cameraExtrinsicModelId) {
    case Extrinsic_p_CB::kModelId: {
      Eigen::Matrix<double, 6, Extrinsic_p_CB::kNumParams> dT_BC_dExtrinsic;
      Extrinsic_p_CB::dT_BC_dExtrinsic(T_BCi, nullptr, &dT_BC_dExtrinsic);
      dT_BCi_dExtrinsics->push_back(dT_BC_dExtrinsic);
    } break;
    case Extrinsic_p_BC_q_BC::kModelId: {
      Eigen::Matrix<double, 6, Extrinsic_p_BC_q_BC::kNumParams>
          dT_BC_dExtrinsic;
      Extrinsic_p_BC_q_BC::dT_BC_dExtrinsic(T_BCi, nullptr, &dT_BC_dExtrinsic);
      dT_BCi_dExtrinsics->push_back(dT_BC_dExtrinsic);
    } break;
    case Extrinsic_p_C0C_q_C0C::kModelId: {
      involvedCameraIndices->push_back(cam0Index);
      Eigen::Matrix<double, 6, Extrinsic_p_C0C_q_C0C::kNumParams> dT_BC_dT_C0Ci;
      Eigen::Matrix<double, 6, Extrinsic_p_C0C_q_C0C::kNumParams> dT_BC_dT_BC0;
      Extrinsic_p_C0C_q_C0C::dT_BC_dExtrinsic(T_BCi, &T_BC0, &dT_BC_dT_C0Ci);
      Extrinsic_p_C0C_q_C0C::dT_BC_dT_BC0(T_BCi, &T_BC0, &dT_BC_dT_BC0);
      dT_BCi_dExtrinsics->push_back(dT_BC_dT_C0Ci);

      switch (mainCameraExtrinsicModelId) {
        case Extrinsic_p_CB::kModelId: {
          Eigen::Matrix<double, 6, Extrinsic_p_CB::kNumParams>
              dT_BC0_dExtrinsic;
          Extrinsic_p_CB::dT_BC_dExtrinsic(T_BC0, nullptr, &dT_BC0_dExtrinsic);
          dT_BCi_dExtrinsics->push_back(dT_BC_dT_BC0 * dT_BC0_dExtrinsic);
        } break;
        case Extrinsic_p_BC_q_BC::kModelId: {
          Eigen::Matrix<double, 6, Extrinsic_p_BC_q_BC::kNumParams>
              dT_BC0_dExtrinsic;
          Extrinsic_p_BC_q_BC::dT_BC_dExtrinsic(T_BC0, nullptr, &dT_BC0_dExtrinsic);
          dT_BCi_dExtrinsics->push_back(dT_BC_dT_BC0 * dT_BC0_dExtrinsic);
        } break;
        default:
          throw std::runtime_error(
              "Unknown extrinsic model type for main camera!");
      }
    } break;
    default:
      throw std::runtime_error("Unknown extrinsic model type for a camera!");
  }
}

}  // namespace swift_vio
