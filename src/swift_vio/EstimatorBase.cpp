#include "swift_vio/EstimatorBase.h"

#include "swift_vio/EstimationHelper.h"
#include "swift_vio/IoUtil.hpp"
#include "swift_vio/ceres/NormalVectorParameterBlock.hpp"
#include "okvis/ceres/PoseParameterBlock.hpp"
#include "swift_vio/ceres/EuclideanParamBlockSizedLin.hpp"

namespace swift_vio {
EstimatorBase::EstimatorBase() : mapPtr_(new okvis::ceres::Map()) {}

void EstimatorBase::initializeFrom(const InitialNavState &/*initialState*/,
                                   ConstMultiFramePtr /*currentNFrame*/) {}

void EstimatorBase::initializeFrom(std::shared_ptr<EstimatorBase> other) {
  statesMap_ = other->statesMap_;
  mapPtr_ = other->mapPtr_;
  nframeToLandmarkIds_ = other->nframeToLandmarkIds_;
  landmarksMap_ = other->landmarksMap_;
  cameraNoiseParametersVec_ = other->cameraNoiseParametersVec_; ///< Extrinsics parameters.
  imuParametersVec_ = other->imuParametersVec_;
  cameraRig_ = other->cameraRig_;
  imuRig_ = other->imuRig_;
  inertialMeasForStates_ = other->inertialMeasForStates_;
  initialNavState_ = other->initialNavState_;
  estimatorOptions_ = other->estimatorOptions_;
  pointLandmarkOptions_ = other->pointLandmarkOptions_;
  poseGraphOptions_ = other->poseGraphOptions_;
  initStatus_ = other->initStatus_;
}

EstimatorBase::~EstimatorBase() {

}

int EstimatorBase::addCameraParameterStds(
    const okvis::CameraNoiseParameters & cameraNoiseParameters)
{
  cameraNoiseParametersVec_.push_back(cameraNoiseParameters);
  return cameraNoiseParametersVec_.size() - 1;
}

void EstimatorBase::addCameraSystem(const okvis::cameras::NCameraSystem& cameras) {
  cameraRig_ = CameraRig::deepCopy(cameras);
}

void EstimatorBase::addCameraSystem(const swift_vio::CameraRig& cameras) {
  cameraRig_ = cameras.deepCopy();
}

int EstimatorBase::addImu(const okvis::ImuParameters & imuParameters)
{
  if(imuParametersVec_.size()>0u){
    LOG(ERROR) << "only one IMU currently supported";
    return -1;
  }
  imuParametersVec_.emplace_back(new okvis::ImuParameters(imuParameters));
  imuParametersVec_.back()->imuIdx = imuParametersVec_.size() - 1;
  imuRig_.addImu(imuParameters);
  return imuParametersVec_.size() - 1;
}

void EstimatorBase::printNavState(std::ostream& stream, uint64_t poseId) const {
  std::shared_ptr<okvis::ceres::PoseParameterBlock> poseParamBlockPtr =
      std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
          mapPtr_->parameterBlockPtr(poseId));
  okvis::kinematics::Transformation T_WS = poseParamBlockPtr->estimate();

  const States& stateInQuestion = statesMap_.at(poseId);
  okvis::Time currentTime = stateInQuestion.timestamp;

  Eigen::Quaterniond q_WS = T_WS.q();
  if (q_WS.w() < 0) {
    q_WS.coeffs() *= -1;
  }
  stream << currentTime << " " << poseId
         << " " << T_WS.parameters().transpose().format(swift_vio::kSpaceInitFmt);

  uint64_t speedId = stateInQuestion.global.at(GlobalStates::v_WS).id;
  std::shared_ptr<okvis::ceres::SpeedParameterBlock> sParamBlockPtr =
      std::static_pointer_cast<okvis::ceres::SpeedParameterBlock>(
          mapPtr_->parameterBlockPtr(speedId));
  Eigen::Vector3d speed = sParamBlockPtr->estimate();
  stream << " " << speed.transpose().format(swift_vio::kSpaceInitFmt);
}

void EstimatorBase::printImuParameters(std::ostream &stream,
                                       uint64_t poseId) const {
  for (size_t imuIdx = 0; imuIdx < imuRig_.numImus(); ++imuIdx) {
    Eigen::Matrix<double, 6, 1> biases;
    getImuBiases(poseId, imuIdx, biases);
    stream << " " << biases.transpose().format(kSpaceInitFmt);
    Eigen::Matrix<double, Eigen::Dynamic, 1> extraParams;
    getImuAugmentedStatesEstimate(poseId, imuIdx, &extraParams);
    if (extraParams.size() > 0) {
      stream << " " << extraParams.transpose().format(kSpaceInitFmt);
    }
  }
}

void EstimatorBase::printGravityParameters(std::ostream &stream) const {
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
}

void EstimatorBase::printCameraParameters(std::ostream &stream,
                                       uint64_t poseId) const {
  size_t numCameras = cameraRig_.numCameras();
  for (size_t camIdx = 0u; camIdx < numCameras; ++camIdx) {
    Eigen::VectorXd extrinsicParams;
    getVariableCameraExtrinsics(poseId, camIdx, &extrinsicParams);
    if (extrinsicParams.size())
      stream << " " << extrinsicParams.transpose().format(kSpaceInitFmt);

    Eigen::VectorXd cameraParams;
    EstimationHelper::getVariableCameraIntrinsics(statesMap_.at(poseId), mapPtr_, camIdx,
                                  cameraNoiseParametersVec_.at(camIdx), &cameraParams);
    if (cameraParams.size())
      stream << " " << cameraParams.transpose().format(kSpaceInitFmt);
  }
}

bool EstimatorBase::set_T_WS(uint64_t poseId,
                             const okvis::kinematics::Transformation & T_WS)
{
  auto iter = statesMap_.find(poseId);
  if (iter == statesMap_.end()) {
    OKVIS_THROW_DBG(Exception,"pose with id = "<<poseId<<" does not exist.")
    return false;
  }

  // obtain the parameter block ID
  uint64_t id = statesMap_.at(poseId).global.at(GlobalStates::T_WS).id;
  if (!mapPtr_->parameterBlockExists(id)) {
    OKVIS_THROW_DBG(Exception,"pose with id = "<<poseId<<" does not exist.")
    return false;
  }
  std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr = mapPtr_
      ->parameterBlockPtr(id);
  std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(parameterBlockPtr)->setEstimate(
      T_WS);
  return true;
}

// Set the speeds and IMU biases for a given pose ID.
bool EstimatorBase::setSpeed(uint64_t poseId, const Eigen::Vector3d &speed)
{
  auto iter = statesMap_.find(poseId);
  if (iter == statesMap_.end()) {
    OKVIS_THROW_DBG(Exception,"pose with id = "<<poseId<<" does not exist.")
    return false;
  }

  // obtain the parameter block ID
  uint64_t id = statesMap_.at(poseId).global.at(GlobalStates::v_WS).id;
  if (!mapPtr_->parameterBlockExists(id)) {
    OKVIS_THROW_DBG(Exception,"pose with id = "<<poseId<<" does not exist.")
    return false;
  }
  std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr = mapPtr_
      ->parameterBlockPtr(id);
  std::static_pointer_cast<okvis::ceres::SpeedParameterBlock>(parameterBlockPtr)->setEstimate(
      speed);
  return true;
}

bool EstimatorBase::setImuBiases(uint64_t poseId, size_t imuIdx, const Eigen::Matrix<double, 6, 1> &bgba)
{
  const States& stateInQuestion = statesMap_.at(poseId);
  uint64_t biasId = stateInQuestion.sensors.at(SensorStates::Imu)
                      .at(imuIdx)
                      .at(ImuSensorStates::Bias)
                      .id;
  std::shared_ptr<okvis::ceres::BiasParameterBlock> bParamBlockPtr =
      std::static_pointer_cast<okvis::ceres::BiasParameterBlock>(
          mapPtr_->parameterBlockPtr(biasId));
  bParamBlockPtr->setEstimate(bgba);
  return true;
}

bool EstimatorBase::computeErrors(
    const okvis::kinematics::Transformation &ref_T_WS,
    const Eigen::Vector3d &ref_v_WS, const Eigen::Matrix<double, 6, 1> &biasRef,
    const okvis::ImuParameters &/*refImuParameters*/,
    std::shared_ptr<const CameraRig> /*refCameraSystem*/,
    Eigen::VectorXd *errors) const {
  errors->resize(15);
  okvis::kinematics::Transformation est_T_WS;
  uint64_t currFrameId = currentFrameId();
  get_T_WS(currFrameId, est_T_WS);
  errors->head<3>() = ref_T_WS.r() - est_T_WS.r();
  Eigen::Matrix3d dR = ref_T_WS.C() * est_T_WS.C().transpose();
  errors->segment<3>(3) = okvis::kinematics::vee(dR);

  Eigen::Vector3d speed;
  Eigen::Matrix<double, 6, 1> biases;
  getSpeed(currFrameId, speed);
  getImuBiases(currFrameId, 0u, biases);

  errors->segment<3>(6) = speed - ref_v_WS;
  errors->segment<3>(9) = biases.head<3>() - biasRef.head<3>();
  errors->segment<3>(12) = biases.tail<3>() - biasRef.tail<3>();
  return true;
}

bool EstimatorBase::get_T_WS(uint64_t poseId,
                             okvis::kinematics::Transformation &T_WS) const {
  if (statesMap_.find(poseId) == statesMap_.end()) {
    OKVIS_THROW(Exception, "pose with id = " << poseId << " does not exist.")
    return false;
  }

  // obtain the parameter block ID
  uint64_t id = statesMap_.at(poseId).global.at(GlobalStates::T_WS).id;
  if (!mapPtr_->parameterBlockExists(id)) {
    OKVIS_THROW(Exception, "pose with id = " << id << " does not exist.")
    return false;
  }
  std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr =
      mapPtr_->parameterBlockPtr(id);
  std::shared_ptr<okvis::ceres::PoseParameterBlock> stateParameterBlockPtr =
      std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
          parameterBlockPtr);
  T_WS = stateParameterBlockPtr->estimate();
  return true;
}

bool EstimatorBase::getSpeed(uint64_t poseId, Eigen::Vector3d &v_WS) const {
  if (statesMap_.find(poseId) == statesMap_.end()) {
    OKVIS_THROW(Exception, "pose with id = " << poseId << " does not exist.")
    return false;
  }

  // obtain the parameter block ID
  uint64_t id = statesMap_.at(poseId).global.at(GlobalStates::v_WS).id;
  if (!mapPtr_->parameterBlockExists(id)) {
    OKVIS_THROW(Exception, "pose with id = " << id << " does not exist.")
    return false;
  }
  std::shared_ptr<okvis::ceres::ParameterBlock> parameterBlockPtr =
      mapPtr_->parameterBlockPtr(id);
  std::shared_ptr<okvis::ceres::SpeedParameterBlock> stateParameterBlockPtr =
      std::static_pointer_cast<okvis::ceres::SpeedParameterBlock>(
          parameterBlockPtr);
  v_WS = stateParameterBlockPtr->estimate();
  return true;
}

void EstimatorBase::getEstimatedCameraSystem(CameraRig *cameraSystem) const {
  cameraRig_.assignTo(cameraSystem);
}

void EstimatorBase::getEstimatedImuRig(ImuRig *imuRig) const {
  *imuRig = imuRig_;
}

void EstimatorBase::getImuBiases(uint64_t poseId, size_t imuIdx, Eigen::Matrix<double, 6, 1> &biases) const {
  const States& stateInQuestion = statesMap_.at(poseId);
  uint64_t biasId = stateInQuestion.sensors.at(SensorStates::Imu)
                      .at(imuIdx)
                      .at(ImuSensorStates::Bias)
                      .id;
  std::shared_ptr<okvis::ceres::BiasParameterBlock> bParamBlockPtr =
      std::static_pointer_cast<okvis::ceres::BiasParameterBlock>(
          mapPtr_->parameterBlockPtr(biasId));
  biases = bParamBlockPtr->estimate();
}

void EstimatorBase::getImuAugmentedStatesEstimate(uint64_t poseId,
    size_t imuId, Eigen::Matrix<double, Eigen::Dynamic, 1> *extraParams) const {
  std::vector<std::shared_ptr<const okvis::ceres::ParameterBlock>>
      imuAugmentedParamPtrs = EstimationHelper::getImuAugmentedParameterPtrs(
          statesMap_.at(poseId), mapPtr_, imuId);
  swift_vio::getImuAugmentedStatesEstimate(imuAugmentedParamPtrs, extraParams,
                                           imuRig_.getModelId(imuId));
}

void EstimatorBase::getVariableCameraIntrinsics(uint64_t poseId,
    size_t camIdx,
    Eigen::Matrix<double, Eigen::Dynamic, 1> *intrinsicParams) const {
  EstimationHelper::getVariableCameraIntrinsics(
      statesMap_.at(poseId), mapPtr_, camIdx,
      cameraNoiseParametersVec_.at(camIdx), intrinsicParams);
}

void EstimatorBase::getVariableCameraExtrinsics(uint64_t poseId,
    size_t camIdx, Eigen::Matrix<double, Eigen::Dynamic, 1> *extrinsicParams) const {
  const States &currentState = statesMap_.at(poseId);
  if (!cameraNoiseParametersVec_.at(camIdx).isExtrinsicsFixed()) {
    uint64_t extrinsicId = currentState.sensors.at(SensorStates::Camera)
                               .at(camIdx)
                               .at(CameraSensorStates::T_XCi)
                               .id;
    std::shared_ptr<okvis::ceres::PoseParameterBlock> extrinsicParamBlockPtr =
        std::static_pointer_cast<okvis::ceres::PoseParameterBlock>(
            mapPtr_->parameterBlockPtr(extrinsicId));
    okvis::kinematics::Transformation T_XC = extrinsicParamBlockPtr->estimate();
    swift_vio::ExtrinsicRepToParamValues(
        cameraRig_.getExtrinsicRepId(camIdx), T_XC, extrinsicParams);
  } else {
    extrinsicParams->resize(0);
  }
}

bool EstimatorBase::getDesiredStdevs(Eigen::VectorXd *desiredStdevs) const {
  desiredStdevs->resize(15, 1);
  (*desiredStdevs) << 0.3, 0.3, 0.3, 0.08, 0.08, 0.08, 0.1, 0.1, 0.1, 0.002,
      0.002, 0.002, 0.02, 0.02, 0.02;
  return true;
}

std::vector<std::string> EstimatorBase::variableLabels() const {
  return std::vector<std::string>{
      "p_WB_W_x(m)",   "p_WB_W_y(m)",   "p_WB_W_z(m)",  "q_WB_x",
      "q_WB_y",        "q_WB_z",        "q_WB_w",       "v_WB_W_x(m/s)",
      "v_WB_W_y(m/s)", "v_WB_W_z(m/s)", "b_g_x(rad/s)", "b_g_y(rad/s)",
      "b_g_z(rad/s)",  "b_a_x(m/s^2)",  "b_a_y(m/s^2)", "b_a_z(m/s^2)"};
}

std::vector<std::string> EstimatorBase::perturbationLabels() const {
  return std::vector<std::string>{
      "p_WB_W_x(m)",   "p_WB_W_y(m)",  "p_WB_W_z(m)",   "theta_WB_x",
      "theta_WB_y",    "theta_WB_z",   "v_WB_W_x(m/s)", "v_WB_W_y(m/s)",
      "v_WB_W_z(m/s)", "b_g_x(rad/s)", "b_g_y(rad/s)",  "b_g_z(rad/s)",
      "b_a_x(m/s^2)",  "b_a_y(m/s^2)", "b_a_z(m/s^2)"};
}

bool EstimatorBase::printStatesAndStdevs(std::ostream& stream, const Eigen::MatrixXd *cov) const {
  uint64_t poseId = statesMap_.rbegin()->first;
  printNavState(stream, poseId);

  printImuParameters(stream, poseId);

  printGravityParameters(stream);

  printCameraParameters(stream, poseId);

  Eigen::VectorXd stateStd;
  if (cov == nullptr) {
    Eigen::MatrixXd covariance;
    computeCovariance(&covariance);
    stateStd = covariance.diagonal().cwiseSqrt();
  } else {
    stateStd = cov->diagonal().cwiseSqrt();
  }
  stream << " " << stateStd.transpose().format(swift_vio::kSpaceInitFmt);
  return true;
}

std::string EstimatorBase::headerLine(const std::string delimiter) const {
  std::stringstream stream;
  stream << "timestamp(sec)" << delimiter << "frameId" << delimiter;
  std::vector<std::string> variableList = variableLabels();
  for (const auto& variable : variableList) {
    stream << variable << delimiter;
  }
  std::vector<std::string> minVarList = perturbationLabels();
  for (const auto &variable : minVarList) {
    stream << "std_" << variable << delimiter;
  }
  return stream.str();
}

std::string EstimatorBase::rmseHeaderLine(const std::string delimiter) const {
  std::stringstream ss;
  std::vector<std::string> minVarList = perturbationLabels();
  ss << "timestamp(sec)" << delimiter;
  for (const auto &variable : minVarList) {
    ss << variable << delimiter;
  }
  return ss.str();
}

okvis::Time EstimatorBase::removeState(uint64_t stateId) {
  StateMap::iterator it = statesMap_.find(stateId);
  okvis::Time removedStateTime = it->second.timestamp;
  mapPtr_->removeParameterBlock(it->second.global[GlobalStates::T_WS].id);
  mapPtr_->removeParameterBlock(it->second.global.at(GlobalStates::v_WS).id);

  nframeToLandmarkIds_.erase(stateId);
  statesMap_.erase(it);
  return removedStateTime;
}

const okvis::Duration EstimatorBase::half_window_(0.5);


void getCalibrationParameters(
    std::shared_ptr<const EstimatorBase> estimator, uint64_t latestNFrameId,
    OptimizationResults *result, size_t numCameras) {
  result->nframeId = latestNFrameId;
  result->isKeyframe = estimator->isKeyframe(latestNFrameId);

  result->vector_of_T_SCi.clear();
  result->variableCameraParams_.resize(numCameras);
  for (size_t i = 0u; i < numCameras; ++i) {
    okvis::kinematics::Transformation T_SC;
    estimator->getCameraSensorExtrinsics(i, T_SC);
    result->vector_of_T_SCi.emplace_back(T_SC);

    Eigen::VectorXd optimizedExtrinsicCoeffs;
    estimator->getVariableCameraExtrinsics(latestNFrameId, i, &optimizedExtrinsicCoeffs);

    Eigen::VectorXd optimizedIntrinsics;
    estimator->getVariableCameraIntrinsics(latestNFrameId, i, &optimizedIntrinsics);

    result->variableCameraParams_.at(i).resize(
        optimizedExtrinsicCoeffs.size() + optimizedIntrinsics.size(), 1);
    result->variableCameraParams_.at(i).head(optimizedExtrinsicCoeffs.size()) =
        optimizedExtrinsicCoeffs;
    result->variableCameraParams_.at(i).tail(optimizedIntrinsics.size()) =
        optimizedIntrinsics;
  }

  estimator->getImuAugmentedStatesEstimate(latestNFrameId, 0u, &result->imuExtraParams_);
  estimator->getStateStd(&result->stateStd_);
}


// saving optimized state and saving it in OptimizationResults struct
void getEstimationResult(
    std::shared_ptr<const EstimatorBase> estimator, uint64_t latestNFrameId,
    OptimizationResults *result, size_t numCameras, bool publishImuPropagatedState) {
  okvis::kinematics::Transformation latest_T_WS;
  okvis::SpeedAndBias latestSpeedAndBias;
  estimator->get_T_WS(latestNFrameId, latest_T_WS);
  Eigen::Vector3d latest_v_WS;
  estimator->getSpeed(latestNFrameId, latest_v_WS);
  okvis::Time latestStateTime = estimator->currentFrameTimestamp();

  // if we publish the state after each IMU propagation we do not need to
  // publish it here.
  if (!publishImuPropagatedState) {
    result->T_WS = latest_T_WS;
    result->speedAndBiases = latestSpeedAndBias;
    result->stamp = latestStateTime;
    result->onlyPublishLandmarks = false;
  } else {
    result->onlyPublishLandmarks = true;
  }
  estimator->getLandmarks(result->landmarksVector);
  getCalibrationParameters(estimator, latestNFrameId, result, numCameras);
}

void getVisualizationData(
    std::shared_ptr<const EstimatorBase> estimator,
    ConstMultiFramePtr currentNFrame, ConstMultiFramePtr closestKeyframe,
    VioVisualizer::VisualizationData::Ptr visualizationDataPtr) {
  visualizationDataPtr = VioVisualizer::VisualizationData::Ptr(
      new VioVisualizer::VisualizationData());
  visualizationDataPtr->observations.resize(currentNFrame->numKeypoints());
  MapPoint landmark;
  okvis::ObservationVector::iterator it =
      visualizationDataPtr->observations.begin();
  for (size_t camIndex = 0; camIndex < currentNFrame->numFrames(); ++camIndex) {
    std::vector<uint64_t> landmarkIds;
    estimator->frameLandmarkIds(currentNFrame->id(), camIndex, &landmarkIds);
    for (size_t k = 0; k < currentNFrame->numKeypoints(camIndex); ++k) {
      CHECK(it != visualizationDataPtr->observations.end()) <<
                            "Observation-vector not big enough";
      it->keypointIdx = k;
      currentNFrame->getKeypoint(camIndex, k, it->keypointMeasurement);
      currentNFrame->getKeypointSize(camIndex, k, it->keypointSize);
      it->cameraIdx = camIndex;
      it->frameId = currentNFrame->id();
      it->landmarkId = landmarkIds[k];
      if (estimator->isLandmarkAdded(it->landmarkId)) {
        estimator->getLandmark(it->landmarkId, landmark);
        it->landmark_W = landmark.pointHomog;
        it->numObservations = static_cast<int>(landmark.observations.size());
        if (estimator->isLandmarkInitialized(it->landmarkId))
          it->isInitialized = true;
        else
          it->isInitialized = false;
      } else {
        it->landmark_W = Eigen::Vector4d(
            0, 0, 0,
            0); // set to infinity to tell visualizer that landmark is not added
      }
      ++it;
    }
  }
  visualizationDataPtr->keyFrames = closestKeyframe;
  estimator->get_T_WS(closestKeyframe->id(),
                      visualizationDataPtr->T_WS_keyFrame);

  visualizationDataPtr->currentFrames = currentNFrame;
}


}  // namespace swift_vio
