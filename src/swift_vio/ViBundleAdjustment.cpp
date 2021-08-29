#include <swift_vio/ViBundleAdjustment.h>

#include <okvis/ceres/HomogeneousPointParameterBlock.hpp>
#include <okvis/ceres/PoseParameterBlock.hpp>
#include <okvis/ceres/SpeedAndBiasParameterBlock.hpp>
#include <okvis/ceres/PoseLocalParameterization.hpp>
#include <okvis/FrameTypedefs.hpp>
#include <okvis/IdProvider.hpp>

#include <swift_vio/ceres/CameraTimeParamBlock.hpp>
#include <swift_vio/ceres/EuclideanParamBlockSized.hpp>
#include <swift_vio/ceres/NormalVectorParameterBlock.hpp>
#include <swift_vio/ParallaxAnglePoint.hpp>
#include <swift_vio/PointLandmarkModels.hpp>

namespace swift_vio {
ViBundleAdjustment::ViBundleAdjustment() {

}

ViBundleAdjustment::~ViBundleAdjustment() {

}

int ViBundleAdjustment::addCameraParameterStds(
    const okvis::CameraNoiseParameters &cameraNoiseParameters)
{
  cameraNoiseParametersVec_.push_back(cameraNoiseParameters);
  return cameraNoiseParametersVec_.size() - 1;
}

void ViBundleAdjustment::addCameraSystem(std::shared_ptr<const okvis::cameras::NCameraSystem> cameras) {
  cameraSystem_ = cameras;
}

// Add an IMU to the configuration.
int ViBundleAdjustment::addImu(const okvis::ImuParameters & imuParameters)
{
  if(imuParametersVec_.size()>0u){
    LOG(ERROR) << "only one IMU currently supported";
    return -1;
  }
  imuParametersVec_.emplace_back(new okvis::ImuParameters(imuParameters));
  return imuParametersVec_.size() - 1;
}

void ViBundleAdjustment::buildOptimizationProblem(
    std::shared_ptr<simul::SimDataInterface> data) {
  ::ceres::Problem::Options problemOptions;
  problemOptions.local_parameterization_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.loss_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problemOptions.cost_function_ownership =
      ::ceres::Ownership::DO_NOT_TAKE_OWNERSHIP;
  problem_.reset(new ::ceres::Problem(problemOptions));

  extrinsicLocalParameterization_.reset(new okvis::ceres::PoseLocalParameterization());
  poseLocalParameterization_.reset(new okvis::ceres::PoseLocalParameterization());
  landmarkParameterizationPtr_.reset(new swift_vio::InverseDepthParameterization());
  normalVectorParameterizationPtr_.reset(new swift_vio::NormalVectorParameterization());
  costFunctions_.reserve(200);
  data_ = data;

  addStateVariables();
  addErrorTerms();
}

void ViBundleAdjustment::addStateVariables() {
  data_->rewind();
  do {
    okvis::Time refNFrameTime = data_->currentTime();
    okvis::kinematics::Transformation T_WS_ref = data_->currentPose();
    Eigen::Vector3d v_WS_ref = data_->currentVelocity();
    okvis::ImuParameters refImuParams = data_->referenceImuParameters();

    okvis::ImuMeasurementDeque imuSegment =
        data_->imuMeasurementsSinceLastNFrame();
    // add speed and IMU biases
    okvis::SpeedAndBiases speedAndBias;
    speedAndBias.head<3>() = v_WS_ref;
    speedAndBias.segment<3>(3) = refImuParams.g0;
    speedAndBias.tail<3>() = refImuParams.a0;

    uint64_t sbId = okvis::IdProvider::instance().newId();
    std::shared_ptr<okvis::ceres::SpeedAndBiasParameterBlock> speedAndBiasParameterBlock(
        new okvis::ceres::SpeedAndBiasParameterBlock(speedAndBias, sbId, refNFrameTime));
    idToParameterBlocks_.emplace(sbId, speedAndBiasParameterBlock);

    // TODO(binliang): add pose, i.e., vertex, refer to Estimator::addStates
    uint64_t vertexId = okvis::IdProvider::instance().newId();
    // insert to idToParameterBlocks_
    // also set LocalParameterization

    vertexToState_.emplace(
        vertexId, StateInfo(refNFrameTime, vertexId, sbId,
                            std::shared_ptr<okvis::ImuMeasurementDeque>(
                                new okvis::ImuMeasurementDeque(
                                    imuSegment))));
  } while (data_->nextNFrame());

  // Add the gravity direction.
  uint64_t id = okvis::IdProvider::instance().newId();
  std::shared_ptr<okvis::ceres::NormalVectorParameterBlock> gravityDirectionBlock(
      new okvis::ceres::NormalVectorParameterBlock(data_->imuParameters().gravityDirection(), id));
  gravityDirectionBlock->setLocalParameterizationPtr(normalVectorParameterizationPtr_.get());
  idToParameterBlocks_.emplace(id, gravityDirectionBlock);
  // TODO(jhuai): Also set gravity local parameterization.

  addImuParameters();
  addCameraParameters();
  addLandmarks();
}

void ViBundleAdjustment::addImuParameters() {
  // No need to add Tg Ts Ta because we only calibrate biases for now.
}

void ViBundleAdjustment::addCameraParameters() {
  // TODO(binliang): add camera extrinsics, projection intrinsics, distortion intrinsics, time offset, and frame readout time for each camera.
  // assign a new id for every parameter block.

  // refer to Estimator::addStates.

//  Eigen::VectorXd projIntrinsics;

//  Eigen::VectorXd distortion = intrinsicParams.tail(kDistortionDim);
//  std::shared_ptr<okvis::ceres::EuclideanParamBlock> projectionParamBlock(
//      new okvis::ceres::EuclideanParamBlock(projIntrinsics, nextBlockIndex_++,
//                                            startEpoch, kProjIntrinsicDim));
//  std::shared_ptr<okvis::ceres::EuclideanParamBlock> distortionParamBlock(
//      new okvis::ceres::EuclideanParamBlock(distortion, nextBlockIndex_++,
//                                            startEpoch, kDistortionDim));

//  std::shared_ptr<okvis::ceres::CameraTimeParamBlock> trParamBlock(
//      new okvis::ceres::CameraTimeParamBlock(tr, nextBlockIndex_++,
//                                             startEpoch));
//  std::shared_ptr<okvis::ceres::CameraTimeParamBlock> tdParamBlock(
//      new okvis::ceres::CameraTimeParamBlock(timeOffset, nextBlockIndex_++,
//                                             startEpoch));

//  problem_->AddParameterBlock(projectionParamBlock->parameters(),
//                              kProjIntrinsicDim);
//  problem_->SetParameterBlockConstant(projectionParamBlock->parameters());
//  problem_->AddParameterBlock(distortionParamBlock->parameters(),
//                              kDistortionDim);
//  problem_->SetParameterBlockConstant(distortionParamBlock->parameters());
//  problem_->AddParameterBlock(trParamBlock->parameters(), 1);
//  problem_->SetParameterBlockConstant(trParamBlock->parameters());

//  problem_->AddParameterBlock(tdParamBlock->parameters(),
//                              okvis::ceres::CameraTimeParamBlock::Dimension);
//  problem_->SetParameterBlockConstant(tdParamBlock->parameters());

//  // TODO(binliang): remember these parameter blocks.
//  idToParameterBlocks_.emplace(id, tdParamBlock);
}

void ViBundleAdjustment::addLandmarks() {
  // Note the landmarks are in homogeneous world coordinates
  // TODO(binlang): refer to jacTest
  //   for (size_t i = 0u; i < visibleLandmarks.size(); ++i) {
//     jacTest.addLandmark(visibleLandmarks[i]);
//  }
}

void ViBundleAdjustment::addErrorTerms() {
  addImuFactors();
  addPrior();
  addCameraObservations();
}

void ViBundleAdjustment::addCameraObservations() {
  // 2. add reprojection errors, use RsCameraReprojectionFactor, refer to
  // addReprojectionFactors()
//  for () {
//  problem_->AddResidualBlock(
//      costFunctionPtr.get(), NULL, poseBlocks_[observationIndex]->parameters(),
//      visibleLandmarks_[landmarkIndex]->data(), extrinsicBlock_->parameters(),
//      cameraParameterBlocks_[0]->parameters(),
//      cameraParameterBlocks_[1]->parameters(),
//      cameraParameterBlocks_[2]->parameters(),
//      cameraParameterBlocks_[3]->parameters(),
//      speedAndBiasBlocks_[observationIndex]->parameters());
//  costFunctions_.push_back(costFunctionPtr);
//  }
}

void ViBundleAdjustment::addImuFactors() {
  // TODO(jhuai): account for gravity in the ImuFactor.
  // add IMU factors which include IMU bias relative motion constraints
  // use vertexToState and idToParameterBlocks
  //
//  std::shared_ptr<ceres::ImuError> imuError(
//      new ceres::ImuError(imuMeasurements, *imuParametersVec_.at(i),
//                          lastElementIterator->second.timestamp,
//                          states.timestamp));
//  /*::ceres::ResidualBlockId id = */mapPtr_->addResidualBlock(
//      imuError,
//      NULL,
//      mapPtr_->parameterBlockPtr(lastElementIterator->second.id),
//      mapPtr_->parameterBlockPtr(
//          lastElementIterator->second.sensors.at(SensorStates::Imu).at(i).at(
//              ImuSensorStates::SpeedAndBias).id),
//      mapPtr_->parameterBlockPtr(states.id),
//      mapPtr_->parameterBlockPtr(
//          states.sensors.at(SensorStates::Imu).at(i).at(
//              ImuSensorStates::SpeedAndBias).id));
}

void ViBundleAdjustment::addPrior() {
  // 1. add prior factor for motion (constraining XYZ yaw is enough), refer to
  // Estimator::addStates
}

void ViBundleAdjustment::solve() {
  ::ceres::Solver::Options options;
  // options.check_gradients=true;
  // options.numeric_derivative_relative_step_size = 1e-6;
  // options.gradient_check_relative_precision=1e-2;
  options.minimizer_progress_to_stdout = false;
  ::FLAGS_stderrthreshold =
      google::WARNING; // enable console warnings (Jacobian verification)
  ::ceres::Solver::Summary summary;
  Solve(options, problem_.get(), &summary);

  // print some infos about the optimization
  LOG(INFO) << summary.BriefReport();
}

void ViBundleAdjustment::solveWithOutlierRejection() {
  // refer to maplab solveWithOutlierRejection. Do not implement for now.
}

void ViBundleAdjustment::saveResults(const std::string& outputdir) {
  // save trajectory in maplab vertex format
  // save camera parameters
  // save IMU parameters
}

}  // namespace swift_vio
