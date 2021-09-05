#include <swift_vio/ViBundleAdjustment.h>

#include <okvis/ceres/HomogeneousPointParameterBlock.hpp>
#include <okvis/ceres/PoseParameterBlock.hpp>
#include <okvis/ceres/SpeedAndBiasParameterBlock.hpp>
#include <okvis/ceres/PoseLocalParameterization.hpp>
#include <okvis/FrameTypedefs.hpp>
#include <okvis/IdProvider.hpp>
#include <okvis/ceres/PoseError.hpp>
#include <okvis/ceres/ImuError.hpp>

#include <swift_vio/ceres/CameraTimeParamBlock.hpp>
#include <swift_vio/ceres/EuclideanParamBlockSized.hpp>
#include <swift_vio/ceres/EuclideanParamBlock.hpp>
#include <swift_vio/ceres/NormalVectorParameterBlock.hpp>
#include <swift_vio/ceres/ImuErrorWithGravity.hpp>
#include <swift_vio/ParallaxAnglePoint.hpp>
#include <swift_vio/PointLandmarkModels.hpp>
#include <swift_vio/ProjParamOptModels.hpp>
#include <swift_vio/IoUtil.hpp>

#include <swift_vio/ceres/RsReprojectionError.hpp>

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
    problem_->AddParameterBlock(speedAndBiasParameterBlock->parameters(), speedAndBiasParameterBlock->dimension());

    // TODO(binliang): add pose, i.e., vertex, refer to Estimator::addStates
    uint64_t vertexId = okvis::IdProvider::instance().newId();
    // insert to idToParameterBlocks_
    std::shared_ptr<okvis::ceres::PoseParameterBlock> poseParameterBlock(
        new okvis::ceres::PoseParameterBlock(T_WS_ref, vertexId, refNFrameTime));
    idToParameterBlocks_.emplace(vertexId, poseParameterBlock);
    // also set LocalParameterization
    problem_->AddParameterBlock(poseParameterBlock->parameters(),
                                poseParameterBlock->dimension(),
                                poseLocalParameterization_.get());
    poseParameterBlock->setLocalParameterizationPtr(poseLocalParameterization_.get());
    vertexIdContainer.push_back(vertexId);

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
  gravityDirectionBlockId_ = id;

  // addImuParameters();
  addCameraParameters();
  addLandmarks();
}

void ViBundleAdjustment::addImuParameters() {
  // No need to add Tg Ts Ta because we only calibrate biases for now.
  // Estimator.cpp : 252~265 //by bl xiugai
  for (auto it = idToParameterBlocks_.begin(); it != idToParameterBlocks_.end(); it++){
    if(it->second->typeInfo()=="SpeedAndBiasParameterBlock"){
      problem_->AddParameterBlock(it->second->parameters(),
                                  it->second->dimension());
    }
  } 
}

void ViBundleAdjustment::addCameraParameters() {
  // TODO(binliang): add camera extrinsics, projection intrinsics, distortion intrinsics, time offset, and frame readout time for each camera.
  // assign a new id for every parameter block.
  //  // TODO(binliang): remember these parameter blocks.
  //  idToParameterBlocks_.emplace(id, tdParamBlock);

  // Estimator.cpp: 224~249  by bl
  // SmootherJacobianUtilities.cpp: 91~188   by bl 
  // cameraSystem_
  /* add camera extrinsics: T_SC 
   projection intrinsics: cameraGeometry.getIntrinsics(I);I.head  sm: 150~151
   distortion intrinsics: cameraGeometry.getIntrinsics(I);I.tail<cameraGeometry.distortion_t::NumDistortionIntrinsics>()
   time offset: cameraGeometry.imageDelay
   frame readout time: cameraGeometry.readoutTime */
  data_->rewind();
  okvis::Time startTime = data_->currentTime();
  for(size_t i=0; i<cameraSystem_->numCameras(); ++i){
    // extrinsics
    okvis::kinematics::Transformation T_SC = *(cameraSystem_->T_SC(i));
    uint64_t ext_id = okvis::IdProvider::instance().newId();
    std::shared_ptr<okvis::ceres::PoseParameterBlock> extrinsicsParameterBlockPtr(
        new okvis::ceres::PoseParameterBlock(T_SC, ext_id, startTime));  //xiugai time
    idToParameterBlocks_.emplace(ext_id, extrinsicsParameterBlockPtr);
    problem_->AddParameterBlock(extrinsicsParameterBlockPtr->parameters(),
                                extrinsicsParameterBlockPtr->dimension(),
                                poseLocalParameterization_.get());
    extrinsicsParameterBlockPtr->setLocalParameterizationPtr(poseLocalParameterization_.get());
    // problem_->SetParameterBlockConstant(extrinsicsParameterBlockPtr->parameters());

    // get cameraGeometry
    std::shared_ptr<const okvis::cameras::CameraBase> mycameraGeometry = cameraSystem_->cameraGeometry(i);  //xiugai CameraBase
    Eigen::VectorXd intrinsicParams;
    mycameraGeometry->getIntrinsics(intrinsicParams);

    uint64_t int_id = okvis::IdProvider::instance().newId();
    int kIntrinsicDim = kProjIntrinsicDim + kDistortionDim;
    std::shared_ptr<okvis::ceres::EuclideanParamBlock> intrinsicParamBlock(
        new okvis::ceres::EuclideanParamBlock(
            intrinsicParams, int_id, startTime,
            kIntrinsicDim));

    idToParameterBlocks_.emplace(int_id, intrinsicParamBlock);
    problem_->AddParameterBlock(intrinsicParamBlock->parameters(),
                                intrinsicParamBlock->dimension());
    problem_->SetParameterBlockConstant(intrinsicParamBlock->parameters());

    // frame readout time
    double tr = mycameraGeometry->readoutTime();
    uint64_t tr_id = okvis::IdProvider::instance().newId();
    std::shared_ptr<okvis::ceres::CameraTimeParamBlock> trParamBlock(
        new okvis::ceres::CameraTimeParamBlock(tr, tr_id, startTime));
    idToParameterBlocks_.emplace(tr_id, trParamBlock);
    problem_->AddParameterBlock(trParamBlock->parameters(), 1);
    // problem_->SetParameterBlockConstant(trParamBlock->parameters());

    // time offset
    double td = mycameraGeometry->imageDelay();
    uint64_t td_id = okvis::IdProvider::instance().newId();
    std::shared_ptr<okvis::ceres::CameraTimeParamBlock> tdParamBlock(
        new okvis::ceres::CameraTimeParamBlock(td, td_id, startTime));
    idToParameterBlocks_.emplace(td_id, tdParamBlock);
    problem_->AddParameterBlock(tdParamBlock->parameters(),
                                okvis::ceres::CameraTimeParamBlock::Dimension);
    // problem_->SetParameterBlockConstant(tdParamBlock->parameters());     

    // CameraBlockIdContainer.push_back(CameraBlockInfo(ext_id,projint_id,distint_id,tr_id,td_id));
    CameraBlockIdContainer.push_back(CameraBlockInfo(ext_id,int_id,tr_id,td_id));
  }
}

void ViBundleAdjustment::addLandmarks() {
  // Note the landmarks are in homogeneous world coordinates
  // TODO(binlang): refer to jacTest

  // SmootherJacobianUtilities.cpp: 277~283   by bl 
  for(size_t i=0; i<data_->homogeneousPoints().size(); ++i){
    uint64_t lm_id = okvis::IdProvider::instance().newId();
    std::shared_ptr<okvis::ceres::HomogeneousPointParameterBlock> HomogeneousPointParameterBlock(
        new okvis::ceres::HomogeneousPointParameterBlock(data_->homogeneousPoints()[i], 
                                                         lm_id)); //data_.landmarkIds()[i]
    idToParameterBlocks_.emplace(lm_id, HomogeneousPointParameterBlock);
    problem_->AddParameterBlock(HomogeneousPointParameterBlock->parameters(),
                                HomogeneousPointParameterBlock->dimension(),
                                landmarkParameterizationPtr_.get());
    HomogeneousPointParameterBlock->setLocalParameterizationPtr(landmarkParameterizationPtr_.get());
    problem_->SetParameterBlockConstant(HomogeneousPointParameterBlock->parameters()); // xiugai

    landmarkIdContainer.push_back(lm_id);
  }
}

void ViBundleAdjustment::addErrorTerms() {
  addImuFactors();
  addPrior();
  addCameraObservations();
}

void ViBundleAdjustment::addCameraObservations() {
  // 2. add reprojection errors, use RsCameraReprojectionFactor, refer to
  // addReprojectionFactors()

  // SmootherJacobianUtilities.cpp: 438~458   by bl
  // Estimator.cpp: 1474~1511 by bl
  data_->rewind();
  size_t refIndex = 0;
  for(auto it=vertexToState_.begin();it!=vertexToState_.end();it++){
    //std::cout<<it->first<<"   "<<it->second.vertexId<<std::endl;
  }
  do {
    okvis::Time refNFrameTime = data_->currentTime();

    // assemble a multi-frame
    std::shared_ptr<okvis::MultiFrame> mf(new okvis::MultiFrame);
    mf->setId(refIndex);
    okvis::Time frameStamp = refNFrameTime - 
                             okvis::Duration(cameraSystem_->cameraGeometry(0)->imageDelay());
    mf->setTimestamp(frameStamp);
    mf->resetCameraSystemAndFrames(*cameraSystem_);
    for (size_t j = 0u; j < cameraSystem_->numCameras(); ++j) {
      mf->setTimestamp(j, frameStamp);
    }

    // add landmark observations
    std::vector<std::vector<int>> keypointIndices;
    data_->addFeaturesToNFrame(cameraSystem_, mf, &keypointIndices);
    std::shared_ptr<const okvis::ImuMeasurementDeque> imuMeasDequePtr = 
                               vertexToState_.at(vertexIdContainer[refIndex]).imuMeasCanopy; //stateinfo vextex get? xiugai
    for(size_t i=0u; i<cameraSystem_->numCameras(); i++){
      // xiu gai camera
      std::shared_ptr<okvis::cameras::CameraBase> temp = std::const_pointer_cast<okvis::cameras::CameraBase>(cameraSystem_->cameraGeometry(i));
      std::shared_ptr<swift_vio::DistortedPinholeCameraGeometry> mycameraGeometry =  std::dynamic_pointer_cast<swift_vio::DistortedPinholeCameraGeometry>(temp);
      for(size_t j=0u; j<keypointIndices[i].size(); j++){
        if(keypointIndices[i][j] != -1){
          // 2Dkeypoint
          Eigen::Vector2d keypoint;
          mf->getKeypoint(i, keypointIndices[i][j], keypoint);

          // cost function
          std::shared_ptr<::ceres::CostFunction> costFunctionPtr;
          std::shared_ptr<okvis::ceres::RsReprojectionError<
              swift_vio::DistortedPinholeCameraGeometry>>
              localCostFunctionPtr(
                  new okvis::ceres::RsReprojectionError<
                      swift_vio::DistortedPinholeCameraGeometry>(
                      mycameraGeometry, keypoint, 
                      swift_vio::kCovariance, imuMeasDequePtr,
                      std::shared_ptr<const Eigen::Matrix<double, 6, 1>>(),
                      refNFrameTime, frameStamp, data_->imuParameters().g));    //xiugai imuParametersVec_[0]
          costFunctionPtr = std::static_pointer_cast<::ceres::CostFunction>(localCostFunctionPtr);

          // parameter_blocks set_value : map.cpp 396~403 xiugai
          std::vector<double*> parameter_blocks = {
            idToParameterBlocks_[vertexIdContainer[refIndex]]->parameters(),
            idToParameterBlocks_[landmarkIdContainer[j]]->parameters(),
            idToParameterBlocks_[CameraBlockIdContainer[i].TBCId]->parameters(),
            idToParameterBlocks_[CameraBlockIdContainer[i].IntrinsicsId]->parameters(),
            idToParameterBlocks_[CameraBlockIdContainer[i].trId]->parameters(),
            idToParameterBlocks_[CameraBlockIdContainer[i].tdId]->parameters(),
            idToParameterBlocks_[vertexToState_.at(vertexIdContainer[refIndex]).speedAndBiasId]->parameters(),
            idToParameterBlocks_[gravityDirectionBlockId_]->parameters()
          };

          // add residualBlock
          problem_->AddResidualBlock(costFunctionPtr.get(), NULL, parameter_blocks);
          costFunctions_.push_back(costFunctionPtr);  // remember in order to avert premature cost function destruction.
        }
      }
    }
    refIndex++;
  } while (data_->nextNFrame());
}

void ViBundleAdjustment::addImuFactors() {
  // TODO(jhuai): account for gravity in the ImuFactor.
  // add IMU factors which include IMU bias relative motion constraints
  // use vertexToState and idToParameterBlocks
  // Estimator.cpp: 319~338  by bl

  data_->rewind();
  size_t refIndex = 0;
  //init xiugai
  okvis::Time lastFrameTime = data_->currentTime();
  refIndex++;
  data_->nextNFrame();
  do {
    okvis::Time refNFrameTime = data_->currentTime();

    // add IMU error terms
    std::shared_ptr<const okvis::ImuMeasurementDeque> imuMeasDequePtr = 
                              vertexToState_.at(vertexIdContainer[refIndex]).imuMeasCanopy; 
    for (size_t i = 0; i < imuParametersVec_.size(); ++i) {
      std::shared_ptr<okvis::ceres::ImuErrorWithGravity> ImuErrorWithGravity(
          new okvis::ceres::ImuErrorWithGravity(*imuMeasDequePtr, *imuParametersVec_.at(i),
                              lastFrameTime,
                              refNFrameTime));
      // parameter_blocks
      std::vector<double*> parameter_blocks = {
        idToParameterBlocks_[vertexIdContainer[refIndex-1]]->parameters(),
        idToParameterBlocks_[vertexToState_.at(vertexIdContainer[refIndex-1]).speedAndBiasId]->parameters(),
        idToParameterBlocks_[vertexIdContainer[refIndex]]->parameters(),
        idToParameterBlocks_[vertexToState_.at(vertexIdContainer[refIndex]).speedAndBiasId]->parameters(),
        idToParameterBlocks_[gravityDirectionBlockId_]->parameters()
      };
      // add residualBlock
      problem_->AddResidualBlock(ImuErrorWithGravity.get(), NULL, parameter_blocks); //xiugai
      costFunctions_.push_back(ImuErrorWithGravity);  // remember in order to avert premature cost function destruction.
    }
    lastFrameTime = refNFrameTime;
    refIndex++;
  } while (data_->nextNFrame()); //*/
}

void ViBundleAdjustment::addPrior() {
  // 1. add prior factor for motion (constraining XYZ yaw is enough), refer to
  // Estimator::addStates, Here is no need to implement

  // Estimator.cpp: 269~274  by bl
  // create global states
  data_->rewind();
  okvis::kinematics::Transformation T_WS = data_->currentPose();
  size_t refIndex = 0;
  okvis::Time refNFrameTime = data_->currentTime();

  // add residualBlock
  Eigen::Matrix<double, 6, 6> information;
  initialNavState_.toInformation(&information);  // xiugai
  std::shared_ptr<okvis::ceres::PoseError > poseError(new okvis::ceres::PoseError(T_WS, information));
  problem_->AddResidualBlock(poseError.get(), NULL, idToParameterBlocks_[vertexIdContainer[refIndex]]->parameters());  //xiugai

  costFunctions_.push_back(poseError);            // remember in order to avert premature cost function destruction.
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
  // time(sec), pxyz, qxyzw, velocity, bias gyro, bias accel,
  std::string truthFile = outputdir + "/trajectory.txt";
  saveRefMotion(truthFile);

  // save gravity vector
  std::string gdFile = outputdir + "/GravityDirection.txt";
  saveGravityDirection(gdFile);

  // save camera parameters {T_BCi, proj, dist, td, tr}
  std::string cameraFile = outputdir + "/cameraSystem.txt";
  // simul::saveCameraParameters(std::const_pointer_cast<okvis::cameras::NCameraSystem>(cameraSystem_), cameraFile);
  saveCameraParameters(cameraFile);

  // save IMU parameters
  // Tg Ts Ta
  std::string imuSampleFile = outputdir + "/IMU.txt";
  saveSpeedAndBias(imuSampleFile);
}

void ViBundleAdjustment::saveSpeedAndBias(const std::string ImuFile) {
  std::ofstream stream(ImuFile);
  data_->rewind();
  size_t count=0;
  do{
    double* sbtemp = idToParameterBlocks_[vertexToState_.at(vertexIdContainer[count]).speedAndBiasId]->parameters();
    double* gdtemp = idToParameterBlocks_[gravityDirectionBlockId_]->parameters();
    // save speed and IMU biases
    stream<< sbtemp[0]<< " " <<sbtemp[1]<< " " <<sbtemp[2]
                  << " " << sbtemp[3]<< " " <<sbtemp[4]<< " " <<sbtemp[5]
                  << " " << sbtemp[6]<< " " <<sbtemp[7]<< " " <<sbtemp[8]
                  << " " << gdtemp[0]<< " " <<gdtemp[1]<< " "<<gdtemp[2]<< std::endl;
    count++;
  }while(data_->nextNFrame());
  stream.close();
}

void ViBundleAdjustment::saveCameraParameters(const std::string cameraFile) {
  std::ofstream stream(cameraFile);
  for (size_t i = 0u; i < cameraSystem_->numCameras(); ++i) {
    double* extemp = idToParameterBlocks_[CameraBlockIdContainer[i].TBCId]->parameters();
    for(size_t j=0;j<idToParameterBlocks_[CameraBlockIdContainer[i].TBCId]->dimension();j++){
      stream << *(extemp+j) << " ";
    }
     stream<< std::endl;
    double* pintemp = idToParameterBlocks_[CameraBlockIdContainer[i].IntrinsicsId]->parameters();
    for(size_t j=0;j<idToParameterBlocks_[CameraBlockIdContainer[i].IntrinsicsId]->dimension();j++){
      stream << *(pintemp+j) << " ";
    }
     stream<< std::endl;
    double* tdtemp = idToParameterBlocks_[CameraBlockIdContainer[i].tdId]->parameters();
    stream << *(tdtemp) << " ";
    double* trtemp = idToParameterBlocks_[CameraBlockIdContainer[i].trId]->parameters();
    stream << *(trtemp) << " ";

     stream<< std::endl;
  }
  stream.close();
}

void ViBundleAdjustment::saveRefMotion(const std::string &truthFile) {
  std::ofstream truthStream;
  truthStream.open(truthFile, std::ofstream::out);
  truthStream << "%state timestamp, frameIdInSource, T_WS(xyz, qxyzw), v_WS" << std::endl;

  data_->rewind();
  uint64_t id = 0u;
  do {
    double* Posetemp = idToParameterBlocks_[vertexIdContainer[id]]->parameters();
    double* Veltemp = idToParameterBlocks_[vertexToState_.at(vertexIdContainer[id]).speedAndBiasId]->parameters();
    truthStream << data_->currentTime() << " " << id << " " << std::setfill(' ');
    for(size_t j=0;j<idToParameterBlocks_[vertexIdContainer[id]]->dimension();j++){
      truthStream << *(Posetemp+j) << " ";
    }
    for(size_t j=0;j<idToParameterBlocks_[vertexToState_.at(vertexIdContainer[id]).speedAndBiasId]->dimension();j++){
      truthStream << *(Veltemp+j) << " ";
    }
    truthStream<< std::endl;
    ++id;
  } while (data_->nextNFrame());
  truthStream.close();
}

void ViBundleAdjustment::saveGravityDirection(const std::string gdFile) {
  std::ofstream stream(gdFile);
  double* gdtemp = idToParameterBlocks_[gravityDirectionBlockId_]->parameters();
  stream<<gdtemp[0]<< " " <<gdtemp[1]<< " "<<gdtemp[2]<< std::endl;
  stream.close();
}

}  // namespace swift_vio


