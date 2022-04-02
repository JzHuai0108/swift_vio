#include "swift_vio/VioInitializer.h"

#include "swift_vio/EstimationHelper.h"
#include "swift_vio/InitialNavState.hpp"
#include "swift_vio/TimingUtilities.h"
#include "swift_vio/ceres/PoseParameterBlock.hpp"
#include "swift_vio/ceres/EuclideanParamBlockSized.hpp"
#include "swift_vio/FeatureTriangulation.hpp"
#include <swift_vio/PointLandmark.hpp>

#include <okvis/IdProvider.hpp>
#include "okvis/ceres/ImuError.hpp"
#include "okvis/ceres/HomogeneousPointParameterBlock.hpp"
#include <okvis/timing/Timers.hpp>

namespace swift_vio {
VioInitializer::VioInitializer(const okvis::EstimatorOptions &options) :
  EstimatorBase(), estimatorOptions_(options), cauchyLossFunctionPtr_(new ::ceres::CauchyLoss(1)),
  huberLossFunctionPtr_(new ::ceres::HuberLoss(1)), marginalizationResidualId_(0), numNFrames_(0u) {
  initStatus_ = InitializationStatus::Ongoing;
}

void VioInitializer::addLandmarksFromDatabase(
    const Eigen::AlignedMap<uint64_t, PointAndVariance> &/*databaseLandmarks*/) {
  // add these variables to mapPtr_
  // add them to landmarksMap_, and update their status in MapPoint, inState.
}

void VioInitializer::setPointLandmarkOptions(const swift_vio::PointLandmarkOptions& plOptions) {
  pointLandmarkOptions_ = plOptions;
  swift_vio::Feature::optimization_config.max_depth =
      plOptions.triangulationMaxDepth;
  landmarkParamizationPtr_ = createLandmarkLocalParameterization(InverseDepthParameterization::kModelId);
}

void VioInitializer::estimate(
    std::shared_ptr<const VisualMatcherOutput> syncedData) {
  okvis::Time stateTime = TimingUtilities::computeStateTimestamp(cameraRig_, syncedData->currentNFrame);

  inertialMeasForStates_.push_back(syncedData->imuMeasurements);

  if (syncedData->currentNFrame->isKeyframe())
    EstimationHelper::updateFeatureTracks(
        syncedData->featureTracks, syncedData->currentNFrame, &landmarksMap_,
        &nframeToLandmarkIds_);

  if (numNFrames_ == 0) {
    OKVIS_ASSERT_TRUE(Exception, syncedData->currentNFrame->isKeyframe(), "First NFrame should be a keyframe!");
    okvis::kinematics::Transformation T_WS;
    if (initialNavState_.initializeToCustomPose) {
      T_WS.set(initialNavState_.p_WS, initialNavState_.q_WS);
    } else {
      bool success = swift_vio::initPoseFromImu(syncedData->imuMeasurements, stateTime, T_WS);
      OKVIS_ASSERT_TRUE_DBG(
          Exception, success,
          "Pose could not be initialized from imu measurements.");
      initialNavState_.updatePose(T_WS, stateTime);
    }
    statesMap_.emplace(
        std::piecewise_construct,
        std::forward_as_tuple(syncedData->currentNFrame->id()),
        std::forward_as_tuple(syncedData->currentNFrame->id(), stateTime,
                              syncedData->currentNFrame->isKeyframe()));

    EstimationHelper::setImuWindow(inertialMeasForStates_, &statesMap_.rbegin()->second, half_window_);

    EstimationHelper::addNavStateVariables(
        T_WS, initialNavState_.v_WS,
        &statesMap_.rbegin()->second, mapPtr_, false);

    EstimationHelper::addGravityVariable(
          imuParametersVec_.at(0)->gravityDirection(),
          &statesMap_.rbegin()->second, mapPtr_,
          imuParametersVec_.at(0)->estimateGravityDirection);

    EstimationHelper::addImuParameters(imuRig_, imuParametersVec_,
                                       &statesMap_.rbegin()->second, mapPtr_);

    EstimationHelper::addCameraParameters(cameraRig_, cameraNoiseParametersVec_,
                                          &statesMap_.rbegin()->second,
                                          mapPtr_);

    EstimationHelper::addNavStatePriorFactor(initialNavState_,
                                       &statesMap_.rbegin()->second,
                                       mapPtr_);

    EstimationHelper::addCameraParamPriorFactor(
        cameraNoiseParametersVec_, cameraRig_, &statesMap_.rbegin()->second,
        mapPtr_);

    EstimationHelper::addImuPriorFactor(imuParametersVec_,
                                        &statesMap_.rbegin()->second, mapPtr_);
    ++numNFrames_;
    return;
  } else if (!syncedData->currentNFrame->isKeyframe()) {
    LOG(INFO) << "Skip non-keyframe " << syncedData->currentNFrame->id();
    return;
  }

  addLandmarksFromDatabase(syncedData->databaseLandmarks);

  // The factor graph has only navigation states for keyframes and the latest frame, and other parameters.
  okvis::kinematics::Transformation T_WS;
  Eigen::Vector3d v_WS;
  EstimationHelper::predictNavState(syncedData->imuMeasurements, statesMap_.rbegin()->second,
                                        mapPtr_, *imuParametersVec_.at(0), stateTime, &T_WS, &v_WS);
  correctPoseByCameraMotion(syncedData->relPoseToPriorFrames, &T_WS, &v_WS);

  EstimationHelper::setImuWindow(inertialMeasForStates_, &statesMap_.rbegin()->second, half_window_);

  statesMap_.emplace(
      std::piecewise_construct,
      std::forward_as_tuple(syncedData->currentNFrame->id()),
      std::forward_as_tuple(syncedData->currentNFrame->id(), stateTime,
                            syncedData->currentNFrame->isKeyframe()));

  EstimationHelper::setImuWindow(inertialMeasForStates_, &statesMap_.rbegin()->second, half_window_);

  EstimationHelper::addNavStateVariables(
      T_WS, v_WS, &statesMap_.rbegin()->second, mapPtr_, false);

  EstimationHelper::usePreviousGravity((++statesMap_.rbegin())->second, &statesMap_.rbegin()->second);

  EstimationHelper::usePreviousImuBias((++statesMap_.rbegin())->second, &statesMap_.rbegin()->second);

  EstimationHelper::usePreviousImuAugmentedParameters((++statesMap_.rbegin())->second, &statesMap_.rbegin()->second);

  EstimationHelper::usePreviousCameraParameters((++statesMap_.rbegin())->second, &statesMap_.rbegin()->second);

  size_t imuId = 0u;
  okvis::ImuMeasurementDeque imuMeas = inertialMeasForStates_.find((++statesMap_.rbegin())->second.timestamp,
                                                                   statesMap_.rbegin()->second.timestamp, true);
  EstimationHelper::addImuObservationsConstBias(
      imuMeas, imuId, imuRig_.getModelId(imuId), *imuParametersVec_.at(imuId),
      (++statesMap_.rbegin())->second, statesMap_.rbegin()->second, mapPtr_);

  EstimationHelper::addCameraParameterConstraints(
      cameraNoiseParametersVec_, (++statesMap_.rbegin())->second,
      statesMap_.rbegin()->second, mapPtr_);

  Eigen::AlignedVector<PointLandmark> newLandmarkList;
  okvis::TimerSwitchable triangulateTimer("3.1.1.1 triangulateMapPoint", true);
  triangulateTimer.start();
  for (PointMap::iterator pit = landmarksMap_.begin(); pit != landmarksMap_.end(); ++pit) {
    if (pit->second.inState()) {
      continue;
    }
    Eigen::AlignedVector<Eigen::Vector2d> obsList;
    Eigen::AlignedVector<Eigen::Vector2d> obsStdList;
    swift_vio::PointLandmark landmark(okvis::IdProvider::instance().newId(),
                                      InverseDepthParameterization::kModelId,
                                      landmarkParamizationPtr_.get());
    size_t minCulledFramesPlaceHolder = 2;
    std::shared_ptr<swift_vio::PointSharedData> pointDataPtr(
        new swift_vio::PointSharedData());
    triangulateTimer.start();
    TriangulationStatus status = EstimationHelper::triangulateMapPointRs(
        pit->second, statesMap_, mapPtr_, nframeToLandmarkIds_, cameraRig_,
        imuParametersVec_.at(0), &landmark, &obsList, &obsStdList,
        pointDataPtr.get(), nullptr,
        pointLandmarkOptions_.minTrackLengthForMsckf,
        minCulledFramesPlaceHolder, false);
    triangulateTimer.stop();
    if (status.triangulationOk) {
      pit->second.setInitialized(true);
      pit->second.setInState(true);

      Eigen::Vector4d lmkParams =
          Eigen::Map<const Eigen::Vector4d>(landmark.data());
      if (pointDataPtr->anchorIds().size()) {
        pit->second.anchorStateId = pointDataPtr->anchorIds()[0].frameId_;
        pit->second.anchorCameraId = pointDataPtr->anchorIds()[0].cameraIndex_;
        pit->second.pointHomog =
            EstimationHelper::anchoredInverseDepthToWorldCoordinates(
                mapPtr_, cameraRig_, lmkParams,
                pit->second.anchorCamera());
      } else {
        pit->second.pointHomog = lmkParams;
      }

      // add landmark variable to map
      std::shared_ptr<okvis::ceres::HomogeneousPointParameterBlock>
          pointParameterBlock(new okvis::ceres::HomogeneousPointParameterBlock(
              lmkParams, pit->first));
      if (!mapPtr_->addParameterBlock(pointParameterBlock,
                                      okvis::ceres::Map::InverseDepthPoint)) {
        LOG(WARNING) << "Failed to add block for landmark " << pit->first;
      }
    }
  }
  triangulateTimer.stop();

  EstimationHelper::addCameraObservations(statesMap_, nframeToLandmarkIds_, cameraRig_,
                                          &landmarksMap_, mapPtr_, imuParametersVec_.at(0),
                                          cauchyLossFunctionPtr_ ? cauchyLossFunctionPtr_.get() : NULL);

  EstimationHelper::configureSolver(mapPtr_, estimatorOptions_.max_iterations, 2, false);

  mapPtr_->solve();

  EstimationHelper::updateLandmarksFromMap(mapPtr_, cameraRig_, &landmarksMap_);
  EstimationHelper::updateCameraRig(statesMap_.rbegin()->second, mapPtr_, &cameraRig_);
  EstimationHelper::updateImuRig(statesMap_.rbegin()->second, mapPtr_, &imuRig_);

  MapPointVector removedPoints;
  applyMarginalizationStrategy(removedPoints);
  ++numNFrames_;
  if ((int)numNFrames_ >= estimatorOptions_.numKeyframes) {
    initStatus_ = InitializationStatus::RunningNonlinEst;
  }
}

void VioInitializer::correctPoseByCameraMotion(
    const RelativePoseMapType &relPoseToPriorFrames,
    okvis::kinematics::Transformation *T_WS, Eigen::Vector3d */*v_WS*/) const {
  // from relative pose info, choose that one corresponding to a keyframe
  for (const auto &relPoseInfo : relPoseToPriorFrames) {
    auto res = statesMap_.find(relPoseInfo.first.frameId);
    if (res != statesMap_.end() &&
        relPoseInfo.second.status > RansacStatus::FewInliers) {
      okvis::kinematics::Transformation T_SCA, T_WSA, T_SC0;
      getCameraSensorExtrinsics(relPoseInfo.second.cam1.cameraIndex, T_SCA);
      get_T_WS(relPoseInfo.first.frameId, T_WSA);
      getCameraSensorExtrinsics(relPoseInfo.second.cam2.cameraIndex, T_SC0);
      switch (relPoseInfo.second.status) {
      case RansacStatus::RotationOnlyOk:
        LOG(INFO) << "Correcting IMU pose with camera motion from 2D-2D RANSAC "
                     "orientation only.";

        *T_WS = T_WSA * T_SCA * relPoseInfo.second.T_C1C2 * T_SC0.inverse();
        break;
      case RansacStatus::FundamentalMatOk: {
        LOG(INFO) << "Correcting IMU pose with camera motion from 2D-2D RANSAC.";

        // initialize with projected length according to motion prior.
        okvis::kinematics::Transformation T_C1C2_backend =
            T_SCA.inverse() * T_WSA.inverse() * (*T_WS) * T_SC0;
        okvis::kinematics::Transformation T_C1C2_frontend =
            relPoseInfo.second.T_C1C2;
        T_C1C2_frontend.setTranslation(
            T_C1C2_frontend.r() *
            std::max(0.0, double(T_C1C2_frontend.r().transpose() *
                                 T_C1C2_backend.r())));

        *T_WS = T_WSA * T_SCA * T_C1C2_frontend * T_SC0.inverse();
      } break;
      case RansacStatus::PnPOk:
        break;
      default:
        break;
      }
      break;
    }
  }
}

bool VioInitializer::applyMarginalizationStrategy(MapPointVector &/*removedPoints*/) {

//  size_t numKeyframes = estimatorOptions_.numKeyframes;
//  size_t numImuFrames = estimatorOptions_.numImuFrames;
//  // keep the newest numImuFrames
//  std::map<uint64_t, States>::reverse_iterator rit = statesMap_.rbegin();
//  for(size_t k=0; k<numImuFrames; k++){
//    rit++;
//    if(rit==statesMap_.rend()){
//      // nothing to do.
//      return true;
//    }
//  }

//  // remove linear marginalizationError, if existing
//  if (marginalizationErrorPtr_ && marginalizationResidualId_) {
//    bool success = mapPtr_->removeResidualBlock(marginalizationResidualId_);
//    OKVIS_ASSERT_TRUE_DBG(Exception, success,
//                       "could not remove marginalization error");
//    marginalizationResidualId_ = 0;
//    if (!success)
//      return false;
//  }

//  // these will keep track of what we want to marginalize out.
//  std::vector<uint64_t> paremeterBlocksToBeMarginalized;
//  std::vector<bool> keepParameterBlocks;

//  if (!marginalizationErrorPtr_) {
//    marginalizationErrorPtr_.reset(
//        new ceres::MarginalizationError(*mapPtr_.get()));
//  }

//  // distinguish if we marginalize everything or everything but pose
//  std::vector<uint64_t> removeFrames;
//  std::vector<uint64_t> removeAllButPose;
//  std::vector<uint64_t> allLinearizedFrames;
//  size_t countedKeyframes = 0;
//  while (rit != statesMap_.rend()) {
//    if (!rit->second.isKeyframe || countedKeyframes >= numKeyframes) {
//      removeFrames.push_back(rit->second.id);
//    } else {
//      countedKeyframes++;
//    }
//    removeAllButPose.push_back(rit->second.id);
//    allLinearizedFrames.push_back(rit->second.id);
//    ++rit;// check the next frame
//  }

//  // marginalize everything but pose:
//  for(size_t k = 0; k<removeAllButPose.size(); ++k){
//    std::map<uint64_t, States>::iterator it = statesMap_.find(removeAllButPose[k]);
//    for (size_t i = 0; i < it->second.global.size(); ++i) {
//      if (i == GlobalStates::T_WS) {
//        continue; // we do not remove the pose here.
//      }
//      if (!it->second.global[i].exists) {
//        continue; // if it doesn't exist, we don't do anything.
//      }
//      if (mapPtr_->parameterBlockPtr(it->second.global[i].id)->fixed()) {
//        continue;  // we never eliminate fixed blocks.
//      }
//      std::map<uint64_t, States>::iterator checkit = it;
//      checkit++;
//      // only get rid of it, if it's different
//      if(checkit->second.global[i].exists &&
//          checkit->second.global[i].id == it->second.global[i].id){
//        continue;
//      }
//      it->second.global[i].exists = false; // remember we removed
//      paremeterBlocksToBeMarginalized.push_back(it->second.global[i].id);
//      keepParameterBlocks.push_back(false);
//      ceres::Map::ResidualBlockCollection residuals = mapPtr_->residuals(
//          it->second.global[i].id);
//      for (size_t r = 0; r < residuals.size(); ++r) {
//        std::shared_ptr<ceres::ReprojectionErrorBase> reprojectionError =
//            std::dynamic_pointer_cast<ceres::ReprojectionErrorBase>(
//            residuals[r].errorInterfacePtr);
//        if(!reprojectionError){   // we make sure no reprojection errors are yet included.
//          marginalizationErrorPtr_->addResidualBlock(residuals[r].residualBlockId);
//        }
//      }
//    }
//    // add all error terms of the sensor states.
//    for (size_t i = 0; i < it->second.sensors.size(); ++i) {
//      for (size_t j = 0; j < it->second.sensors[i].size(); ++j) {
//        for (size_t k = 0; k < it->second.sensors[i][j].size(); ++k) {
//          if (i == SensorStates::Camera && k == CameraSensorStates::T_XCi) {
//            continue; // we do not remove the extrinsics pose here.
//          }
//          if (!it->second.sensors[i][j][k].exists) {
//            continue;
//          }
//          if (mapPtr_->parameterBlockPtr(it->second.sensors[i][j][k].id)
//              ->fixed()) {
//            continue;  // we never eliminate fixed blocks.
//          }
//          std::map<uint64_t, States>::iterator checkit = it;
//          checkit++;
//          // only get rid of it, if it's different
//          if(checkit->second.sensors[i][j][k].exists &&
//              checkit->second.sensors[i][j][k].id == it->second.sensors[i][j][k].id){
//            continue;
//          }
//          it->second.sensors[i][j][k].exists = false; // remember we removed
//          paremeterBlocksToBeMarginalized.push_back(it->second.sensors[i][j][k].id);
//          keepParameterBlocks.push_back(false);
//          ceres::Map::ResidualBlockCollection residuals = mapPtr_->residuals(
//              it->second.sensors[i][j][k].id);
//          for (size_t r = 0; r < residuals.size(); ++r) {
//            std::shared_ptr<ceres::ReprojectionErrorBase> reprojectionError =
//                std::dynamic_pointer_cast<ceres::ReprojectionErrorBase>(
//                residuals[r].errorInterfacePtr);
//            if(!reprojectionError){   // we make sure no reprojection errors are yet included.
//              marginalizationErrorPtr_->addResidualBlock(residuals[r].residualBlockId);
//            }
//          }
//        }
//      }
//    }
//  }
//  // marginalize ONLY pose now:
//  bool reDoFixation = false;
//  for(size_t k = 0; k<removeFrames.size(); ++k){
//    std::map<uint64_t, States>::iterator it = statesMap_.find(removeFrames[k]);

//    // schedule removal - but always keep the very first frame.
//    //if(it != statesMap_.begin()){
//    if(true){ /////DEBUG
//      it->second.global[GlobalStates::T_WS].exists = false; // remember we removed
//      paremeterBlocksToBeMarginalized.push_back(it->second.global[GlobalStates::T_WS].id);
//      keepParameterBlocks.push_back(false);
//    }

//    // add remaing error terms
//    ceres::Map::ResidualBlockCollection residuals = mapPtr_->residuals(
//        it->second.global[GlobalStates::T_WS].id);

//    for (size_t r = 0; r < residuals.size(); ++r) {
//      // jhuai: redo fixation leads to inconsistent covariance.
//      if(!estimatorOptions_.computeOkvisNees && std::dynamic_pointer_cast<ceres::PoseError>(
//           residuals[r].errorInterfacePtr)){ // avoids linearising initial pose error
//        mapPtr_->removeResidualBlock(residuals[r].residualBlockId);
//        reDoFixation = true;
//        continue;
//      }
//      std::shared_ptr<ceres::ReprojectionErrorBase> reprojectionError =
//          std::dynamic_pointer_cast<ceres::ReprojectionErrorBase>(
//          residuals[r].errorInterfacePtr);
//      if(!reprojectionError){   // we make sure no reprojection errors are yet included.
//        marginalizationErrorPtr_->addResidualBlock(residuals[r].residualBlockId);
//      }
//    }

//    // add remaining error terms of the sensor states.
//    size_t i = SensorStates::Camera;
//    for (size_t j = 0; j < it->second.sensors[i].size(); ++j) {
//      size_t k = CameraSensorStates::T_XCi;
//      if (!it->second.sensors[i][j][k].exists) {
//        continue;
//      }
//      if (mapPtr_->parameterBlockPtr(it->second.sensors[i][j][k].id)
//          ->fixed()) {
//        continue;  // we never eliminate fixed blocks.
//      }
//      std::map<uint64_t, States>::iterator checkit = it;
//      checkit++;
//      // only get rid of it, if it's different
//      if(checkit->second.sensors[i][j][k].exists &&
//          checkit->second.sensors[i][j][k].id == it->second.sensors[i][j][k].id){
//        continue;
//      }
//      it->second.sensors[i][j][k].exists = false; // remember we removed
//      paremeterBlocksToBeMarginalized.push_back(it->second.sensors[i][j][k].id);
//      keepParameterBlocks.push_back(false);
//      ceres::Map::ResidualBlockCollection residuals = mapPtr_->residuals(
//          it->second.sensors[i][j][k].id);
//      for (size_t r = 0; r < residuals.size(); ++r) {
//        std::shared_ptr<ceres::ReprojectionErrorBase> reprojectionError =
//            std::dynamic_pointer_cast<ceres::ReprojectionErrorBase>(
//            residuals[r].errorInterfacePtr);
//        if(!reprojectionError){   // we make sure no reprojection errors are yet included.
//          marginalizationErrorPtr_->addResidualBlock(residuals[r].residualBlockId);
//        }
//      }
//    }

//    // now finally we treat all the observations.
//    OKVIS_ASSERT_TRUE_DBG(Exception, allLinearizedFrames.size()>0, "bug");
//    uint64_t currentKfId = allLinearizedFrames.at(0);

//    {
//      for(PointMap::iterator pit = landmarksMap_.begin();
//          pit != landmarksMap_.end(); ){

//        ceres::Map::ResidualBlockCollection residuals = mapPtr_->residuals(pit->first);

//        // first check if we can skip
//        bool skipLandmark = true;
//        bool hasNewObservations = false;
//        bool justDelete = false;
//        bool marginalize = true;
//        bool errorTermAdded = false;
//        std::map<uint64_t,bool> visibleInFrame;
//        size_t obsCount = 0;
//        for (size_t r = 0; r < residuals.size(); ++r) {
//          std::shared_ptr<ceres::ReprojectionErrorBase> reprojectionError =
//              std::dynamic_pointer_cast<ceres::ReprojectionErrorBase>(
//                  residuals[r].errorInterfacePtr);
//          if (reprojectionError) {
//            uint64_t poseId = mapPtr_->parameters(residuals[r].residualBlockId).at(0).first;
//            // since we have implemented the linearisation to account for robustification,
//            // we don't kick out bad measurements here any more like
//            // if(swift_vio::vectorContains(allLinearizedFrames,poseId)){ ...
//            //   if (error.transpose() * error > 6.0) { ... removeObservation ... }
//            // }
//            if(swift_vio::vectorContains(removeFrames,poseId)){
//              skipLandmark = false;
//            }
//            if(poseId>=currentKfId){
//              marginalize = false;
//              hasNewObservations = true;
//            }
//            if(swift_vio::vectorContains(allLinearizedFrames, poseId)){
//              visibleInFrame.insert(std::pair<uint64_t,bool>(poseId,true));
//              obsCount++;
//            }
//          }
//        }

//        if(residuals.size()==0){
//          mapPtr_->removeParameterBlock(pit->first);
//          removedLandmarks.push_back(pit->second);
//          pit = landmarksMap_.erase(pit);
//          continue;
//        }

//        if(skipLandmark) {
//          pit++;
//          continue;
//        }

//        // so, we need to consider it.
//        for (size_t r = 0; r < residuals.size(); ++r) {
//          std::shared_ptr<ceres::ReprojectionErrorBase> reprojectionError =
//              std::dynamic_pointer_cast<ceres::ReprojectionErrorBase>(
//                  residuals[r].errorInterfacePtr);
//          if (reprojectionError) {
//            uint64_t poseId = mapPtr_->parameters(residuals[r].residualBlockId).at(0).first;
//            if((swift_vio::vectorContains(removeFrames,poseId) && hasNewObservations) ||
//                (!swift_vio::vectorContains(allLinearizedFrames,poseId) && marginalize)){
//              // ok, let's ignore the observation.
//              removeObservationAndResidual(residuals[r].residualBlockId);
//              residuals.erase(residuals.begin() + r);
//              r--;
//            } else if(marginalize && swift_vio::vectorContains(allLinearizedFrames,poseId)) {
//              // TODO: consider only the sensible ones for marginalization
//              if(obsCount<2){ //visibleInFrame.size()
//                removeObservationAndResidual(residuals[r].residualBlockId);
//                residuals.erase(residuals.begin() + r);
//                r--;
//              } else {
//                // add information to be considered in marginalization later.
//                errorTermAdded = true;
//                marginalizationErrorPtr_->addResidualBlock(
//                    residuals[r].residualBlockId, false);
//              }
//            }
//            // check anything left
//            if (residuals.size() == 0) {
//              justDelete = true;
//              marginalize = false;
//            }
//          }
//        }

//        if(justDelete){
//          mapPtr_->removeParameterBlock(pit->first);
//          removedLandmarks.push_back(pit->second);
//          pit = landmarksMap_.erase(pit);
//          continue;
//        }
//        if(marginalize&&errorTermAdded){
//          paremeterBlocksToBeMarginalized.push_back(pit->first);
//          keepParameterBlocks.push_back(false);
//          removedLandmarks.push_back(pit->second);
//          pit = landmarksMap_.erase(pit);
//          continue;
//        }

//        pit++;
//      }
//    }

//    // update book-keeping and go to the next frame
//    //if(it != statesMap_.begin()){ // let's remember that we kept the very first pose
//    if(true) { ///// DEBUG
//      multiFramePtrMap_.erase(it->second.id);
//      statesMap_.erase(it->second.id);
//    }
//  }

//  // now apply the actual marginalization
//  if(paremeterBlocksToBeMarginalized.size()>0){
//    std::vector< ::ceres::ResidualBlockId> addedPriors;
//    marginalizationErrorPtr_->marginalizeOut(paremeterBlocksToBeMarginalized, keepParameterBlocks);
//  }

//  // update error computation
//  if(paremeterBlocksToBeMarginalized.size()>0){
//    marginalizationErrorPtr_->updateErrorComputation();
//  }

//  // add the marginalization term again
//  if(marginalizationErrorPtr_->num_residuals()==0){
//    marginalizationErrorPtr_.reset();
//  }
//  if (marginalizationErrorPtr_) {
//  std::vector<std::shared_ptr<okvis::ceres::ParameterBlock> > parameterBlockPtrs;
//  marginalizationErrorPtr_->getParameterBlockPtrs(parameterBlockPtrs);
//  marginalizationResidualId_ = mapPtr_->addResidualBlock(
//      marginalizationErrorPtr_, NULL, parameterBlockPtrs);
//  OKVIS_ASSERT_TRUE_DBG(Exception, marginalizationResidualId_,
//                     "could not add marginalization error");
//  if (!marginalizationResidualId_)
//    return false;
//  }

//	if(reDoFixation){
//	  // finally fix the first pose properly
//		//mapPtr_->resetParameterization(statesMap_.begin()->first, ceres::Map::Pose3d);
//		okvis::kinematics::Transformation T_WS_0;
//		get_T_WS(statesMap_.begin()->first, T_WS_0);
//		Eigen::Matrix<double, 6, 6> information;
//		initialNavState_.toInformation(&information);
//	  std::shared_ptr<ceres::PoseError > poseError(new ceres::PoseError(T_WS_0, information));
//	  mapPtr_->addResidualBlock(poseError,NULL,mapPtr_->parameterBlockPtr(statesMap_.begin()->first));
//	}

  std::vector<uint64_t> toRemoveStateIds;
  for (auto riter = ++statesMap_.rbegin(); riter != statesMap_.rend(); ++riter) {
    if (!riter->second.isKeyframe) {
      toRemoveStateIds.push_back(riter->first);
    }
  }

  std::sort(toRemoveStateIds.begin(), toRemoveStateIds.end());
  // remove landmark observations
  for (PointMap::iterator it = landmarksMap_.begin();
       it != landmarksMap_.end();) {
    MapPoint& mapPoint = it->second;
    ObservationMap::iterator obsIter = mapPoint.observations.begin();
    for (uint64_t stateId : toRemoveStateIds) {
      while (obsIter != mapPoint.observations.end() &&
             obsIter->first.frameId < stateId) {
        ++obsIter;
      }
      while (obsIter != mapPoint.observations.end() &&
             obsIter->first.frameId == stateId) {
        // loop in case that there are more than one observations in an NFrame for a landmark.
        const okvis::KeypointIdentifier& kpi = obsIter->first;
        auto mfp = nframeToLandmarkIds_.find(kpi.frameId);
        mfp->second.setLandmarkId(kpi.cameraIndex, kpi.keypointIndex, 0);

        obsIter = mapPoint.observations.erase(obsIter);
      }
    }
    if (mapPoint.observations.size() == 0u) {
      uint64_t landmarkId = it->first;
      mapPtr_->removeParameterBlock(landmarkId);
      it = landmarksMap_.erase(it);
    } else {
      ++it;
    }
  }

  // remove states
  for (auto it = toRemoveStateIds.begin(); it != toRemoveStateIds.end(); ++it) {
    if (statesMap_.find(*it) == statesMap_.end()) {
      nframeToLandmarkIds_.erase(*it);
    } else {
      removeState(*it);
    }
  }
  return true;
}

bool VioInitializer::computeCovariance(Eigen::MatrixXd* cov) const {
  if (!estimatorOptions_.computeOkvisNees) {
    *cov = Eigen::Matrix<double, 15, 15>::Identity();
    return false;
  }
  uint64_t poseId = statesMap_.rbegin()->second.id;
  uint64_t speedId = statesMap_.rbegin()->second.global.at(GlobalStates::v_WS).id;
  uint64_t biasId = statesMap_.rbegin()
                                ->second.sensors.at(SensorStates::Imu)
                                .at(0)
                                .at(ImuSensorStates::Bias)
                                .id;
  return mapPtr_->computeNavStateCovariance(poseId, {speedId, biasId},
                                            marginalizationResidualId_, cov);
}

bool VioInitializer::computeCovarianceCeres(
    Eigen::MatrixXd *cov, ::ceres::CovarianceAlgorithmType covAlgorithm) const {
  uint64_t poseId = statesMap_.rbegin()->second.id;
  uint64_t speedId = statesMap_.rbegin()->second.global.at(GlobalStates::v_WS).id;
  uint64_t biasId = statesMap_.rbegin()
                                ->second.sensors.at(SensorStates::Imu)
                                .at(0)
                                .at(ImuSensorStates::Bias)
                                .id;
  std::vector<
      Eigen::Matrix<double, -1, -1, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>>
      covarianceBlockList;
  bool status = mapPtr_->getParameterBlockMinimalCovariance(
      {poseId, speedId, biasId}, mapPtr_->problemUnsafe(), &covarianceBlockList,
      covAlgorithm);
  if (status) {
    cov->resize(6 + 9, 6 + 9);
    cov->topLeftCorner<6, 6>() = covarianceBlockList[0];
    cov->block<6, 3>(0, 6) = covarianceBlockList[1];
    cov->block<6, 6>(0, 9) = covarianceBlockList[2];
    cov->block<3, 3>(6, 6) = covarianceBlockList[3];
    cov->block<3, 6>(6, 9) = covarianceBlockList[4];
    cov->block<6, 6>(9, 9) = covarianceBlockList[5];
    // the lower triangular part
    cov->block<3, 6>(6, 0) = covarianceBlockList[1].transpose();
    cov->block<6, 6>(9, 0) = covarianceBlockList[2].transpose();
    cov->block<6, 3>(9, 6) = covarianceBlockList[4].transpose();
  } else {
    LOG(INFO)
        << "The ceres::Covariance with SPARSE_QR often raises rank deficient "
           "Jacobian exception because there are low-disparity landmarks.";
  }
  return status;
}

}  // namespace swift_vio
