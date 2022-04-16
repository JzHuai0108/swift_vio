#include "swift_vio/VioInitializer.h"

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
    States &currentState = statesMap_.rbegin()->second;

    EstimationHelper::setImuWindow(inertialMeasForStates_, &currentState, half_window_);

    EstimationHelper::addNavStateVariables(
        T_WS, initialNavState_.v_WS,
        &currentState, mapPtr_, false);

    EstimationHelper::addGravityVariable(
          imuParametersVec_.at(0)->gravityDirection(),
          &currentState, mapPtr_,
          imuParametersVec_.at(0)->isGravityDirectionVariable());

    EstimationHelper::addImuParameters(imuRig_, imuParametersVec_,
                                       &currentState, mapPtr_);

    EstimationHelper::addCameraParameters(cameraRig_, cameraNoiseParametersVec_,
                                          &currentState,
                                          mapPtr_);

    EstimationHelper::addNavStatePriorFactor(initialNavState_,
                                       &currentState,
                                       mapPtr_);

    EstimationHelper::addImuPriorFactor(imuParametersVec_, &currentState, mapPtr_);

    EstimationHelper::addCameraParamPriorFactor(cameraNoiseParametersVec_, cameraRig_,
                                                &currentState, mapPtr_);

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

  uint64_t currentStateId = statesMap_.rbegin()->first;
  States &currentState = statesMap_.rbegin()->second;
  const States &previousState = (++statesMap_.rbegin())->second;
  EstimationHelper::setImuWindow(inertialMeasForStates_, &currentState, half_window_);

  EstimationHelper::addNavStateVariables(
      T_WS, v_WS, &currentState, mapPtr_, false);

  EstimationHelper::usePreviousGravity(previousState, &currentState);

  if (estimatorOptions_.constantBias) {
    EstimationHelper::usePreviousImuBias(previousState, &currentState);
  } else {
    EstimationHelper::addImuBiasParameters(imuRig_, &currentState, mapPtr_);
  }

  EstimationHelper::usePreviousImuAugmentedParameters(previousState, &currentState);

  EstimationHelper::usePreviousCameraParameters(previousState, &currentState);

  size_t imuId = 0u;
  okvis::ImuMeasurementDeque imuMeas = inertialMeasForStates_.find(previousState.timestamp,
                                                                   currentState.timestamp, true);
  if (estimatorOptions_.constantBias) {
    EstimationHelper::addImuObservationsConstBias(
        imuMeas, imuId, imuRig_.getModelId(imuId), *imuParametersVec_.at(imuId),
        previousState, currentState, mapPtr_);
  } else {
    EstimationHelper::addImuObservations(
        imuMeas, imuId, imuRig_.getModelId(imuId), *imuParametersVec_.at(imuId),
        previousState, currentState, mapPtr_);
  }

  EstimationHelper::addCameraParameterConstraints(
      cameraNoiseParametersVec_, previousState,
      currentState, mapPtr_);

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
      std::shared_ptr<okvis::ceres::InverseDepthPointBlock>
          pointParameterBlock(new okvis::ceres::InverseDepthPointBlock(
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

  okvis::kinematics::Transformation T_W0B0;
  EstimationHelper::get_T_WB(mapPtr_, currentStateId, T_W0B0);

  mapPtr_->solve();

  EstimationHelper::transferWorldFrame(statesMap_, T_W0B0, currentStateId, mapPtr_, &landmarksMap_);

  EstimationHelper::updateLandmarksFromMap(mapPtr_, cameraRig_, &landmarksMap_);
  EstimationHelper::updateCameraRig(currentState, mapPtr_, cameraNoiseParametersVec_, &cameraRig_);
  EstimationHelper::updateImuRig(currentState, mapPtr_, &imuRig_);

  applyMarginalizationStrategy(marginalizedLandmarks_);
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

bool VioInitializer::applyMarginalizationStrategy(MapPointVector &removedLandmarks) {
  removedLandmarks.clear();
  if ((int)statesMap_.size() <= estimatorOptions_.numKeyframes) {
    return true;
  }

  std::vector<uint64_t> removeFrames;  // ordered keyframes to remove
  EstimationHelper::findRedundantNavStates(statesMap_, mapPtr_, &removeFrames, 1, 1);
  LOG(INFO) << "Marginalizing frame " << removeFrames.size() << " id " << removeFrames[0] << ".";
  std::vector<uint64_t> nonlinKeyframes;  // ordered keyframes to keep.
  // Note every frame used for estimation in VioInitializer is a keyframe.
  nonlinKeyframes.reserve(2);
  nonlinKeyframes.push_back((++statesMap_.rbegin())->first);
  nonlinKeyframes.push_back(statesMap_.rbegin()->first);

  for (auto it = nonlinKeyframes.begin(); it != nonlinKeyframes.end();) {
    if (vectorContains(removeFrames, *it)) {
      LOG(WARNING) << "Removing a recent keyframe " << *it << ".";
      it = nonlinKeyframes.erase(it);
    } else {
      ++it;
    }
  }

//  size_t numKeyframes = estimatorOptions_.numKeyframes;
//  size_t numImuFrames = estimatorOptions_.numImuFrames;
  // keep the newest numImuFrames
//  std::map<uint64_t, States>::reverse_iterator rit = statesMap_.rbegin();
//  for(size_t k=0; k<numImuFrames; k++){
//    rit++;
//    if(rit==statesMap_.rend()){
//      // nothing to do.
//      return true;
//    }
//  }

  // remove linear marginalizationError, if existing
  if (marginalizationErrorPtr_ && marginalizationResidualId_) {
    bool success = mapPtr_->removeResidualBlock(marginalizationResidualId_);
    OKVIS_ASSERT_TRUE_DBG(Exception, success,
                       "could not remove marginalization error");
    marginalizationResidualId_ = 0;
    if (!success)
      return false;
  }

  // these will keep track of what we want to marginalize out.
  std::vector<uint64_t> paremeterBlocksToBeMarginalized;
  std::vector<bool> keepParameterBlocks;

  if (!marginalizationErrorPtr_) {
    marginalizationErrorPtr_.reset(
        new okvis::ceres::MarginalizationError(*mapPtr_.get()));
  }

  // distinguish if we marginalize everything or everything but pose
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

  // marginalize nav states and sensor parameters.
  for(size_t k = 0; k<removeFrames.size(); ++k){
    std::map<uint64_t, States>::iterator it = statesMap_.find(removeFrames[k]);
    for (size_t i = 0; i < it->second.global.size(); ++i) {
//      if (i == GlobalStates::T_WS) {
//        continue; // we do not remove the pose here.
//      }
      if (!it->second.global[i].exists) {
        continue; // if it doesn't exist, we don't do anything.
      }
      if (mapPtr_->parameterBlockPtr(it->second.global[i].id)->fixed()) {
        continue;  // we never eliminate fixed blocks.
      }
      std::map<uint64_t, States>::iterator checkit = it;
      checkit++;
      // only get rid of it, if it's different
      if(checkit->second.global[i].exists &&
          checkit->second.global[i].id == it->second.global[i].id){
        continue;
      }
      it->second.global[i].exists = false; // remember we removed
      paremeterBlocksToBeMarginalized.push_back(it->second.global[i].id);
      keepParameterBlocks.push_back(false);
      okvis::ceres::Map::ResidualBlockCollection residuals = mapPtr_->residuals(
          it->second.global[i].id);
      for (size_t r = 0; r < residuals.size(); ++r) {
        std::shared_ptr<okvis::ceres::RsReprojectionErrorAidpBase> reprojectionError =
            std::dynamic_pointer_cast<okvis::ceres::RsReprojectionErrorAidpBase>(
            residuals[r].errorInterfacePtr);
        if(!reprojectionError){   // we make sure no reprojection errors are yet included.
          marginalizationErrorPtr_->addResidualBlock(residuals[r].residualBlockId);
        }
      }
    }
    // add all error terms of the sensor states.
    for (size_t i = 0; i < it->second.sensors.size(); ++i) {
      for (size_t j = 0; j < it->second.sensors[i].size(); ++j) {
        for (size_t k = 0; k < it->second.sensors[i][j].size(); ++k) {
//          if (i == SensorStates::Camera && k == CameraSensorStates::T_XCi) {
//            continue; // we do not remove the extrinsics pose here.
//          }
          if (!it->second.sensors[i][j][k].exists) {
            continue;
          }
          if (mapPtr_->parameterBlockPtr(it->second.sensors[i][j][k].id)
              ->fixed()) {
            continue;  // we never eliminate fixed blocks.
          }
          std::map<uint64_t, States>::iterator checkit = it;
          checkit++;
          // only get rid of it, if it's different
          if(checkit->second.sensors[i][j][k].exists &&
              checkit->second.sensors[i][j][k].id == it->second.sensors[i][j][k].id){
            continue;
          }
          it->second.sensors[i][j][k].exists = false; // remember we removed
          paremeterBlocksToBeMarginalized.push_back(it->second.sensors[i][j][k].id);
          keepParameterBlocks.push_back(false);
          okvis::ceres::Map::ResidualBlockCollection residuals = mapPtr_->residuals(
              it->second.sensors[i][j][k].id);
          for (size_t r = 0; r < residuals.size(); ++r) {
            std::shared_ptr<okvis::ceres::RsReprojectionErrorAidpBase> reprojectionError =
                std::dynamic_pointer_cast<okvis::ceres::RsReprojectionErrorAidpBase>(
                residuals[r].errorInterfacePtr);
            if(!reprojectionError){   // we make sure no reprojection errors are yet included.
              marginalizationErrorPtr_->addResidualBlock(residuals[r].residualBlockId);
            }
          }
        }
      }
    }
  }

  // now finally we treat all the observations.
//    OKVIS_ASSERT_TRUE_DBG(Exception, allLinearizedFrames.size()>0, "bug");
//    uint64_t currentKfId = allLinearizedFrames.at(0);

  {  // record landmarks to marginalize.
    for(PointMap::iterator pit = landmarksMap_.begin(); pit != landmarksMap_.end(); ) {
      if (vectorContains(removeFrames, pit->second.anchorStateId)) {
        // jhuai: Find landmarks hosted in the removed frames,
        // erase their observation in the latest keyframes,
        // then remember to marginalize these landmarks and their observations.
        EstimationHelper::removeObservationInFrames(
            nonlinKeyframes, &pit->second.observations, mapPtr_,
            &nframeToLandmarkIds_);

        if (pit->second.observations.size() < 2u) {
          // Unmarking observations in landmark Ids is generally unnecessary.
          for (auto oit : pit->second.observations) {
            auto mfp = nframeToLandmarkIds_.find(oit.first.frameId);
            mfp->second.setLandmarkId(oit.first.cameraIndex,
                                      oit.first.keypointIndex, 0);
          }
          mapPtr_->removeParameterBlock(pit->first);
          removedLandmarks.emplace_back(pit->second);
          pit = landmarksMap_.erase(pit);
          continue;
        }

        for (auto oit = pit->second.observations.begin(); oit != pit->second.observations.end(); ++oit) {
          CHECK(oit->second.residualId) << "An observation has no residual block?";
          CHECK(statesMap_.find(oit->first.frameId) != statesMap_.end()) << "The nav state for an observation has been removed before?";
          marginalizationErrorPtr_->addResidualBlock(
              reinterpret_cast<::ceres::ResidualBlockId>(oit->second.residualId), false);
          // Unmarking observations in landmark Ids is unnecessary because
          // the nframe and landmark Ids will be removed altogether.
        }

        paremeterBlocksToBeMarginalized.push_back(pit->first);
        keepParameterBlocks.push_back(false);
        removedLandmarks.emplace_back(pit->second);
        pit = landmarksMap_.erase(pit);
      } else {
        // jhuai: Otherwise, erase observations from the removed frames of landmarks
        // not hosted in the removed frames.
        EstimationHelper::removeObservationInFrames(
            removeFrames,
            &pit->second.observations, mapPtr_, nullptr);
        // Unmarking observations in landmark Ids is unnecessary because
        // the nframe and landmark Ids will be removed altogether.

        if (pit->second.observations.size() == 0u) {
          mapPtr_->removeParameterBlock(pit->first);
          removedLandmarks.emplace_back(pit->second);
          pit = landmarksMap_.erase(pit);
        } else {
          ++pit;
        }
      }
    } // every mappoint
  }

  // remove states
  for (auto it = removeFrames.begin(); it != removeFrames.end(); ++it) {
    auto sit = statesMap_.find(*it);
    CHECK(sit != statesMap_.end()) << "The redundant frame has been removed before?";
    nframeToLandmarkIds_.erase(*it);
    statesMap_.erase(sit);
  }

  // now apply the actual marginalization
  if(paremeterBlocksToBeMarginalized.size()>0){
    std::vector< ::ceres::ResidualBlockId> addedPriors;
    marginalizationErrorPtr_->marginalizeOut(paremeterBlocksToBeMarginalized, keepParameterBlocks);
  }

  // update error computation
  if(paremeterBlocksToBeMarginalized.size()>0){
    marginalizationErrorPtr_->updateErrorComputation();
  }

  // add the marginalization term again
  if(marginalizationErrorPtr_->num_residuals()==0){
    marginalizationErrorPtr_.reset();
  }
  if (marginalizationErrorPtr_) {
  std::vector<std::shared_ptr<okvis::ceres::ParameterBlock> > parameterBlockPtrs;
  marginalizationErrorPtr_->getParameterBlockPtrs(parameterBlockPtrs);
  marginalizationResidualId_ = mapPtr_->addResidualBlock(
      marginalizationErrorPtr_, NULL, parameterBlockPtrs);
  OKVIS_ASSERT_TRUE_DBG(Exception, marginalizationResidualId_,
                     "could not add marginalization error");
  if (!marginalizationResidualId_)
    return false;
  }

  return true;
}

bool VioInitializer::computeCovariance(Eigen::MatrixXd* cov) const {
//  auto start1 = std::chrono::high_resolution_clock::now();
//  bool resQR = computeCovarianceCeres(cov, ::ceres::CovarianceAlgorithmType::SPARSE_QR);
//  auto stop1 = std::chrono::high_resolution_clock::now();
//  auto duration1 = std::chrono::duration_cast<std::chrono::microseconds>(stop1 - start1);

//  Eigen::MatrixXd covSVD;
//  auto start2 = std::chrono::high_resolution_clock::now();
  bool resSVD = computeCovarianceCeres(cov, ::ceres::CovarianceAlgorithmType::DENSE_SVD);
//  auto stop2 = std::chrono::high_resolution_clock::now();
//  auto duration2 = std::chrono::duration_cast<std::chrono::microseconds>(stop2 - start2);
//  if (resQR && resSVD) {
//    LOG(INFO) << "ceres cov QR takes " << duration1.count() << " us vs SVD "
//              << duration2.count() << " us.QR cov\n"
//              << *cov << "\nSVD cov\n"
//              << covSVD;
//  }
  return resSVD;
}

bool VioInitializer::computeCovarianceSchur(Eigen::MatrixXd* cov) const {
  uint64_t poseId = statesMap_.rbegin()->second.id;
  uint64_t speedId = statesMap_.rbegin()->second.global.at(GlobalStates::v_WS).id;
  uint64_t biasId = statesMap_.rbegin()
                                ->second.sensors.at(SensorStates::Imu)
                                .at(0)
                                .at(ImuSensorStates::Bias)
                                .id;
  bool res = mapPtr_->computeNavStateCovariance(poseId, {speedId, biasId},
                                            marginalizationResidualId_, cov);
  return res;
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
    swift_vio::upperTriangularBlocksToSymmMatrix(covarianceBlockList, cov);
  } else {
    LOG(INFO)
        << "The ceres::Covariance with SPARSE_QR often raises rank deficient "
           "Jacobian exception because there are low-disparity landmarks.";
  }
  return status;
}

bool VioInitializer::computeFullCovarianceCeres(
    Eigen::MatrixXd *cov, ::ceres::CovarianceAlgorithmType covAlgorithm) const {
  std::vector<uint64_t> varIdList;
  varIdList.reserve(20);
  const States &currentState = statesMap_.rbegin()->second;

  for (const SpecificSensorStatesContainer &sensor :
       currentState.sensors.at(SensorStates::Imu)) {
    for (const auto &varinfo : sensor) {
      if (varinfo.exists) {
        varIdList.emplace_back(varinfo.id);
      }
    }
  }

  const auto &varinfo = currentState.global.at(GlobalStates::GravityDirection);
  if (varinfo.exists) {
    varIdList.emplace_back(varinfo.id);
  }

  for (const SpecificSensorStatesContainer &sensor :
       currentState.sensors.at(SensorStates::Camera)) {
    for (const auto &varinfo : sensor) {
      if (varinfo.exists) {
        varIdList.emplace_back(varinfo.id);
      }
    }
  }

  for (const auto &state : statesMap_) {
    varIdList.emplace_back(state.second.global.at(GlobalStates::T_WS).id);
    varIdList.emplace_back(state.second.global.at(GlobalStates::v_WS).id);
    // The biases in VioInitializer is assumed random constant.
  }

  std::vector<
      Eigen::Matrix<double, -1, -1, Eigen::RowMajor>,
      Eigen::aligned_allocator<Eigen::Matrix<double, -1, -1, Eigen::RowMajor>>>
      covarianceBlockList;
  bool status = mapPtr_->getParameterBlockMinimalCovariance(
      varIdList, mapPtr_->problemUnsafe(), &covarianceBlockList,
      covAlgorithm);
  if (status) {
    swift_vio::upperTriangularBlocksToSymmMatrix(covarianceBlockList, cov);
  }
  return status;
}

}  // namespace swift_vio
