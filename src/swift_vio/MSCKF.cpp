#include <swift_vio/MSCKF.hpp>

#include <glog/logging.h>

#include <okvis/assert_macros.hpp>
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/ceres/PoseError.hpp>
#include <okvis/ceres/PoseParameterBlock.hpp>
#include <okvis/ceres/RelativePoseError.hpp>
#include <okvis/ceres/SpeedAndBiasError.hpp>
#include <okvis/IdProvider.hpp>
#include <okvis/MultiFrame.hpp>

#include <swift_vio/CameraObservationModel.h>
#include <swift_vio/ceres/EpipolarFactor.hpp>
#include <swift_vio/ceres/EuclideanParamBlock.hpp>
#include <swift_vio/FilterHelper.hpp>

#include <swift_vio/PointLandmark.hpp>
#include <swift_vio/PointLandmarkModels.hpp>
#include <swift_vio/PointSharedData.hpp>
#include <swift_vio/EkfUpdater.h>

DECLARE_bool(use_first_estimate);
DECLARE_bool(use_RK4);

DEFINE_bool(use_Iekf, false,
            "use iterated EKF in optimization, empirically IEKF cost at"
            "least twice as much time as EKF");

namespace swift_vio {
MSCKF::MSCKF(std::shared_ptr<okvis::ceres::Map> mapPtr)
    : HybridFilter(mapPtr) {}

// The default constructor.
MSCKF::MSCKF() {}

MSCKF::~MSCKF() {}

FeatureJacobianStatus MSCKF::featureJacobianGeneric(
    const okvis::MapPoint &mp, swift_vio::PointLandmark *pointLandmark,
    std::shared_ptr<swift_vio::PointSharedData> pointDataPtr,
    Eigen::MatrixXd &H_oi,
    Eigen::Matrix<double, Eigen::Dynamic, 1> &r_oi, Eigen::MatrixXd &R_oi,
    Eigen::Matrix<double, Eigen::Dynamic, 3> * /*pH_fi*/,
    std::vector<uint64_t> *orderedCulledFrameIds) const {
  FeatureJacobianStatus jacStatus;

  // dimension of variables used in computing feature Jacobians, including
  // camera intrinsics and all cloned states except the most recent one
  // in which the marginalized observations should never occur.
  int featureVariableDimen = minimalDimOfAllCameraParams() +
                             kClonedStateMinimalDimen * (statesMap_.size() - 1);
  int residualBlockDim = CameraObservationModel::residualDim(
        estimatorOptions_.cameraObservationModelId);
  // all observations for this feature point
  std::vector<Eigen::Vector2d, Eigen::aligned_allocator<Eigen::Vector2d>>
      obsInPixel;
  std::vector<double> vRi;         // std noise in pixels, 2Nx1
  computeHTimer.start();

  pointDataPtr.reset(new swift_vio::PointSharedData());
  pointLandmark->setModelId(pointLandmarkOptions_.landmarkModelId);
  jacStatus.triangulationStatus = triangulateMapPoint(
      mp, obsInPixel, *pointLandmark, vRi,
      pointDataPtr.get(), orderedCulledFrameIds, estimatorOptions_.useEpipolarConstraint);
  if (!jacStatus.triangulationStatus.triangulationOk) {
    computeHTimer.stop();
    return jacStatus;
  }
  if (orderedCulledFrameIds) {
    pointDataPtr->removeExtraObservations(*orderedCulledFrameIds, &vRi);
  }
  pointDataPtr->computePoseAndVelocityForJacobians();
  pointDataPtr->computeSharedJacobians(estimatorOptions_.cameraObservationModelId);
  CHECK_NE(statesMap_.rbegin()->first, pointDataPtr->lastFrameId())
      << "The landmark should not be observed by the latest frame in MSCKF.";

  // containers of the above Jacobians for all observations of a mappoint
  std::vector<Eigen::MatrixXd, Eigen::aligned_allocator<Eigen::MatrixXd>> vJ_X;
  std::vector<Eigen::Matrix<double, Eigen::Dynamic, 3>,
              Eigen::aligned_allocator<Eigen::Matrix<double, Eigen::Dynamic, 3>>>
      vJ_pfi;
  std::vector<Eigen::VectorXd,
              Eigen::aligned_allocator<Eigen::VectorXd>>
      vri;  // residuals for feature i

  size_t numPoses = pointDataPtr->numObservations();
  size_t numValidObs = 0;
  auto itFrameIds = pointDataPtr->begin();
  auto itRoi = vRi.begin();

  // compute Jacobians for a measurement in image j of the current feature i
  for (size_t observationIndex = 0; observationIndex < numPoses; ++observationIndex) {
    Eigen::MatrixXd J_x(residualBlockDim, featureVariableDimen);
    Eigen::Matrix<double, Eigen::Dynamic, 3> J_pfi(residualBlockDim, 3);
    Eigen::VectorXd residual(residualBlockDim, 1);

    Eigen::Matrix2d obsCov = Eigen::Matrix2d::Identity();
    double imgNoiseStd = *itRoi;
    obsCov(0, 0) = imgNoiseStd * imgNoiseStd;
    imgNoiseStd = *(itRoi + 1);
    obsCov(1, 1) = imgNoiseStd * imgNoiseStd;
    swift_vio::MeasurementJacobianStatus status = measurementJacobianAutoDiff(
        *pointLandmark, obsInPixel[observationIndex],
        observationIndex, pointDataPtr, &J_x, &J_pfi, &residual);
    if (status != swift_vio::MeasurementJacobianStatus::Successful) {
      if (status == swift_vio::MeasurementJacobianStatus::
                        AssociateAnchorProjectionFailed ||
          status == swift_vio::MeasurementJacobianStatus::
                        MainAnchorProjectionFailed) {
        computeHTimer.stop();
        return jacStatus;
      }
      ++itFrameIds;
      itRoi += 2;
      continue;
    }

    vri.push_back(residual);
    vJ_X.push_back(J_x);
    vJ_pfi.push_back(J_pfi);

    ++numValidObs;
    ++itFrameIds;
    itRoi += 2;
  }
  if (numValidObs < pointLandmarkOptions_.minTrackLengthForMsckf) {
    computeHTimer.stop();
    jacStatus.triangulationStatus.lackObservations = true;
    return jacStatus;
  }

  // Now we stack the Jacobians and marginalize the point position related
  // dimensions. In other words, project $H_{x_i}$ onto the nullspace of
  // $H_{f^i}$
  Eigen::MatrixXd H_xi(residualBlockDim * numValidObs, featureVariableDimen);
  Eigen::MatrixXd H_fi(residualBlockDim * numValidObs, 3);
  Eigen::VectorXd ri(residualBlockDim * numValidObs, 1);
  Eigen::MatrixXd Ri =
      Eigen::MatrixXd::Identity(residualBlockDim * numValidObs, residualBlockDim * numValidObs);
  for (size_t saga = 0; saga < numValidObs; ++saga) {
    size_t sagax = saga * residualBlockDim;
    H_xi.block(sagax, 0, residualBlockDim, featureVariableDimen) = vJ_X[saga];
    H_fi.block(sagax, 0, residualBlockDim, 3) = vJ_pfi[saga];
    ri.segment(sagax, residualBlockDim) = vri[saga];
    Ri.block(sagax, sagax, residualBlockDim, residualBlockDim).setIdentity();
  }

  if (estimatorOptions_.cameraObservationModelId != okvis::ceres::EpipolarFactorBase::kModelId) {
    int columnRankHf = jacStatus.triangulationStatus.raysParallel ? 2 : 3;
    // (rDim * n) x ((rDim * n)-columnRankHf), n==numValidObs
    Eigen::MatrixXd nullQ =
        FilterHelper::leftNullspaceWithRankCheck(H_fi, columnRankHf);
    r_oi.noalias() = nullQ.transpose() * ri;
    H_oi.noalias() = nullQ.transpose() * H_xi;
    R_oi = nullQ.transpose() * (Ri * nullQ).eval();
  } else {
    r_oi = ri;
    H_oi = H_xi;
    R_oi = Ri;
  }

  vri.clear();
  vJ_pfi.clear();
  vJ_X.clear();
  computeHTimer.stop();
  jacStatus.successful = true;
  return jacStatus;
}

FeatureJacobianStatus MSCKF::featureJacobian(
    const okvis::MapPoint &mp, swift_vio::PointLandmark *pointLandmark,
    std::shared_ptr<swift_vio::PointSharedData> pointSharedData,
    Eigen::MatrixXd &H_oi, Eigen::Matrix<double, Eigen::Dynamic, 1> &r_oi,
    Eigen::MatrixXd &R_oi, Eigen::Matrix<double, Eigen::Dynamic, 3> *pH_fi,
    std::vector<uint64_t> *orderedCulledFrameIds) const {
  if (pointLandmarkOptions_.landmarkModelId ==
          swift_vio::ParallaxAngleParameterization::kModelId ||
      estimatorOptions_.cameraObservationModelId !=
          okvis::ceres::ReprojectionError2dBase::kModelId) {
    return featureJacobianGeneric(mp, pointLandmark, pointSharedData,
                                  H_oi, r_oi, R_oi, pH_fi,
                                  orderedCulledFrameIds);
  } else {
    return HybridFilter::featureJacobian(mp, pointLandmark, pointSharedData,
                                         H_oi, r_oi, R_oi,
                                         pH_fi, orderedCulledFrameIds);
  }
}

int MSCKF::computeStackedJacobianAndResidual(
    Eigen::MatrixXd *T_H, Eigen::Matrix<double, Eigen::Dynamic, 1> *r_q,
    Eigen::MatrixXd *R_q) {
  // compute and stack Jacobians and Residuals for landmarks observed no more
  int numMarginalizedLandmarks = 0;
  int culledPoints[2] = {0};
  const size_t gravityDimInCov = imuParametersVec_.at(0)->estimateGravityDirection ? 2u : 0u;
  int featureVariableDimen = gravityDimInCov + minimalDimOfAllCameraParams() +
      kClonedStateMinimalDimen * (statesMap_.size() - 1);
  int dimH_o[2] = {0, featureVariableDimen};
  const int camParamStartIndex = navStateAndImuParamsMinimalDim(0u);
  const Eigen::MatrixXd variableCov =
      covariance_.block(camParamStartIndex, camParamStartIndex, dimH_o[1], dimH_o[1]);
  // containers of Jacobians of measurements
  Eigen::AlignedVector<Eigen::Matrix<double, -1, 1>> vr_o;
  Eigen::AlignedVector<Eigen::MatrixXd> vH_o;
  Eigen::AlignedVector<Eigen::MatrixXd> vR_o;

  std::vector<std::pair<uint64_t, int>> msckfLandmarks;
  msckfLandmarks.reserve(pointLandmarkOptions_.maxMarginalizedLandmarks);
  for (okvis::PointMap::const_iterator it = landmarksMap_.begin();
       it != landmarksMap_.end(); ++it) {
    if (it->second.measurementType() == FeatureTrackStatus::kMsckfTrack) {
      msckfLandmarks.emplace_back(it->first, it->second.observations.size());
    }
  }
  std::sort(msckfLandmarks.begin(), msckfLandmarks.end(),
            [](const std::pair<uint64_t, int> &a,
               const std::pair<uint64_t, int> &b) -> bool {
              return a.second > b.second;
            });

  for (auto idAndLength : msckfLandmarks) {
    okvis::MapPoint &mapPoint = landmarksMap_.at(idAndLength.first);
    if (numMarginalizedLandmarks >= pointLandmarkOptions_.maxMarginalizedLandmarks) {
      mapPoint.setMeasurementFate(FeatureTrackStatus::kLeftOver);
      continue;
    }
    swift_vio::PointLandmark pointLandmark(
        mapPoint.id, pointLandmarkOptions_.landmarkModelId,
        landmarkParamizationPtr_.get());
    Eigen::MatrixXd H_oi;                           //(nObsDim, dimH_o[1])
    H_oi.resize(0, featureVariableDimen);
    Eigen::Matrix<double, Eigen::Dynamic, 1> r_oi;  //(nObsDim, 1)
    Eigen::MatrixXd R_oi;                           //(nObsDim, nObsDim)
    std::shared_ptr<swift_vio::PointSharedData> pointSharedData;
    FeatureJacobianStatus jacStatus = featureJacobian(mapPoint, &pointLandmark, pointSharedData,
                                                      H_oi, r_oi, R_oi);
    if (!jacStatus.successful) {
      if (estimatorOptions_.useEpipolarConstraint) {
        jacStatus = featureJacobianEpipolar(mapPoint, &H_oi, &r_oi, &R_oi,
                                            ENTIRE_TRACK);
      }
      if (!jacStatus.successful) {
        mapPoint.setMeasurementFate(FeatureTrackStatus::kComputingJacobiansFailed);
        ++culledPoints[0];
        continue;
      }
    }

    if (!FilterHelper::gatingTest(H_oi, r_oi, R_oi, variableCov, estimatorOptions_.useMahalanobisGating)) {
      mapPoint.setMeasurementFate(FeatureTrackStatus::kPotentialOutlier);
      ++culledPoints[1];
      continue;
    }
    mapPoint.setMeasurementFate(FeatureTrackStatus::kSuccessful);
    vr_o.push_back(r_oi);
    vR_o.push_back(R_oi);
    vH_o.push_back(H_oi);
    dimH_o[0] += r_oi.rows();
    ++mTrackLengthAccumulator[mapPoint.observations.size()];
    ++numMarginalizedLandmarks;
  }
  VLOG(1) << "Used #MSCKF landmarks " << numMarginalizedLandmarks << " out of "
          << msckfLandmarks.size() << " candidates.";
  if (dimH_o[0] == 0) {
    return 0;
  }
  Eigen::MatrixXd H_o = Eigen::MatrixXd::Zero(dimH_o[0], featureVariableDimen);
  Eigen::Matrix<double, -1, 1> r_o(dimH_o[0], 1);
  Eigen::MatrixXd R_o = Eigen::MatrixXd::Zero(dimH_o[0], dimH_o[0]);
  FilterHelper::stackJacobianAndResidual(vH_o, vr_o, vR_o, &H_o, &r_o, &R_o);
  FilterHelper::shrinkResidual(H_o, r_o, R_o, T_H, r_q, R_q);
  return dimH_o[0];
}

void MSCKF::optimize(size_t /*numIter*/, size_t /*numThreads*/, bool verbose) {
  uint64_t currFrameId = currentFrameId();
  OKVIS_ASSERT_EQ(
      Exception,
      covariance_.rows() - startIndexOfClonedStatesFast(),
      kClonedStateMinimalDimen * statesMap_.size(), "Inconsistent covDim and number of states");
  if (loopFrameAndMatchesList_.size() > 0) {
    LOG(INFO) << "MSCKF receives #loop frames " << loopFrameAndMatchesList_.size()
              << " but has not implemented relocalization yet!";
    loopFrameAndMatchesList_.clear();
  }

  // mark tracks of features that are not tracked in current frame.
  int numTracked = 0;
  int featureVariableDimen = minimalDimOfAllCameraParams() +
      kClonedStateMinimalDimen * (statesMap_.size() - 1);
  int navAndImuParamsDim = navStateAndImuParamsMinimalDim();
  for (okvis::PointMap::iterator it = landmarksMap_.begin();
       it != landmarksMap_.end(); ++it) {
    numTracked += (it->second.trackedInCurrentFrame(currFrameId) ? 1 : 0);
    it->second.updateStatus(currFrameId, pointLandmarkOptions_.minTrackLengthForMsckf,
                            std::numeric_limits<std::size_t>::max());
  }
  trackingRate_ = static_cast<double>(numTracked) /
      static_cast<double>(landmarksMap_.size());

  if (FLAGS_use_Iekf) {
    updateIekf(navAndImuParamsDim, featureVariableDimen);
  } else {
    updateEkf(navAndImuParamsDim, featureVariableDimen);
  }
  if (numResiduals_ == 0) {
    return;
  }

  // update landmarks that are tracked in the current frame(the newly inserted
  // state)
  {
    updateLandmarksTimer.start();
    const int camIdx = 0;
    const okvis::kinematics::Transformation T_SC0 = cameraRig_.getCameraExtrinsic(camIdx);

    okvis::kinematics::Transformation T_WSc;
    get_T_WS(currentFrameId(), T_WSc);
    okvis::kinematics::Transformation T_CcW = (T_WSc * T_SC0).inverse();
    slamStats_.startUpdatingSceneDepth();

    for (auto it = landmarksMap_.begin(); it != landmarksMap_.end();
         ++it) {
      if (it->second.measurementType() != FeatureTrackStatus::kPremature ||
          it->second.observations.size() < pointLandmarkOptions_.minTrackLengthForMsckf)
        continue;

      // update coordinates of map points, this is only necessary when
      // (1) they are used to predict the points projection in new frames OR
      // (2) to visualize the point quality
      Eigen::AlignedVector<Eigen::Vector2d> obsInPixel;
      std::vector<uint64_t> frameIds;
      std::vector<double> vRi;  // std noise in pixels

      swift_vio::PointLandmark pointLandmark(
          it->first,
          okvis::ceres::HomogeneousPointLocalParameterization::kModelId,
          &homogeneousLandmarkParamization_);
      swift_vio::PointSharedData psd;
      swift_vio::TriangulationStatus status =
          triangulateMapPoint(it->second, obsInPixel, pointLandmark, vRi,
                               &psd, nullptr, false);
      if (status.triangulationOk) {
        it->second.quality = 1.0;
        Eigen::Vector4d homogeneousPoint = pointLandmark.estimate();
        it->second.pointHomog = homogeneousPoint;
        if (!status.raysParallel && !status.flipped) {
          Eigen::Vector4d hpA = T_CcW * homogeneousPoint;
          slamStats_.addLandmarkDepth(hpA[2]);
        }
      } else {
        it->second.quality = 0.0;
      }
    }
    slamStats_.finishUpdatingSceneDepth();
    VLOG(1) << "median scene depth " << slamStats_.medianSceneDepth();
    updateLandmarksTimer.stop();
  }

  if (verbose) {
    LOG(INFO) << mapPtr_->summary.FullReport();
  }
}

bool MSCKF::tryToInitialize(std::shared_ptr<const okvis::MultiFrame> multiFrame,
                            bool translated) {
  return HybridFilter::tryToInitializeWithOptimizer(multiFrame, translated,
                                                    true);
}
}  // namespace swift_vio
