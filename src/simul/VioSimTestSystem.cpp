#include "simul/VioSimTestSystem.hpp"

#include <gtsam/SlidingWindowSmoother.hpp>

#include <okvis/IdProvider.hpp>

#include <swift_vio/PointLandmarkModels.hpp>

#include <swift_vio/StatAccumulator.h>
#include <swift_vio/TFVIO.hpp>
#include <swift_vio/VioEvaluationCallback.hpp>
#include <swift_vio/VioFactoryMethods.hpp>

#include <simul/CameraSystemCreator.hpp>
#include <simul/gflags.hpp>
#include <simul/numeric_ceres_residual_Jacobian.hpp>

#undef DEBUG_EXCEPTION  // debug exception with customized_terminate().

namespace simul {
typedef boost::iterator_range<std::vector<std::pair<double, double>>::iterator>
    HistogramType;

void outputFeatureHistogram(const std::string &featureHistFile,
                            const HistogramType &hist) {
  std::ofstream featureHistStream(featureHistFile, std::ios_base::out);
  double total = 0.0;
  featureHistStream << "Histogram of number of features in images (bin "
                    << "lower bound, value)" << std::endl;
  for (size_t i = 0; i < hist.size(); i++) {
    featureHistStream << hist[i].first << " " << hist[i].second << std::endl;
    total += hist[i].second;
  }
  if (std::fabs(total - 1.0) > 1e-4) {
    std::cerr << "Total of feature histogram densities " << total << " != 1.\n";
  }
  featureHistStream.close();
}

Eigen::Matrix<double, 6, 1>
computeNormalizedErrors(const Eigen::VectorXd &errors,
                        const Eigen::MatrixXd &covariance) {
  Eigen::Matrix<double, 6, 1> normalizedSquaredError;
  Eigen::Vector3d deltaP = errors.head<3>();
  Eigen::Vector3d alpha = errors.segment<3>(3);

  normalizedSquaredError[0] =
      deltaP.transpose() * covariance.topLeftCorner<3, 3>().inverse() * deltaP;
  normalizedSquaredError[1] =
      alpha.transpose() * covariance.block<3, 3>(3, 3).inverse() * alpha;

  Eigen::Matrix<double, 6, 1> deltaPose = errors.head<6>();
  Eigen::Matrix<double, 6, 1> tempPoseError =
      covariance.topLeftCorner<6, 6>().ldlt().solve(deltaPose);
  normalizedSquaredError[2] = deltaPose.transpose() * tempPoseError;

  Eigen::Vector3d deltaV = errors.segment<3>(6);
  Eigen::Vector3d deltaBg = errors.segment<3>(9);
  Eigen::Vector3d deltaBa = errors.segment<3>(12);
  normalizedSquaredError[3] =
      deltaV.transpose() * covariance.block<3, 3>(6, 6).inverse() * deltaV;
  normalizedSquaredError[4] =
      deltaBg.transpose() * covariance.block<3, 3>(9, 9).inverse() * deltaBg;
  normalizedSquaredError[5] =
      deltaBa.transpose() * covariance.block<3, 3>(12, 12).inverse() * deltaBa;
  return normalizedSquaredError;
}

void VioSimTestSystem::createSensorSystem(const TestSetting &testSetting) {
  initCameraNoiseParams(testSetting.visionParams.sigma_abs_position,
                        testSetting.visionParams.sigma_abs_orientation,
                        &refCameraNoiseParameters_);
  if (testSetting.simDataPath.empty()) {
    simul::CameraSystemCreator csc(testSetting.visionParams.cameraModelId,
                                   testSetting.visionParams.cameraOrientationId,
                                   testSetting.visionParams.projOptModelName,
                                   testSetting.visionParams.timeOffset,
                                   testSetting.visionParams.readoutTime);
    csc.createNominalCameraSystem(
          &refCameraSystem_, swift_vio::cameras::DistortionNameToTypeId(testSetting.visionParams.distortionType),
          testSetting.visionParams.extrinsicModelNames);
  } else {
    std::string cameraImuYaml = FLAGS_sim_cam_imu_yaml;
    refCameraSystem_ = loadCameraSystemYaml(cameraImuYaml);
    for (size_t camId = 0; camId < refCameraSystem_->numCameras(); ++camId) {
      refCameraSystem_->setProjectionOptMode(
          camId, testSetting.visionParams.projOptModelName);
      refCameraSystem_->setExtrinsicOptMode(
          camId, testSetting.visionParams.extrinsicModelNames[camId]);
      refCameraSystem_->setImageDelay(camId, testSetting.visionParams.timeOffset);
      refCameraSystem_->setReadoutTime(camId, testSetting.visionParams.readoutTime);
    }
  }

  refImuParameters_.model_type = testSetting.imuParams.imuModel;
  simul::initImuNoiseParams(testSetting.imuParams, &refImuParameters_);
}

void VioSimTestSystem::createEstimator(const TestSetting &testSetting) {
  simData_->navStateAtStart(&refNavState_);

  initialNavState_ = refNavState_;
  if (testSetting.imuParams.noisyInitialSpeed) {
    initialNavState_.v_WS =
        refNavState_.v_WS +
        vio::Sample::gaussian(1, 3).cwiseProduct(refNavState_.std_v_WS);
  }

  if (testSetting.visionParams.noisyInitialSensorParams) {
    initialCameraSystem_ = createNoisyCameraSystem(
        refCameraSystem_, refCameraNoiseParameters_,
          testSetting.visionParams.extrinsicModelNames);
  } else {
    initialCameraSystem_ = refCameraSystem_->deepCopy();
  }

  initialCameraNoiseParameters_ = refCameraNoiseParameters_;
  if (testSetting.visionParams.fixCameraInternalParams) {
    initialCameraNoiseParameters_.sigma_focal_length = 0;
    initialCameraNoiseParameters_.sigma_principal_point = 0;
    for (size_t i = 0u;
         i < initialCameraNoiseParameters_.sigma_distortion.size(); ++i) {
      initialCameraNoiseParameters_.sigma_distortion[i] = 0;
    }
    initialCameraNoiseParameters_.sigma_td = 0;
    initialCameraNoiseParameters_.sigma_tr = 0;
  }

  // IMU parameters to initialize the estimator.
  okvis::ImuParameters initialImuParameters = refImuParameters_;
  if (testSetting.imuParams.noisyInitialSensorParams && testSetting.imuParams.imuModel == "BG_BA_TG_TS_TA") {
    initialImuParameters.Tg0 =
        refImuParameters_.Tg0 +
        vio::Sample::gaussian(refImuParameters_.sigma_TGElement, 9);
    initialImuParameters.Ts0 =
        refImuParameters_.Ts0 +
        vio::Sample::gaussian(refImuParameters_.sigma_TSElement, 9);
    initialImuParameters.Ta0 =
        refImuParameters_.Ta0 +
        vio::Sample::gaussian(refImuParameters_.sigma_TAElement, 9);
  }

  if (testSetting.imuParams.noisyInitialGravityDirection) {
    Eigen::Vector3d refGravity = initialImuParameters.gravityDirection();
    Eigen::Vector3d noisyGravity = refGravity;
    initialImuParameters.setGravityDirection(noisyGravity);
  }

  if (testSetting.imuParams.fixImuIntrinsicParams) {
    initialImuParameters.sigma_TGElement = 0;
    initialImuParameters.sigma_TSElement = 0;
    initialImuParameters.sigma_TAElement = 0;
  }

  evaluationCallback_.reset(new swift_vio::VioEvaluationCallback());
  std::shared_ptr<okvis::ceres::Map> mapPtr(
      new okvis::ceres::Map(evaluationCallback_.get()));
  // std::shared_ptr<okvis::ceres::Map> mapPtr(new okvis::ceres::Map());

  estimator_ = swift_vio::createBackend(testSetting.estimatorParams.estimator_algorithm,
                                        testSetting.backendParams, mapPtr);

  okvis::Optimization optimOptions;
  optimOptions.useEpipolarConstraint = testSetting.estimatorParams.useEpipolarConstraint;
  optimOptions.cameraObservationModelId = testSetting.estimatorParams.cameraObservationModelId;
  optimOptions.computeOkvisNees = testSetting.estimatorParams.computeOkvisNees;
  optimOptions.numKeyframes = 5;
  optimOptions.numImuFrames = 3;
  optimOptions.useMahalanobisGating = FLAGS_sim_use_Mahalanobis;
  estimator_->setOptimizationOptions(optimOptions);

  swift_vio::PointLandmarkOptions plOptions;
  plOptions.minTrackLengthForSlam = FLAGS_min_track_length_for_Slam;
  plOptions.maxHibernationFrames = FLAGS_max_hibernation_frames;
  plOptions.maxInStateLandmarks = 80;
  plOptions.landmarkModelId = testSetting.estimatorParams.landmarkModelId;
  estimator_->setPointLandmarkOptions(plOptions);

  estimator_->addImu(initialImuParameters);
  estimator_->addCameraSystem(*initialCameraSystem_);
  for (size_t j = 0u; j < initialCameraSystem_->numCameras(); ++j) {
    estimator_->addCameraParameterStds(initialCameraNoiseParameters_);
  }
  estimatedCameraSystem_ = initialCameraSystem_->deepCopy();
}

void VioSimTestSystem::run(const simul::TestSetting &testSetting,
                           const std::string &outputPath) {
  swift_vio::StatAccumulator neesAccumulator;
  swift_vio::StatAccumulator rmseAccumulator;

  // number of features tracked in a frame.
  boost::accumulators::accumulator_set<
      double, boost::accumulators::features<boost::accumulators::tag::count,
                                            boost::accumulators::tag::density>>
      frameFeatureTally(boost::accumulators::tag::density::num_bins = 20,
                        boost::accumulators::tag::density::cache_size = 40);
  std::string featureHistFile = outputPath + "/FeatureHist.txt";

  okvis::timing::Timer filterTimer("estimator timer", true);

  std::string testIdentifier = testSetting.estimatorParams.estimatorLabel + "_" + testSetting.imuParams.trajLabel;
  LOG(INFO) << "Estimator algorithm: " << testSetting.estimatorParams.estimatorLabel << " trajectory "
            << testSetting.imuParams.trajLabel;
  std::string pathEstimatorTrajectory = outputPath + "/" + testIdentifier;
  std::string neesFile = pathEstimatorTrajectory + "_NEES.txt";
  std::string rmseFile = pathEstimatorTrajectory + "_RMSE.txt";
  std::string metadataFile = pathEstimatorTrajectory + "_metadata.txt";
  std::string headerLine;
  std::string rmseHeaderLine;
  std::ofstream metaStream;
  metaStream.open(metadataFile, std::ofstream::out);

  createSensorSystem(testSetting);

  if (testSetting.simDataPath.empty()) {
    simData_ = std::shared_ptr<SimDataInterface>(
        new CurveData(testSetting.imuParams.trajectoryId, refImuParameters_,
                      testSetting.visionParams.addImageNoise, testSetting.imuParams.addImuNoise));
  } else if (vio::endswith(testSetting.simDataPath, ".txt") || vio::endswith(testSetting.simDataPath, ".csv")) {
    std::string imuYaml = FLAGS_sim_imu_yaml;
    std::string landmarkCsv = FLAGS_sim_landmark_csv;
#ifdef HAVE_BSPLINES
    simData_ = std::shared_ptr<SimDataInterface>(
        new SimFromSplineData(testSetting.simDataPath, landmarkCsv, imuYaml, refImuParameters_,
                            testSetting.visionParams.addImageNoise,
                            testSetting.imuParams.addImuNoise));
    // refImuParameters has been updated by loading data from imuYaml.
    refImuParameters_ = simData_->imuParameters();
#endif
  } else {
    std::string imuYaml = FLAGS_sim_imu_yaml;
    simData_ = std::shared_ptr<SimDataInterface>(
        new SimFromRealData(testSetting.simDataPath, imuYaml, refImuParameters_,
                            testSetting.visionParams.addImageNoise,
                            testSetting.imuParams.addImuNoise));
    // refImuParameters has been updated by loading data from imuYaml.
    refImuParameters_ = simData_->imuParameters();
  }

  LOG(INFO) << "IMU rate " << refImuParameters_.rate << " sigma_g_c " << refImuParameters_.sigma_g_c
            << " sigma_gw_c " << refImuParameters_.sigma_gw_c << " sigma_a_c "
            << refImuParameters_.sigma_a_c << " sigma_aw_c " << refImuParameters_.sigma_aw_c <<
               "\ngravity in world frame " << refImuParameters_.g * refImuParameters_.gravityDirection().transpose();

  simData_->initializeLandmarkGrid(testSetting.visionParams.gridType,
                                   testSetting.visionParams.landmarkRadius, 1.5,
                                   refCameraSystem_.get());

  std::string pointFile = outputPath + "/" + testSetting.imuParams.trajLabel + "_Points.txt";
  simData_->saveLandmarkGrid(pointFile);

  std::string imuSampleFile = outputPath + "/" + testSetting.imuParams.trajLabel + "_IMU.txt";
  simData_->resetImuBiases(refImuParameters_, testSetting.imuParams, imuSampleFile);

  std::string truthFile = outputPath + "/" + testSetting.imuParams.trajLabel + ".txt";
  simData_->saveRefMotion(truthFile);

  std::string cameraFile = outputPath + "/cameraSystem.txt";
  saveCameraParameters(refCameraSystem_, cameraFile);

  for (int run = 0; run < testSetting.estimatorParams.numRuns; ++run) {
//    bool verbose = neesAccumulator.succeededRuns() == 0;
    filterTimer.start();

    srand((unsigned int)time(0)); // comment out to make tests deterministic.

    LOG(INFO) << "Run " << run << " " << testIdentifier << " "
              << testSetting.toString();

    std::stringstream ss;
    ss << run;
    std::string outputFile = pathEstimatorTrajectory + "_" + ss.str() + ".txt";

    SimFrontendOptions frontendOptions(60, FLAGS_max_match_keyframes);
    frontendOptions.useTrueLandmarkPosition_ =
        testSetting.visionParams.useTrueLandmarkPosition;
    frontend_.reset(new SimulationFrontend(
        simData_->homogeneousPoints(), simData_->landmarkIds(),
        refCameraSystem_->numCameras(), frontendOptions));

    createEstimator(testSetting);

    std::ofstream debugStream;
    debugStream.open(outputFile, std::ofstream::out);
    headerLine = estimator_->headerLine();
    rmseHeaderLine = estimator_->rmseHeaderLine();

    std::vector<std::string> perturbationLabels = estimator_->perturbationLabels();

    debugStream << headerLine << std::endl;

    bool hasStarted = false;
    int frameCount = 0;     // number of frames used in estimator
    int trackedFeatures = 0; // feature tracks observed in a frame
    bool runSuccessful = true;

    simData_->resetImuBiases(refImuParameters_, testSetting.imuParams, "");
    simData_->rewind();

    int expectedNumFrames = simData_->expectedNumNFrames();
    neesAccumulator.refreshBuffer(expectedNumFrames);
    rmseAccumulator.refreshBuffer(expectedNumFrames);
#ifndef DEBUG_EXCEPTION
    try {
#endif
      do {
        okvis::Time refNFrameTime = simData_->currentTime();
        okvis::kinematics::Transformation T_WS_ref = simData_->currentPose();
        Eigen::Vector3d v_WS_ref = simData_->currentVelocity();
        okvis::ImuParameters refImuParams = simData_->referenceImuParameters();

        okvis::ImuMeasurementDeque imuSegment =
            simData_->imuMeasurementsSinceLastNFrame();

        // assemble a multi-frame
        std::shared_ptr<okvis::MultiFrame> mf(new okvis::MultiFrame);
        uint64_t id = okvis::IdProvider::instance().newId();
        mf->setId(id);
        okvis::Time frameStamp = refNFrameTime - okvis::Duration(testSetting.visionParams.timeOffset);
        mf->setTimestamp(frameStamp);
        estimator_->getEstimatedCameraSystem(estimatedCameraSystem_);
        mf->resetCameraSystemAndFrames(*estimatedCameraSystem_);
        for (size_t j = 0u; j < estimatedCameraSystem_->numCameras(); ++j) {
          mf->setTimestamp(j, frameStamp);
        }

        VLOG(1) << "Processing frame " << id << " of index " << frameCount;

        bool asKeyframe = false;
        if (!hasStarted) {
          hasStarted = true;
          estimator_->setInitialNavState(initialNavState_);
          estimator_->setInitializationStatus(okvis::EstimatorBase::InitializationStatus::RunningNonlinEst);
          asKeyframe = true;
          estimator_->addStates(mf, imuSegment, asKeyframe);
        } else {
          asKeyframe = false;
          estimator_->addStates(mf, imuSegment, asKeyframe);
        }
        ++frameCount;
        if (FLAGS_all_keyframe) {
          asKeyframe = true;
        }

        // add landmark observations
        trackedFeatures = 0;
        if (testSetting.visionParams.useImageObservs) {
          std::vector<std::unordered_map<size_t, size_t>> keypointIndices;
          simData_->addFeaturesToNFrame(refCameraSystem_, mf, &keypointIndices);
          trackedFeatures = frontend_->dataAssociationAndInitialization(
              *estimator_, keypointIndices, mf, &asKeyframe);
          estimator_->setKeyframe(mf->id(), asKeyframe);
        }

        frameFeatureTally(trackedFeatures);

        size_t maxIterations = 10u;
        size_t numThreads = 2u;
        estimator_->optimize(maxIterations, numThreads, false);

        okvis::MapPointVector removedLandmarks;
        estimator_->applyMarginalizationStrategy(removedLandmarks);
        estimator_->printStatesAndStdevs(debugStream);
        debugStream << std::endl;

        Eigen::MatrixXd covariance;
        estimator_->computeCovariance(&covariance);
        Eigen::VectorXd errors;
        estimator_->computeErrors(T_WS_ref, v_WS_ref, refImuParams, refCameraSystem_,
                                  &errors);
        Eigen::VectorXd squaredError = errors.cwiseAbs2();
        Eigen::VectorXd normalizedSquaredError =
            computeNormalizedErrors(errors, covariance);

        if (errors.head<3>().lpNorm<Eigen::Infinity>() > FLAGS_max_position_Rmse) {
          runSuccessful = false;
        }

        neesAccumulator.push_back(refNFrameTime, normalizedSquaredError);
        rmseAccumulator.push_back(refNFrameTime, squaredError);
      } while (simData_->nextNFrame());

      Eigen::VectorXd desiredStdevs;
      estimator_->getDesiredStdevs(&desiredStdevs);
      checkMseCallback_(rmseAccumulator.lastValue(), desiredStdevs, perturbationLabels);
      checkNeesCallback_(neesAccumulator.lastValue());

      if (runSuccessful) {
        neesAccumulator.accumulate();
        rmseAccumulator.accumulate();
      }

      std::stringstream messageStream;
      messageStream << "Run " << run << " finishes with #processed frames " << frameCount
                    << " #tracked features in last frame " << trackedFeatures
                    << " #keyframes " << frontend_->numKeyframes() << ". Successful? " << runSuccessful;
      LOG(INFO) << messageStream.str();
      metaStream << messageStream.str() << std::endl;

      // output track length distribution
      std::string trackStatFile =
          pathEstimatorTrajectory + "_trackstat_" + ss.str() + ".txt";
      std::ofstream trackStatStream(trackStatFile, std::ios_base::out);
      estimator_->printTrackLengthHistogram(trackStatStream);
      trackStatStream.close();
#ifndef DEBUG_EXCEPTION
    } catch (std::exception &e) {
      std::stringstream messageStream;
      messageStream << "Run " << run << " aborts with #processed frames "
                    << frameCount << " #tracked features in last frame "
                    << trackedFeatures << " #keyframes "
                    << frontend_->numKeyframes() << " and error: " << e.what();
      LOG(INFO) << messageStream.str();
      metaStream << messageStream.str() << std::endl;
      if (debugStream.is_open()) {
        debugStream.close();
      }
    }
#endif
    double elapsedTime = filterTimer.stop();
    std::stringstream sstream;
    sstream << "Run " << run << " used " << elapsedTime << " seconds.";
    LOG(INFO) << sstream.str();
    metaStream << sstream.str() << std::endl;
  }  // next run

  HistogramType hist = boost::accumulators::density(frameFeatureTally);
  outputFeatureHistogram(featureHistFile, hist);

  int numSucceededRuns = neesAccumulator.succeededRuns();
  std::stringstream message;
  message << "#successful runs " << numSucceededRuns << " out of "
          << testSetting.estimatorParams.numRuns << " runs.";

  std::string neesHeaderLine =
      "%state timestamp, NEES of p_WS, \\alpha_WS, T_WS, v_WS, b_g, b_a";
  neesAccumulator.computeMean();
  neesAccumulator.dump(neesFile, neesHeaderLine);

  rmseAccumulator.computeRootMean();
  rmseAccumulator.dump(rmseFile, rmseHeaderLine);

  LOG(INFO) << message.str();
  metaStream << message.str() << std::endl;
  metaStream.close();
}


void VioSimTestSystem::checkTriangulation(int landmarkModelId) {
  std::shared_ptr<
      okvis::ceres::LocalParamizationAdditionalInterfaces>
      landmarkParameterizationPtr =
          swift_vio::createLandmarkLocalParameterization(
              landmarkModelId);

  okvis::PointMap landmarkMap;
  estimator_->getLandmarks(landmarkMap);

  std::shared_ptr<swift_vio::HybridFilter> filter =
      std::static_pointer_cast<swift_vio::HybridFilter>(estimator_);

  std::random_device rd;  //Will be used to obtain a seed for the random number engine
  std::mt19937 gen(rd()); //Standard mersenne_twister_engine seeded with rd()
  std::uniform_real_distribution<> dis(0.0, 1.0);

  for (auto iter = landmarkMap.begin(); iter != landmarkMap.end(); ++iter) {
    if (dis(gen) < 0.9) {
      continue;
    }
    std::shared_ptr<swift_vio::PointSharedData> pointDataPtr(
        new swift_vio::PointSharedData());
    std::vector<Eigen::Vector2d,
                Eigen::aligned_allocator<Eigen::Vector2d>>
        obsInPixel;
    std::vector<double> imageNoiseStd2List; // std noise in pixels

    const okvis::MapPoint &mp = iter->second;
    swift_vio::PointLandmark pointLandmark(
        mp.id, landmarkModelId,
        landmarkParameterizationPtr.get());
    std::vector<uint64_t> selectedObservations;
    selectedObservations.reserve(mp.observations.size());
    for (auto obs : mp.observations) {
      selectedObservations.emplace_back(obs.first.frameId);
    }
    swift_vio::TriangulationStatus status = filter->triangulateMapPoint(
        mp, obsInPixel, pointLandmark, imageNoiseStd2List,
        pointDataPtr.get(), &selectedObservations, false);
    Eigen::Vector4d hpW = simData_->landmarkInWorld(mp.id);
    if (!status.triangulationOk) {
      LOG(WARNING) << "Failed triangulation for ref " << hpW.transpose();
      continue;
    }
    // compare with the reference position
    Eigen::Vector4d hpEst = pointLandmark.estimate();
    Eigen::Vector4d hpWEst;
    if (landmarkModelId == swift_vio::InverseDepthParameterization::kModelId) {
      // anchor id is the last frame and last camera
      const std::vector<swift_vio::AnchorFrameIdentifier>& anchorIds = pointDataPtr->anchorIds();
      uint64_t anchorFrameId = anchorIds[0].frameId_;
      size_t anchorCameraId = anchorIds[0].cameraIndex_;
      okvis::kinematics::Transformation T_WBa;
      estimator_->get_T_WS(anchorFrameId, T_WBa);
      okvis::kinematics::Transformation T_BCa = *(refCameraSystem_->T_SC(anchorCameraId));
      hpEst /= hpEst[3];
      hpWEst = T_WBa * T_BCa * hpEst;
    } else {
      hpWEst = hpEst;
    }
    if ((hpWEst - hpW).lpNorm<Eigen::Infinity>() > 5e-4) {
      LOG(WARNING) << "Poor triangulation: ref " << hpW.transpose()
                   << " est " << hpWEst.transpose() << " diff " << (hpW - hpWEst).transpose();
    }
  }
}

void VioSimTestSystem::checkMeasurementJacobian(int landmarkModelId) {
  std::shared_ptr<
      okvis::ceres::LocalParamizationAdditionalInterfaces>
      landmarkParameterizationPtr =
          swift_vio::createLandmarkLocalParameterization(
              landmarkModelId);

  okvis::PointMap landmarkMap;
  estimator_->getLandmarks(landmarkMap);

  std::shared_ptr<swift_vio::HybridFilter> filter =
      std::static_pointer_cast<swift_vio::HybridFilter>(estimator_);

  std::random_device rd;  //Will be used to obtain a seed for the random number engine
  std::mt19937 gen(rd()); //Standard mersenne_twister_engine seeded with rd()
  std::uniform_real_distribution<> dis(0.0, 1.0);
  int checkedLmks = 0;
  for (auto iter = landmarkMap.begin(); iter != landmarkMap.end(); ++iter) {
    if (dis(gen) < 0.9) {
      continue;
    }

    std::shared_ptr<swift_vio::PointSharedData> pointDataPtr(
        new swift_vio::PointSharedData());
    std::vector<Eigen::Vector2d,
                Eigen::aligned_allocator<Eigen::Vector2d>>
        obsInPixel;
    std::vector<double> imageNoiseStd2List; // std noise in pixels

    const okvis::MapPoint &mp = iter->second;
    swift_vio::PointLandmark pointLandmark(
        mp.id, landmarkModelId,
        landmarkParameterizationPtr.get());
    std::vector<uint64_t> selectedObservations;
    selectedObservations.reserve(mp.observations.size());
    for (auto obs : mp.observations) {
      selectedObservations.emplace_back(obs.first.frameId);
    }

    auto status = filter->triangulateMapPoint(
        mp, obsInPixel, pointLandmark, imageNoiseStd2List,
        pointDataPtr.get(), &selectedObservations, false);

    if (!status.triangulationOk) {
      continue;
    }

    pointDataPtr->removeExtraObservations(selectedObservations, &imageNoiseStd2List);

    pointDataPtr->computePoseAndVelocityForJacobians();

    int stateMapSize = estimator_->statesMapSize();
    int featureVariableDim =
        filter->minimalDimOfAllCameraParams() +
        filter->kClonedStateMinimalDimen * stateMapSize;

    Eigen::Matrix<double, 2, Eigen::Dynamic> J_x(2, featureVariableDim);
    Eigen::Matrix<double, 2, 3> J_pfi;
    Eigen::Vector2d residual;
    size_t observationIndex = std::rand() % 2;
    bool result = filter->measurementJacobian(
          pointLandmark, obsInPixel[observationIndex], observationIndex,
          pointDataPtr, &J_x, &J_pfi, &residual);

    Eigen::Matrix<double, -1, Eigen::Dynamic> J_x_auto(2, featureVariableDim);
    Eigen::Matrix<double, -1, 3> J_pfi_auto(2, 3);
    Eigen::VectorXd residualAuto(2, 1);
    swift_vio::MeasurementJacobianStatus jacStatus = filter->measurementJacobianAutoDiff(
          pointLandmark, obsInPixel[observationIndex], observationIndex,
          pointDataPtr, &J_x_auto, &J_pfi_auto, &residualAuto);
    bool resultRef = jacStatus == swift_vio::MeasurementJacobianStatus::Successful;
    if (result != resultRef) {
      LOG(WARNING) << "Different measurement Jacobian results.";
    }
//    const auto& anchorIds = pointDataPtr->anchorIds();
//    if (anchorIds.size()) {
//      LOG(INFO) << "Camera index: target " << pointDataPtr->cameraIndex(observationIndex)
//                << " host " << anchorIds[0].cameraIndex_;
//    }

    ARE_MATRICES_CLOSE_IN_VALUE(residualAuto, residual, 1e-6);

    ARE_MATRICES_CLOSE_IN_VALUE(J_pfi_auto, J_pfi, 1e-6);

    ARE_MATRICES_CLOSE_IN_VALUE(J_x_auto, J_x, 1e-6);
    ++checkedLmks;
  }

  if (checkedLmks == 0)
    LOG(WARNING) << "No landmarks are checked for computing Jacobians!";
}

void VioSimTestSystem::runNoiseFree(const simul::TestSetting &testSetting,
                                    const std::string &outputPath) {
    okvis::timing::Timer filterTimer("estimator timer", true);

    std::string testIdentifier = testSetting.estimatorParams.estimatorLabel + "_" + testSetting.imuParams.trajLabel;
    LOG(INFO) << "Estimator algorithm: " << testSetting.estimatorParams.estimatorLabel << " trajectory "
              << testSetting.imuParams.trajLabel;
    std::string pathEstimatorTrajectory = outputPath + "/" + testIdentifier;
    std::string headerLine;

    createSensorSystem(testSetting);

    simData_ = std::shared_ptr<SimDataInterface>(
        new CurveData(testSetting.imuParams.trajectoryId, refImuParameters_,
                      testSetting.visionParams.addImageNoise, testSetting.imuParams.addImuNoise));

    LOG(INFO) << "IMU rate " << refImuParameters_.rate << " sigma_g_c " << refImuParameters_.sigma_g_c
              << " sigma_gw_c " << refImuParameters_.sigma_gw_c << " sigma_a_c "
              << refImuParameters_.sigma_a_c << " sigma_aw_c " << refImuParameters_.sigma_aw_c <<
                 "\ngravity in world frame " << refImuParameters_.gravity().transpose();

    simData_->initializeLandmarkGrid(testSetting.visionParams.gridType,
                                     testSetting.visionParams.landmarkRadius, 1.5,
                                     refCameraSystem_.get());

    std::string pointFile = outputPath + "/" + testSetting.imuParams.trajLabel + "_Points.txt";
    simData_->saveLandmarkGrid(pointFile);

    std::string imuSampleFile = outputPath + "/" + testSetting.imuParams.trajLabel + "_IMU.txt";
    simData_->resetImuBiases(refImuParameters_, testSetting.imuParams, imuSampleFile);

    std::string truthFile = outputPath + "/" + testSetting.imuParams.trajLabel + ".txt";
    simData_->saveRefMotion(truthFile);

    std::string cameraFile = outputPath + "/cameraSystem.txt";
    saveCameraParameters(refCameraSystem_, cameraFile);

    for (int run = 0; run < testSetting.estimatorParams.numRuns; ++run) {
      filterTimer.start();

      srand((unsigned int)time(0)); // comment out to make tests deterministic.

      LOG(INFO) << "Run " << run << " " << testIdentifier << " "
                << testSetting.toString();

      std::stringstream ss;
      ss << run;
      std::string outputFile = pathEstimatorTrajectory + "_" + ss.str() + ".txt";

      SimFrontendOptions frontendOptions(60, FLAGS_max_match_keyframes);
      frontendOptions.useTrueLandmarkPosition_ =
          testSetting.visionParams.useTrueLandmarkPosition;
      frontend_.reset(new SimulationFrontend(
          simData_->homogeneousPoints(), simData_->landmarkIds(),
          refCameraSystem_->numCameras(), frontendOptions));

      createEstimator(testSetting);

      std::ofstream debugStream;
      debugStream.open(outputFile, std::ofstream::out);
      headerLine = estimator_->headerLine();

      std::vector<std::string> perturbationLabels = estimator_->perturbationLabels();
      debugStream << headerLine << std::endl;

      bool hasStarted = false;
      int frameCount = 0;     // number of frames used in estimator
      int trackedFeatures = 0; // feature tracks observed in a frame
      bool runSuccessful = true;

      simData_->resetImuBiases(refImuParameters_, testSetting.imuParams, "");
      simData_->rewind();

  #ifndef DEBUG_EXCEPTION
      try {
  #endif
        do {
          okvis::Time refNFrameTime = simData_->currentTime();
          okvis::kinematics::Transformation T_WS_ref = simData_->currentPose();
          Eigen::Vector3d v_WS_ref = simData_->currentVelocity();
          okvis::ImuParameters refImuParams = simData_->referenceImuParameters();

          okvis::ImuMeasurementDeque imuSegment =
              simData_->imuMeasurementsSinceLastNFrame();

          // assemble a multi-frame
          std::shared_ptr<okvis::MultiFrame> mf(new okvis::MultiFrame);
          uint64_t id = okvis::IdProvider::instance().newId();
          mf->setId(id);
          okvis::Time frameStamp = refNFrameTime - okvis::Duration(testSetting.visionParams.timeOffset);
          mf->setTimestamp(frameStamp);
          estimator_->getEstimatedCameraSystem(estimatedCameraSystem_);
          mf->resetCameraSystemAndFrames(*estimatedCameraSystem_);
          for (size_t j = 0u; j < estimatedCameraSystem_->numCameras(); ++j) {
            mf->setTimestamp(j, frameStamp);
          }

          VLOG(1) << "Processing frame " << id << " of index " << frameCount;

          bool asKeyframe = false;
          if (!hasStarted) {
            hasStarted = true;
            estimator_->setInitialNavState(initialNavState_);
            estimator_->setInitializationStatus(okvis::EstimatorBase::InitializationStatus::RunningNonlinEst);
            asKeyframe = true;
            estimator_->addStates(mf, imuSegment, asKeyframe);
          } else {
            asKeyframe = false;
            estimator_->addStates(mf, imuSegment, asKeyframe);
          }

          {  // set pose and velocity and biases to true values.
            uint64_t latestPoseId = estimator_->currentFrameId();
            estimator_->set_T_WS(latestPoseId, T_WS_ref);
            Eigen::Matrix<double, 9, 1> speedAndBias;
            speedAndBias.head<3>() = v_WS_ref;
            speedAndBias.segment<3>(3) = refImuParams.g0;
            speedAndBias.tail<3>() = refImuParams.a0;
            estimator_->setSpeedAndBias(latestPoseId, 0u, speedAndBias);
            Eigen::Matrix<double, 6, 1> posVel;
            bool ditherPosVelLin = false;
            if (ditherPosVelLin) {
              posVel << T_WS_ref.r() + Eigen::Vector3d::Random() * 0.1,
                  speedAndBias.head<3>() + Eigen::Vector3d::Random() * 0.1;
            } else {
              posVel << T_WS_ref.r(), speedAndBias.head<3>();
            }
            estimator_->setPositionVelocityLin(latestPoseId, posVel);
          }

          ++frameCount;
          if (FLAGS_all_keyframe) {
            asKeyframe = true;
          }

          // add landmark observations
          trackedFeatures = 0;
          if (testSetting.visionParams.useImageObservs) {
            std::vector<std::unordered_map<size_t, size_t>> keypointIndices;
            simData_->addFeaturesToNFrame(refCameraSystem_, mf,
                                          &keypointIndices);

            trackedFeatures = frontend_->dataAssociationAndInitialization(
                *estimator_, keypointIndices, mf, &asKeyframe);
            estimator_->setKeyframe(mf->id(), asKeyframe);

            if (frameCount > 3) {
              if (testSetting.checkTriangulation) {
                checkTriangulation(testSetting.estimatorParams.landmarkModelId);
              }
              if (testSetting.checkMeasurementJacobian) {
                checkMeasurementJacobian(testSetting.estimatorParams.landmarkModelId);
              }
            }
          }

//          size_t maxIterations = 10u;
//          size_t numThreads = 2u;
//          estimator_->optimize(maxIterations, numThreads, false);

//          okvis::MapPointVector removedLandmarks;
//          estimator_->applyMarginalizationStrategy(removedLandmarks);
          estimator_->printStatesAndStdevs(debugStream);
          debugStream << std::endl;

          Eigen::MatrixXd covariance;
          estimator_->computeCovariance(&covariance);
          Eigen::VectorXd errors;
          estimator_->computeErrors(T_WS_ref, v_WS_ref, refImuParams, refCameraSystem_,
                                    &errors);
          Eigen::VectorXd squaredError = errors.cwiseAbs2();
          Eigen::VectorXd normalizedSquaredError =
              computeNormalizedErrors(errors, covariance);

          if (errors.head<3>().lpNorm<Eigen::Infinity>() > FLAGS_max_position_Rmse) {
            runSuccessful = false;
          }

          if (frameCount > 15) {
             break;
          }
        } while (simData_->nextNFrame());

        Eigen::VectorXd desiredStdevs;
        estimator_->getDesiredStdevs(&desiredStdevs);

        std::stringstream messageStream;
        messageStream << "Run " << run << " finishes with #processed frames " << frameCount
                      << " #tracked features in last frame " << trackedFeatures
                      << " #keyframes " << frontend_->numKeyframes() << ". Successful? " << runSuccessful;
        LOG(INFO) << messageStream.str();

        // output track length distribution
        std::string trackStatFile =
            pathEstimatorTrajectory + "_trackstat_" + ss.str() + ".txt";
        std::ofstream trackStatStream(trackStatFile, std::ios_base::out);
        estimator_->printTrackLengthHistogram(trackStatStream);
        trackStatStream.close();
  #ifndef DEBUG_EXCEPTION
      } catch (std::exception &e) {
        std::stringstream messageStream;
        messageStream << "Run " << run << " aborts with #processed frames "
                      << frameCount << " #tracked features in last frame "
                      << trackedFeatures << " #keyframes "
                      << frontend_->numKeyframes() << " and error: " << e.what();
        LOG(INFO) << messageStream.str();
        if (debugStream.is_open()) {
          debugStream.close();
        }
      }
  #endif
      double elapsedTime = filterTimer.stop();
      std::stringstream sstream;
      sstream << "Run " << run << " used " << elapsedTime << " seconds.";
      LOG(INFO) << sstream.str();
    }  // next run
}
} // namespace simul
