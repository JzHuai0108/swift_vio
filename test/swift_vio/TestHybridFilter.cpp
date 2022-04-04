#include <gtest/gtest.h>

#include <simul/VioSimTestSystem.hpp>
#include <simul/gflags.hpp>
#include <swift_vio/ceres/RsReprojectionError.hpp>
#include <swift_vio/ceres/RsReprojectionErrorAidp.hpp>

DECLARE_string(log_dir); // FLAGS_log_dir can be passed in commandline as
                         // --log_dir=/some/log/dir

namespace {
void checkMSE(const Eigen::VectorXd &mse, const Eigen::VectorXd &desiredStdevs,
              const std::vector<std::string> &dimensionLabels) {
  for (int i = 0; i < mse.size(); ++i) {
    EXPECT_LT(mse[i], std::pow(desiredStdevs[i], 2))
        << dimensionLabels[i] + " MSE";
  }
}

void checkNEES(const Eigen::Matrix<double, 6, 1> &nees) {
  EXPECT_LT(nees[0], 8) << "Position NEES";
  EXPECT_LT(nees[1], 5) << "Orientation NEES";
  EXPECT_LT(nees[2], 10) << "Pose NEES";
}
} // namespace

void testEstimator(const std::vector<std::string> &extrinsicRepNames) {
  int cameraObservationModelId = 0;
  int landmarkModelId = FLAGS_sim_landmark_model;
  double landmarkRadius = 5;
  okvis::VioParameters vioparameters;
  vioparameters.imu.model_name = "BG_BA_MG_TS_MA";
  //  std::vector<std::string> extrinsicRepNames = {"P_BC_Q_BC", "P_BC_Q_BC"};

  // parameters for generating simulation data.
  okvis::ImuNoiseParameters simImuNoiseParams;
  simul::initImuNoiseParams(vioparameters.imu.model_name, FLAGS_sim_sigma_g_c,
                            FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_gw_c,
                            FLAGS_sim_sigma_aw_c, &simImuNoiseParams);

  okvis::CameraNoiseParameters simCamNoiseParams;
  simul::initCameraNoiseParams(2e-2, 1e-2, &simCamNoiseParams);

  simul::SimImuParameters imuParams(FLAGS_sim_trajectory_label, true,
                                    FLAGS_sim_imu_noise_factor,
                                    FLAGS_sim_imu_bias_noise_factor);

  simul::SimVisionParameters visionParams(
      true, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY",
      extrinsicRepNames, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, simul::LandmarkGridType::FourWalls,
      landmarkRadius);

  simul::TestSetting testSetting(imuParams, visionParams, FLAGS_sim_sigma_speed,
                                 simImuNoiseParams, simCamNoiseParams,
                                 "SlidingWindowFilterMono", FLAGS_num_runs,
                                 FLAGS_sim_data_path);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm =
      swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
  estimatorOptions.cameraObservationModelId = cameraObservationModelId;
  estimatorOptions.computeOkvisNees = false;
  estimatorOptions.numKeyframes = 5;
  estimatorOptions.numImuFrames = 3;
  estimatorOptions.useMahalanobisGating = FLAGS_sim_use_Mahalanobis;

  swift_vio::PointLandmarkOptions plOptions;
  plOptions.minTrackLengthForSlam = FLAGS_min_track_length_for_Slam;
  plOptions.maxHibernationFrames = FLAGS_max_hibernation_frames;
  plOptions.maxInStateLandmarks = 80;
  plOptions.landmarkModelId = landmarkModelId;

  vioparameters.optimization = estimatorOptions;
  vioparameters.pointLandmarkOptions = plOptions;

  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.run(testSetting, &vioparameters, FLAGS_log_dir);
}

void testMeasurementJacobian(int cameraObservationModelId, int landmarkModelId,
                             bool checkTriangulation, bool checkJacobian) {
  double landmarkRadius = 5;
  okvis::VioParameters vioparameters;
  vioparameters.imu.model_name = "BG_BA_MG_TS_MA";
  std::vector<std::string> extrinsicRepNames = {"P_BC_Q_BC", "P_BC_Q_BC"};

  // parameters for generating simulation data.
  okvis::ImuNoiseParameters simImuNoiseParams;
  simul::initImuNoiseParams(vioparameters.imu.model_name, FLAGS_sim_sigma_g_c,
                            FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_gw_c,
                            FLAGS_sim_sigma_aw_c, &simImuNoiseParams);

  okvis::CameraNoiseParameters simCamNoiseParams;
  simul::initCameraNoiseParams(0.0, 0.0, &simCamNoiseParams);

  simul::SimImuParameters imuParams(FLAGS_sim_trajectory_label, false,
                                    FLAGS_sim_imu_noise_factor,
                                    FLAGS_sim_imu_bias_noise_factor);

  simul::SimVisionParameters visionParams(
      false, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY",
      extrinsicRepNames, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, simul::LandmarkGridType::FourWalls,
      landmarkRadius);

  simul::TestSetting testSetting(imuParams, visionParams, FLAGS_sim_sigma_speed,
                                 simImuNoiseParams, simCamNoiseParams,
                                 "SlidingWindowFilterMono", 1, "",
                                 checkTriangulation, checkJacobian);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm =
      swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
  estimatorOptions.cameraObservationModelId = cameraObservationModelId;
  estimatorOptions.computeOkvisNees = false;
  estimatorOptions.numKeyframes = 5;
  estimatorOptions.numImuFrames = 3;
  estimatorOptions.useMahalanobisGating = FLAGS_sim_use_Mahalanobis;

  swift_vio::PointLandmarkOptions plOptions;
  plOptions.minTrackLengthForSlam = FLAGS_min_track_length_for_Slam;
  plOptions.maxHibernationFrames = FLAGS_max_hibernation_frames;
  plOptions.maxInStateLandmarks = 80;
  plOptions.landmarkModelId = landmarkModelId;

  vioparameters.optimization = estimatorOptions;
  vioparameters.pointLandmarkOptions = plOptions;

  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.runNoiseFree(testSetting, &vioparameters, FLAGS_log_dir);
}

TEST(SlidingWindowFilterMono, TrajectoryLabel) { testEstimator({"P_BC_Q_BC"}); }

TEST(SlidingWindowFilter, TrajectoryLabel) {
  testEstimator({"P_BC_Q_BC", "P_BC_Q_BC"});
}

TEST(SlidingWindowFilter, triangulateMapPointAIDP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorAidpBase::kModelId;
  testMeasurementJacobian(cameraObservationModelId, 1, true, false);
}

TEST(SlidingWindowFilter, triangulateMapPointHPP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorBase::kModelId;
  testMeasurementJacobian(cameraObservationModelId, 0, true, false);
}

TEST(SlidingWindowFilter, measurementJacobianAIDP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorAidpBase::kModelId;
  testMeasurementJacobian(cameraObservationModelId, 1, false, true);
}

TEST(SlidingWindowFilter, measurementJacobianHPP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorBase::kModelId;
  testMeasurementJacobian(cameraObservationModelId, 0, false, true);
}
