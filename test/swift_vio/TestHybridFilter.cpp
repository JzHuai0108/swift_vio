#include <gtest/gtest.h>

#include <simul/gflags.hpp>
#include <simul/VioSimTestSystem.hpp>
#include <swift_vio/ceres/RsReprojectionError.hpp>
#include <swift_vio/ceres/RsReprojectionErrorAidp.hpp>

DECLARE_string(log_dir); // FLAGS_log_dir can be passed in commandline as --log_dir=/some/log/dir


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
}  // namespace

// If both addImuNoise and addImageNoise are false, the results in different
// runs by an estimator are almost identical.
TEST(SlidingWindowFilterMono, TrajectoryLabel) {
  int cameraObservationModelId = 0;
  int landmarkModelId = FLAGS_sim_landmark_model;
  double landmarkRadius = 5;
  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, true, FLAGS_noisy_initial_speed,
      FLAGS_noisy_initial_sensor_params, FLAGS_fix_Imu_intrinsic_params,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA_MG_TS_MA");
  simul::SimVisionParameters visionParams(
      true, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", {"P_BC_Q_BC"},
      FLAGS_fix_camera_internal_params, 2e-2, 1e-2, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, FLAGS_noisy_initial_sensor_params,
      simul::LandmarkGridType::FourWalls, landmarkRadius);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm = swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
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

  simul::TestSetting testSetting(imuParams, visionParams,
                                 estimatorOptions, plOptions, "SlidingWindowFilterMono",
                                 FLAGS_num_runs, FLAGS_sim_data_path);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.run(testSetting, FLAGS_log_dir);
}

TEST(SlidingWindowFilter, TrajectoryLabel) {
  int cameraObservationModelId = 0;
  int landmarkModelId = FLAGS_sim_landmark_model;
  double landmarkRadius = 5;
  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, true, FLAGS_noisy_initial_speed,
      FLAGS_noisy_initial_sensor_params, FLAGS_fix_Imu_intrinsic_params,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA_MG_TS_MA");
  simul::SimVisionParameters visionParams(
      true, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", {"P_BC_Q_BC", "P_BC_Q_BC"},
      FLAGS_fix_camera_internal_params, 2e-2, 1e-2, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, FLAGS_noisy_initial_sensor_params,
      simul::LandmarkGridType::FourWalls, landmarkRadius);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm = swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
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

  simul::TestSetting testSetting(imuParams, visionParams,
                                 estimatorOptions, plOptions, "SlidingWindowFilter",
                                 FLAGS_num_runs, FLAGS_sim_data_path);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.run(testSetting, FLAGS_log_dir);
}

TEST(SlidingWindowFilter, triangulateMapPointAIDP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorAidpBase::kModelId;
  int landmarkModelId = 1;
  double landmarkRadius = 5;
  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, false, false,
      false, true,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA_MG_TS_MA");
  simul::SimVisionParameters visionParams(
      false, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", {"P_BC_Q_BC", "P_BC_Q_BC"},
      true, 0.0, 0.0, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, false,
      simul::LandmarkGridType::FourWalls, landmarkRadius);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm = swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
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

  simul::TestSetting testSetting(imuParams, visionParams, estimatorOptions, plOptions,
                                 "SlidingWindowFilter", 1, "", true, false);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.runNoiseFree(testSetting, FLAGS_log_dir);
}

TEST(SlidingWindowFilter, triangulateMapPointHPP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorAidpBase::kModelId;
  int landmarkModelId = 0;
  double landmarkRadius = 5;
  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, false, false,
      false, true,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA_MG_TS_MA");
  simul::SimVisionParameters visionParams(
      false, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", {"P_BC_Q_BC", "P_BC_Q_BC"},
      true, 0.0, 0.0, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, false,
      simul::LandmarkGridType::FourWalls, landmarkRadius);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm = swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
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

  simul::TestSetting testSetting(imuParams, visionParams,
                                 estimatorOptions, plOptions,
                                 "SlidingWindowFilter", 1, "", true, false);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.runNoiseFree(testSetting, FLAGS_log_dir);
}

TEST(SlidingWindowFilter, measurementJacobianAIDP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorAidpBase::kModelId;
  int landmarkModelId = 1;
  double landmarkRadius = 5;
  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, false, false,
      false, true,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA_MG_TS_MA");
  simul::SimVisionParameters visionParams(
      false, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", {"P_BC_Q_BC", "P_BC_Q_BC"},
      true, 0.0, 0.0, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, false,
      simul::LandmarkGridType::FourWalls, landmarkRadius);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm = swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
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

  simul::TestSetting testSetting(imuParams, visionParams,
                                 estimatorOptions, plOptions,
                                 "SlidingWindowFilter", 1, "", false, true);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.runNoiseFree(testSetting, FLAGS_log_dir);
}

TEST(SlidingWindowFilter, measurementJacobianHPP) {
  int cameraObservationModelId = okvis::ceres::RsReprojectionErrorBase::kModelId;
  int landmarkModelId = 0;
  double landmarkRadius = 5;
  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, false, false,
      false, true,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA_MG_TS_MA");
  simul::SimVisionParameters visionParams(
      false, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", {"P_BC_Q_BC", "P_BC_Q_BC"},
      true, 0.0, 0.0, FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec, false,
      simul::LandmarkGridType::FourWalls, landmarkRadius);

  okvis::EstimatorOptions estimatorOptions;
  estimatorOptions.algorithm = swift_vio::EstimatorAlgorithm::SlidingWindowFilter;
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

  simul::TestSetting testSetting(imuParams, visionParams,
                                 estimatorOptions, plOptions, "SlidingWindowFilter",
                                 1, "", false, true);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.runNoiseFree(testSetting, FLAGS_log_dir);
}
