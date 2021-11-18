/**
 * @file debug_estimator_exception.cpp
 * @brief This file allows debugging erratic exceptions in the simulated frontend and backend estimators.
 * @author Jianzhu Huai
 */

#include <gtest/gtest.h>

#include <simul/gflags.hpp>
#include <simul/VioSimTestSystem.hpp>
#include <swift_vio/customized_terminate.hpp>

namespace {
void checkMSE(const Eigen::VectorXd &/*mse*/, const Eigen::VectorXd &/*desiredStdevs*/,
              const std::vector<std::string> &/*dimensionLabels*/) {
}

void checkNEES(const Eigen::Matrix<double, 6, 1>&/*nees*/) {
}

// invoke set_terminate as part of global constant initialization
static const bool SET_TERMINATE = std::set_terminate(customized_terminate);

}  // namespace

int main(int argc, char ** argv) {
  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  FLAGS_logtostderr = 1;
  FLAGS_stderrthreshold = 0; // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  LOG(INFO) << "To debug SWIFT VIO in simulation, remember to #define DEBUG_EXCEPTION.";
  struct sigaction sigact;

  sigact.sa_sigaction = crit_err_hdlr;
  sigact.sa_flags = SA_RESTART | SA_SIGINFO;

  if (sigaction(SIGABRT, &sigact, (struct sigaction *)NULL) != 0) {
      std::cerr << "error setting handler for signal " << SIGABRT
                << " (" << strsignal(SIGABRT) << ")\n";
      exit(EXIT_FAILURE);
  }

  int cameraObservationModelId = 0;
  int landmarkModelId = FLAGS_sim_landmark_model;
  double landmarkRadius = 5;
  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, true, FLAGS_noisy_initial_speed,
      FLAGS_noisy_initial_sensor_params, FLAGS_fix_Imu_intrinsic_params,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA_TG_TS_TA");
  simul::SimVisionParameters visionParams(
      true, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward,
      FLAGS_sim_distortion_type, "FXY_CXY", {"P_CB", "P_BC_Q_BC"},
      FLAGS_fix_camera_internal_params, 2e-2, 1e-2,
      FLAGS_sim_camera_time_offset_sec, FLAGS_sim_frame_readout_time_sec,
      FLAGS_noisy_initial_sensor_params, simul::LandmarkGridType::FourWalls,
      landmarkRadius);
  simul::SimEstimatorParameters estimatorParams(
      "HybridFilter", swift_vio::EstimatorAlgorithm::HybridFilter, FLAGS_num_runs,
      cameraObservationModelId, landmarkModelId, false);
  swift_vio::BackendParams backendParams;
  simul::TestSetting testSetting(imuParams, visionParams,
                                 estimatorParams, backendParams, FLAGS_sim_data_path);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.run(testSetting, FLAGS_log_dir);

  exit(EXIT_SUCCESS);
}
