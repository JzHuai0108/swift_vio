/**
 * @file calibration_filter.cpp
 * @brief Invoke the calibration filter for data in maplab csv format, and
 * estimate motion, gravity direction, IMU biases, camera spatiotemporal
 * parameters (relative to the IMU) and frame readout time.
 *
 * @author Jianzhu Huai
 */

#include <gtest/gtest.h>

#include <simul/gflags.hpp>
#include <simul/VioSimTestSystem.hpp>

namespace {
void checkMSE(const Eigen::VectorXd &/*mse*/, const Eigen::VectorXd &/*desiredStdevs*/,
              const std::vector<std::string> &/*dimensionLabels*/) {
}

void checkNEES(const Eigen::Matrix<double, 6, 1>&/*nees*/) {
}
}  // namespace


int main(int argc, char **argv) {
  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  FLAGS_logtostderr = 1;
  FLAGS_stderrthreshold = 0; // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  int cameraObservationModelId = 0;
  int landmarkModelId = 0;
  double landmarkRadius = 5;

  if (argc < 2) {
    std::cout << "Usage:" << argv[0]
              << " maplab_csv_dir [--other gflag parameters]\nThe folder "
                 "maplab_csv_dir is where landmark "
                 "observations, IMU data, landmarks, and initial trajectory "
                 "are stored in maplab csv format.\n";
    return 1;
  }
  std::string csvdir = argv[1];

  // We do not add noises because the input data already contain noises.
  bool addImuNoise = false;
  bool addImageNoise = false;
  bool fixImuIntrinsicParameters = true; // We currently do not support estimating IMU intrinsic parameters.
  // TODO(jhuai): These parameters for IMU and camera are mostly irrelevant to the calibration filter.
  simul::SimImuParameters imuParams(
      "None", addImuNoise, false, false, fixImuIntrinsicParameters,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, "BG_BA");

  simul::SimVisionParameters visionParams(
      addImageNoise, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, "RadialTangentialDistortion", "FXY_CXY", {"P_BC_Q_BC"},
      false, 2e-2, 1e-2, 0.0, 0.0, FLAGS_noisy_initial_sensor_params,
      simul::LandmarkGridType::FourWalls, landmarkRadius, true);
  simul::SimEstimatorParameters estimatorParams(
      "CalibrationFilter", swift_vio::EstimatorAlgorithm::CalibrationFilter, FLAGS_num_runs,
      cameraObservationModelId, landmarkModelId, false);
  swift_vio::BackendParams backendParams;
  simul::TestSetting testSetting(imuParams, visionParams,
                                 estimatorParams, backendParams, csvdir);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.run(testSetting, FLAGS_log_dir);

  return 0;
}
