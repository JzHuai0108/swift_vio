/**
 * @file swift_vio_simulation.cpp
 * @brief This file includes the simulation for swift_vio.
 * @author Jianzhu Huai
 */
#include <boost/filesystem.hpp>
#include <glog/logging.h>
#include <gtest/gtest.h>

#include <io_wrap/CommonGflags.hpp>
#include <okvis/VioParametersReader.hpp>
#include <simul/gflags.hpp>

#include <simul/SimParameters.h>
#include <simul/VioSimTestSystem.hpp>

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

namespace bfs = boost::filesystem;

void testSlidingWindowFilter(
    const std::vector<std::string> &extrinsicModelTypes,
    const std::string &imuModelType, const std::string &methodcodename) {
  bfs::path dir(FLAGS_log_dir);
  bfs::path basename(methodcodename);
  bfs::path fullpath = dir / basename;
  if (!boost::filesystem::exists(fullpath))
    bfs::create_directory(fullpath);

  int cameraObservationModelId = 0;
  int landmarkModelId = FLAGS_sim_landmark_model;
  double landmarkRadius = 5;

  simul::SimImuParameters imuParams(
      FLAGS_sim_trajectory_label, true, FLAGS_noisy_initial_speed,
      FLAGS_noisy_initial_sensor_params, FLAGS_fix_Imu_intrinsic_params,
      5e-3, 2e-2, 5e-3, 1e-3, 5e-3, FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_gw_c,
      FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_aw_c,
      FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor, imuModelType);
  simul::SimVisionParameters visionParams(
      true, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", extrinsicModelTypes,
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
  simSystem.run(testSetting, fullpath.string());
}

int main(int argc, char **argv) {
  google::ParseCommandLineFlags(&argc, &argv, true); // true to strip gflags
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = 1;
  FLAGS_stderrthreshold = 0; // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  const std::string nodeName = "swift_vio_simulation";
#if 0
  std::string configFilename;
  if (argc >= 2) {
    configFilename = argv[1];
  } else {
    LOG(ERROR) << "Usage:" << argv[0] << " <config yml> [extra gflags]";
    return 1;
  }

  okvis::VioParametersReader vio_parameters_reader(configFilename);
  okvis::VioParameters parameters;
  vio_parameters_reader.getParameters(parameters);
  swift_vio::setInputParameters(&parameters.input);
#endif

  std::string imuModelType = "BG_BA_MG_TS_MA";
  std::vector<std::string> extrinsicModelTypes{"P_BC_Q_BC"};
  bfs::path dir(FLAGS_log_dir);

  // monocular
  imuModelType = "BG_BA_MG_TS_MA";
  extrinsicModelTypes = std::vector<std::string>{"P_BC_Q_BC"};
  testSlidingWindowFilter(extrinsicModelTypes, imuModelType, "mono_MG_TS_MA");

  // stereo
  imuModelType = "BG_BA_MG_TS_MA";
  extrinsicModelTypes = std::vector<std::string>{"P_BC_Q_BC", "P_BC_Q_BC"};
  testSlidingWindowFilter(extrinsicModelTypes, imuModelType, "stereo_MG_TS_MA");

  // monocular
  imuModelType = "BG_BA";
  extrinsicModelTypes = std::vector<std::string>{"P_BC_Q_BC"};
  testSlidingWindowFilter(extrinsicModelTypes, imuModelType, "mono_BG_BA");

  // stereo
  imuModelType = "BG_BA";
  extrinsicModelTypes = std::vector<std::string>{"P_BC_Q_BC", "P_BC_Q_BC"};
  testSlidingWindowFilter(extrinsicModelTypes, imuModelType, "stereo_BG_BA");
}
