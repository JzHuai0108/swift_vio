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
    okvis::VioParameters &vioparameters,
    const std::vector<std::string> &extrinsicRepNames,
    const std::string &methodcodename) {
  bfs::path dir(FLAGS_log_dir);
  bfs::path basename(methodcodename);
  bfs::path fullpath = dir / basename;
  if (!boost::filesystem::exists(fullpath))
    bfs::create_directory(fullpath);

  // parameters for generating simulation data.
  okvis::ImuNoiseParameters simImuNoiseParams;
  simul::initImuNoiseParams(vioparameters.imu.model_type,
                            FLAGS_sim_sigma_g_c, FLAGS_sim_sigma_a_c, FLAGS_sim_sigma_gw_c,
                            FLAGS_sim_sigma_aw_c, &simImuNoiseParams);

  okvis::CameraNoiseParameters simCamNoiseParams;
  simul::initCameraNoiseParams(2e-2, 1e-2, &simCamNoiseParams);

  simul::SimImuParameters imuParams(FLAGS_sim_trajectory_label, true,
                                    FLAGS_sim_imu_noise_factor, FLAGS_sim_imu_bias_noise_factor);
  double landmarkRadius = 5;
  simul::SimVisionParameters visionParams(
      true, true, simul::SimCameraModelType::EUROC,
      simul::CameraOrientation::Forward, FLAGS_sim_distortion_type, "FXY_CXY", extrinsicRepNames,
       FLAGS_sim_camera_time_offset_sec,
      FLAGS_sim_frame_readout_time_sec,
      simul::LandmarkGridType::FourWalls, landmarkRadius);

  simul::TestSetting testSetting(imuParams, visionParams,
        FLAGS_sim_sigma_speed,
        simImuNoiseParams, simCamNoiseParams,
         "SlidingWindowFilter", FLAGS_num_runs, FLAGS_sim_data_path);
  simul::VioSimTestSystem simSystem(checkMSE, checkNEES);
  simSystem.runFromInitializer(testSetting, &vioparameters, fullpath.string());
}

int main(int argc, char **argv) {
  google::ParseCommandLineFlags(&argc, &argv, true); // true to strip gflags
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = 1;
  FLAGS_stderrthreshold = 0; // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  const std::string nodeName = "swift_vio_simulation";

  std::string configFilename;
  if (argc >= 2) {
    configFilename = argv[1];
  } else {
    LOG(ERROR) << "Usage:" << argv[0] << " </swift_vio_ws/src/swift_vio/config/simulation.yaml> [extra gflags]";
    return 1;
  }

  // load initial values and std devs for VIO parameters.
  okvis::VioParametersReader vio_parameters_reader(configFilename);
  okvis::VioParameters vioparameters;
  vio_parameters_reader.getParameters(vioparameters);

  vioparameters.optimization.useMahalanobisGating = FLAGS_sim_use_Mahalanobis;

  swift_vio::PointLandmarkOptions plOptions;
  plOptions.minTrackLengthForSlam = FLAGS_min_track_length_for_Slam;
  plOptions.maxHibernationFrames = FLAGS_max_hibernation_frames;
  plOptions.maxInStateLandmarks = 80;
  plOptions.landmarkModelId = FLAGS_sim_landmark_model;
  vioparameters.pointLandmarkOptions = plOptions;

  std::string imuModelType = "BG_BA_MG_TS_MA";
  std::vector<std::string> extrinsicRepNames{"P_BC_Q_BC"};

  // monocular
  okvis::VioParameters parameters1 = vioparameters;
  parameters1.imu.model_type = "BG_BA_MG_TS_MA";
  extrinsicRepNames = std::vector<std::string>{"P_BC_Q_BC"};
  testSlidingWindowFilter(parameters1, extrinsicRepNames, "mono_MG_TS_MA");

  // stereo
  okvis::VioParameters parameters2 = vioparameters;
  parameters2.imu.model_type = "BG_BA_MG_TS_MA";
  extrinsicRepNames = std::vector<std::string>{"P_BC_Q_BC", "P_BC_Q_BC"};
  testSlidingWindowFilter(parameters2, extrinsicRepNames, "stereo_MG_TS_MA");

  // monocular
  okvis::VioParameters parameters3 = vioparameters;
  parameters3.imu.model_type = "BG_BA";
  extrinsicRepNames = std::vector<std::string>{"P_BC_Q_BC"};
  testSlidingWindowFilter(parameters3, extrinsicRepNames, "mono_BG_BA");

  // stereo
  okvis::VioParameters parameters4 = vioparameters;
  parameters4.imu.model_type = "BG_BA";
  extrinsicRepNames = std::vector<std::string>{"P_BC_Q_BC", "P_BC_Q_BC"};
  testSlidingWindowFilter(parameters4, extrinsicRepNames, "stereo_BG_BA");
}
