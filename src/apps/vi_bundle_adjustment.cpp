/**
 * @file vi_bundle_adjustment.cpp
 * @brief Use ceres solver to bundle-adjust the visual inertial SLAM with
 * calibration parameters given data in maplab csv format.
 * @author Jianzhu Huai
 */

#include <gtest/gtest.h>

#include <simul/gflags.hpp>
#include <simul/SimDataInterface.hpp>

#include <swift_vio/ViBundleAdjustment.h>

int main(int argc, char **argv) {
  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  FLAGS_logtostderr = 1;
  FLAGS_stderrthreshold = 0; // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  if (argc < 2) {
    std::cout << "Usage:" << argv[0]
              << " maplab_csv_dir outptu_dir\nThe folder maplab_csv_dir is where landmark "
                 "observations, IMU data, landmarks, and initial trajectory "
                 "are stored in maplab csv format.\nThese data will be used to "
                 "construct the bundle adjustment problem which optimizes for "
                 "trajectory, landmarks, and calibration parameters.\n";
    return 1;
  }
  std::string csvdir = argv[1];
  std::string outputdir = argv[2];

  okvis::ImuParameters imuParameters;
  std::shared_ptr<simul::SimDataInterface> data(new simul::SimFromRealData(
      csvdir, imuParameters, false, false));
  imuParameters = data->imuParameters();

  data->initializeLandmarkGrid(simul::LandmarkGridType(), 1.0);

  std::string cameraImuYaml = csvdir + "/camchain_imucam.yaml";
  std::shared_ptr<okvis::cameras::NCameraSystem> cameraSystem =
      simul::loadCameraSystemYaml(cameraImuYaml);
  okvis::CameraNoiseParameters cameraNoiseParams;
  cameraNoiseParams.sigma_absolute_orientation = 0;
  cameraNoiseParams.sigma_absolute_translation = 0;


  swift_vio::ViBundleAdjustment viba;

  viba.addImu(imuParameters);
  viba.addCameraSystem(cameraSystem);
  viba.addCameraParameterStds(cameraNoiseParams);

  viba.buildOptimizationProblem(data);

  viba.solve();

  viba.saveResults(outputdir);

  return 0;
}


