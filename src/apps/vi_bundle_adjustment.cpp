/**
 * @file vi_bundle_adjustment.cpp
 * @brief Use ceres solver to bundle-adjust the visual inertial SLAM with
 * calibration parameters given data in maplab csv format.
 * @author Jianzhu Huai
 */

#include <gtest/gtest.h>

#include <simul/gflags.hpp>
#include <simul/VioSimTestSystem.hpp>

int main(int argc, char **argv) {
  google::ParseCommandLineFlags(&argc, &argv, true);
  google::InitGoogleLogging(argv[0]);

  FLAGS_logtostderr = 1;
  FLAGS_stderrthreshold = 0; // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  if (argc < 2) {
    std::cout << "Usage:" << argv[0]
              << " maplab_csv_dir\nThe folder maplab_csv_dir is where landmark "
                 "observations, IMU data, landmarks, and initial trajectory "
                 "are stored in maplab csv format.\nThese data will be used to "
                 "construct the bundle adjustment problem which optimizes for "
                 "trajectory, landmarks, and calibration parameters.\n";
    return 1;
  }
  std::string csvdir = argv[1];

  // load maplab csv data from dir: refer to SimFromRealData and its use in VioSimTestSystem

  // construct ceres solver problem, refer to TEST(CeresErrorTerms, RSCameraReprojectionErrorNoisy),
  // and TEST(okvisTestSuite, Estimator)

  // Modeling: State variables
  // trajectory vertices at specified epochs, each vertex has pose (rotation and translation), velocity
  // landmarks in R^3.
  // for each camera
  // intrinsic parameters including distortion, time offset, frame readout time, camera extrinsics
  // for each IMU
  // IMU intrinsic parameters, and IMU biases
  // IMU biases are at specified epochs (maybe not coincident to the vertices)

  // Among these variables,
  // landmarks are known constants,
  // camera parameters, and IMU intrinsic parameters are unknown constants,
  // poses, velocites and IMU biases are time varying variables.

  // add state variables,
  // 1. add motion variables at vertices, refer to Estimator::addStates
  // 2. add landmarks, refer to TEST(CeresErrorTerms, RSCameraReprojectionErrorNoiseFree)
  // 3. add IMU parameters and biases, refer to Estimator::addStates and HybridFilter::addStates
  // 4. add camera parameters, refer to HybridFilter::addStates

  // add residuals
  // 1. add prior factor for motion (constraining XYZ yaw is enough), refer to Estimator::addStates
  // 2. add reprojection errors, use RsCameraReprojectionFactor, refer to addReprojectionFactors()
  // 3. add IMU factors and IMU bias relative motion factors, refer to Estimator::addStates()


  // solve

  // save results
  // save trajectory in maplab vertex format
  // save camera parameters
  // save IMU parameters

  return 0;
}
