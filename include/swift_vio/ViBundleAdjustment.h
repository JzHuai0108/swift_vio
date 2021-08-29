#ifndef SWIFT_VIO_VI_BUNDLE_ADJUSTMENT_H
#define SWIFT_VIO_VI_BUNDLE_ADJUSTMENT_H

#include <ceres/problem.h>

#include <okvis/ceres/LocalParamizationAdditionalInterfaces.hpp>
#include <okvis/ceres/ParameterBlock.hpp>
#include <okvis/Parameters.hpp>

#include <simul/SimDataInterface.hpp>

namespace swift_vio {
struct StateInfo {
  okvis::Time time;
  uint64_t vertexId; // parameter block id.
  uint64_t speedAndBiasId;  // parameter block id.
  std::shared_ptr<const okvis::ImuMeasurementDeque> imuMeasCanopy;

  StateInfo(okvis::Time stateTime, uint64_t vid, uint64_t sbId, std::shared_ptr<const okvis::ImuMeasurementDeque> imuSegment) :
    time(stateTime), vertexId(vid), speedAndBiasId(sbId), imuMeasCanopy(imuSegment) {
  }
};

/**
 * @brief The ViBundleAdjustment optimizes the visual inertial problem given in
 * maplab csv format. The original motivation for this class is to optimize
 * camera - IMU extrinsic parameters, camera time offsets, and frame readout
 * times for multiple cameras given camera observations of landmarks on a
 * calibration pattern and corresponding IMU data.
 *
 * Modeling: State variables
 * trajectory vertices at specified epochs, each vertex has pose (rotation and
 * translation), velocity landmarks in R^3. for each camera intrinsic parameters
 * including distortion, time offset, frame readout time, camera extrinsics for
 * each IMU IMU intrinsic parameters, and IMU biases IMU biases are at specified
 * epochs (maybe not coincident to the vertices)
 *
 * Among these variables,
 * landmarks are known constants,
 * camera parameters, and IMU intrinsic parameters are unknown constants,
 * poses, velocites and IMU biases are time varying variables.
 */
class ViBundleAdjustment {
public:
  ViBundleAdjustment();

  virtual ~ViBundleAdjustment();

  int addCameraParameterStds(const okvis::CameraNoiseParameters &cameraNoiseParameters);

  void addCameraSystem(std::shared_ptr<const okvis::cameras::NCameraSystem> cameras);

  // Add an IMU to the configuration.
  int addImu(const okvis::ImuParameters &imuParameters);

  void buildOptimizationProblem(std::shared_ptr<simul::SimDataInterface> data);

  /**
   * @brief add all state variables.
   */
  void addStateVariables();

  /**
   * @brief add time-varying IMU biases at motion vertex epochs, and optional time-invariant IMU intrinsic parameters.
   */
  void addImuParameters();

  /**
   * @brief add intrinsic, extrinsic, and temporal parameters for all cameras.
   */
  void addCameraParameters();

  /**
   * @brief add pose and velocities at given epochs with initial values.
   */
  void addMotionVariables();

  /**
   * @brief add landmarks with initial values.
   */
  void addLandmarks();

  /**
   * @brief add all error terms.
   */
  void addErrorTerms();

  /**
   * @brief add camera observations
   */
  void addCameraObservations();

  /**
   * @brief add IMU preintegration factors and IMU bias relative contraints.
   */
  void addImuFactors();

  /**
   * @brief add prior on the first pose (XYZ, yaw) mainly by specifying the information matrix.
   */
  void addPrior();

  /**
   * @brief solve the ceres problem.
   */
  void solve();

  /**
   * @brief solve the ceres problem with an outlier rejection scheme.
   */
  void solveWithOutlierRejection();

  /**
   * @brief save the optimization results to outputdir
   * @param outputdir
   */
  void saveResults(const std::string& outputdir);

private:

  std::shared_ptr<simul::SimDataInterface> data_;

  std::shared_ptr<::ceres::Problem> problem_;
  std::map<uint64_t, std::shared_ptr<okvis::ceres::ParameterBlock>> idToParameterBlocks_;

  std::map<uint64_t, StateInfo> vertexToState_;

  std::shared_ptr<const okvis::cameras::NCameraSystem> cameraSystem_;
  Eigen::AlignedVector<okvis::CameraNoiseParameters> cameraNoiseParametersVec_; ///< Extrinsics parameters.
  std::vector<std::shared_ptr<okvis::ImuParameters>> imuParametersVec_; ///< IMU parameters.

  // Local parameterizations
  std::shared_ptr<::ceres::LocalParameterization> extrinsicLocalParameterization_;
  std::shared_ptr<::ceres::LocalParameterization> poseLocalParameterization_;
  std::shared_ptr<okvis::ceres::LocalParamizationAdditionalInterfaces> landmarkParameterizationPtr_;
  std::shared_ptr<okvis::ceres::LocalParamizationAdditionalInterfaces> normalVectorParameterizationPtr_;

  // hold the cost function pointers lest they are released.
  std::vector<std::shared_ptr<::ceres::CostFunction>> costFunctions_;

};

} // namespace swift_vio
#endif // SWIFT_VIO_VI_BUNDLE_ADJUSTMENT_H
