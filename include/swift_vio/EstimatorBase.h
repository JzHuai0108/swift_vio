#ifndef ESTIMATORBASE_H
#define ESTIMATORBASE_H

#include <mutex>
#include <vector>

#include <okvis/ceres/Map.hpp>

#include "swift_vio/CameraRig.hpp"
#include "swift_vio/InitialNavState.hpp"
#include "swift_vio/imu/ImuRig.hpp"
#include "swift_vio/States.h"
#include "swift_vio/MapPoint.h"
#include "swift_vio/imu/BoundedImuDeque.hpp"

namespace swift_vio {

// TODO(jhuai):
// add enums and definitions for state_info.
// use ParameterBlocks that has linearization points for pose and velocity

/// @brief Enum to define the status of initialization
enum class InitializationStatus {
  NotStarted = 0,
  Ongoing = 1,
  RunningNonlinEst,
};

class EstimatorBase
{
public:
  OKVIS_DEFINE_EXCEPTION(Exception, std::runtime_error)
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  EstimatorBase();

  /// @name Sensor configuration related
  ///@{
  /**
   * @brief Add a camera to the configuration. Sensors can only be added and never removed.
   * @param cameraNoiseParameters The parameters that tell how to estimate extrinsics.
   * @return Index of new camera.
   */
  int addCameraParameterStds(const okvis::CameraNoiseParameters&
                                     cameraNoiseParameters);
  /**
   * @brief addCameraSystem add the cameraSystem to the estimator.
   * @param cameras
   */
  virtual void addCameraSystem(const okvis::cameras::NCameraSystem& cameras);

  void getEstimatedCameraSystem(std::shared_ptr<okvis::cameras::NCameraSystem> cameraSystem) const;

  /**
   * @brief Add an IMU to the configuration.
   * @warning Currently there is only one IMU supported.
   * @param imuParameters The IMU parameters.
   * @return index of IMU.
   */
  virtual int addImu(const okvis::ImuParameters &imuParameters);

  /// @}

  /**
   * @brief Set a time limit for the optimization process.
   * @param[in] timeLimit Time limit in seconds. If timeLimit < 0 the time limit is removed.
   * @param[in] minIterations minimum iterations the optimization process should do
   *            disregarding the time limit.
   * @return True if successful.
   */
  bool setOptimizationTimeLimit(double /*timeLimit*/, int /*minIterations*/) {
    return true;
  }

  void setOptimizationOptions(const okvis::Optimization& optimizationOptions) {
    optimizationOptions_ = optimizationOptions;
  }

  void setPointLandmarkOptions(const PointLandmarkOptions& plOptions) {
    pointLandmarkOptions_ = plOptions;
  }

  void setInitialNavState(const swift_vio::InitialNavState& rhs) {
     initialNavState_ = rhs;
  }

  void setInitializationStatus(InitializationStatus status) {
    initStatus_ = status;
  }

  /**
   * @brief Add a pose to the state.
   * @param multiFrame Matched multiFrame.
   * @param imuMeasurements IMU measurements from last state to new one.
   * @param asKeyframe Is this new frame a keyframe?
   * @return True if successful.
   */
  virtual bool addStates(okvis::MultiFramePtr /*multiFrame*/,
                 const okvis::ImuMeasurementDeque &/*imuMeasurements*/,
                 bool /*asKeyframe*/) {
    return true;
  }

  virtual void optimize() {}

  /**
   * @brief Applies the dropping/marginalization strategy according to the RSS'13/IJRR'14 paper.
   *        The new number of frames in the window will be numKeyframes+numImuFrames.
   * @param removedLandmarks Get the landmarks that were removed by this operation.
   * @return True if successful.
   */
  virtual bool applyMarginalizationStrategy(okvis::MapPointVector &/*removedLandmarks*/) {
    return true;
  }

  virtual bool computeErrors(
      const okvis::kinematics::Transformation &ref_T_WS,
      const Eigen::Vector3d &ref_v_WS,
      const okvis::ImuParameters &refImuParams,
      std::shared_ptr<const okvis::cameras::NCameraSystem> refCameraSystem,
      Eigen::VectorXd *errors) const;

  /**
   * @brief computeCovariance compute covariance by okvis marginalization module
   * which handles rank deficiency caused by low-disparity landmarks.
   * @param cov covariance of p_WS, q_WS, v_WS, b_g, b_a.
   * @return true if covariance is computed successfully, false otherwise.
   */
  virtual bool computeCovariance(Eigen::MatrixXd */*cov*/) const {
    return false;
  }

  size_t getLandmarks(PointMap & landmarks) const
  {
    std::lock_guard<std::mutex> l(statesMutex_);
    landmarks = landmarksMap_;
    return landmarksMap_.size();
  }

  bool get_T_WS(uint64_t poseId, okvis::kinematics::Transformation &T_WS) const;

  bool getSpeed(uint64_t poseId, Eigen::Vector3d &v_WS) const;

  void getImuBiases(uint64_t poseId, size_t imuIdx, Eigen::Matrix<double, 6, 1> &biases) const;

  /**
   * @brief get variable extrinsic parameters of camIdx.
   * @param[out] extrinsicParams variable extrinsic parameters refined by the estimator.
   * @param camIdx
   * @return
   */
  void getVariableCameraExtrinsics(
      Eigen::Matrix<double, Eigen::Dynamic, 1> *extrinsicParams,
      size_t camIdx) const;

  uint64_t currentKeyframeId() const {
    for (std::map<uint64_t, States>::const_reverse_iterator rit = statesMap_.rbegin();
        rit != statesMap_.rend(); ++rit) {
      if (rit->second.isKeyframe) {
        return rit->first;
      }
    }
    OKVIS_THROW_DBG(Exception, "no keyframes existing...");
    return 0;
  }

  uint64_t frameIdByAge(size_t age) const {
    std::map<uint64_t, States>::const_reverse_iterator rit = statesMap_.rbegin();
    for(size_t i=0; i<age; ++i){
      ++rit;
      OKVIS_ASSERT_TRUE_DBG(Exception, rit != statesMap_.rend(),
                         "requested age " << age << " out of range.");
    }
    return rit->first;
  }

  uint64_t currentFrameId() const {
    OKVIS_ASSERT_TRUE_DBG(Exception, statesMap_.size()>0, "no frames added yet.")
    return statesMap_.rbegin()->first;
  }

  okvis::Time currentFrameTimestamp() const {
    OKVIS_ASSERT_TRUE_DBG(Exception, statesMap_.size() > 0,
                          "no frames added yet.")
    return statesMap_.rbegin()->second.timestamp;
  }

  uint64_t oldestFrameId() const {
    OKVIS_ASSERT_TRUE_DBG(Exception, statesMap_.size() > 0,
                          "no frames added yet.")
    return statesMap_.begin()->first;
  }

  okvis::Time oldestFrameTimestamp() const {
    return statesMap_.begin()->second.timestamp;
  }

  size_t statesMapSize() const {
    return statesMap_.size();
  }

  virtual bool getDesiredStdevs(Eigen::VectorXd *desiredStdevs) const;

  virtual bool printStatesAndStdevs(std::ostream& stream) const;

  void printNavState(std::ostream& stream, uint64_t poseId) const;

  void printImuParameters(std::ostream& stream, uint64_t poseId, size_t imuIdx = 0) const;

  virtual void printTrackLengthHistogram(std::ostream& /*stream*/) const {}

  std::vector<std::string> variableLabels() const {
    return std::vector<std::string>();
  }

  std::vector<std::string> perturbationLabels() const {
    return std::vector<std::string>();
  }

  /**
   * @brief headerLine
   * @param delimiter
   * @return the header line for the state variables
   */
  virtual std::string headerLine(const std::string delimiter=" ") const;

  /**
   * @brief rmseHeaderLine
   * @param delimiter
   * @return header line for the RMSE of the state variables.
   */
  virtual std::string rmseHeaderLine(const std::string delimiter=" ") const;

protected:
  // the following keeps track of all the states at different time instances (key=poseId)
  StateMap statesMap_; ///< Buffer for currently considered states.

  std::shared_ptr<okvis::ceres::Map> mapPtr_; ///< For generality, we keep state variables in okvis::Map.

  // the following are updated after the optimization
  PointMap landmarksMap_; ///< Contains all the landmarks in the local map (synched after optimisation).
  mutable std::mutex statesMutex_;  ///< Regulate access of landmarksMap_.

  // parameters
  std::vector<okvis::CameraNoiseParameters,
      Eigen::aligned_allocator<okvis::CameraNoiseParameters> > cameraNoiseParametersVec_; ///< Extrinsics parameters.
  std::vector<std::shared_ptr<okvis::ImuParameters>> imuParametersVec_; ///< IMU parameters.

  // An evolving camera rig to store the optimized camera
  // parameters and interface with the camera models.
  swift_vio::cameras::CameraRig cameraRig_;

  // An evolving imu rig to store the optimized imu parameters and
  // interface with the IMU models.
  swift_vio::ImuRig imuRig_;

  // sequential imu measurements covering states in the estimator
  swift_vio::BoundedImuDeque inertialMeasForStates_;

  // initial nav state, (position, orientation, and velocity), and their stds.
  swift_vio::InitialNavState initialNavState_;

  // whether camera intrinsic parameters will be estimated? If true,
  // the camera intrinsic parameter blocks (including distortion) will not be updated.
  std::vector<bool> fixCameraIntrinsicParams_;

  // whether camera extrinsic parameters will be estimated? If true,
  // the camera extrinsic parameter block will be set fixed just as
  // when the extrinsic noise is zero.
  std::vector<bool> fixCameraExtrinsicParams_;

  okvis::Optimization optimizationOptions_;

  PointLandmarkOptions pointLandmarkOptions_; // see PointLandmarkModels.hpp

  PoseGraphOptions poseGraphOptions_;

  InitializationStatus initStatus_;

public:
  // Half length of the window centered at the epoch of a pose state variable.
  // It specifies the time window from which the IMU data will be copied for this pose state.
  // There IMU data will be used to predict the camera pose for an observation in the window
  // captured by a rolling shutter camera.
  // A value greater than t_d + t_r / 2 is recommended.
  static const okvis::Duration half_window_;

  static const size_t kMainCameraIndex = 0u;

};
}  // namespace swift_vio

#endif // ESTIMATORBASE_H
