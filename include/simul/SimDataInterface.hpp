#ifndef INCLUDE_SWIFT_VIO_SIM_DATA_INTERFACE_HPP_
#define INCLUDE_SWIFT_VIO_SIM_DATA_INTERFACE_HPP_

#include <simul/ImuNoiseSimulator.h>
#include <simul/SimParameters.h>

#include <simul/curves.h>

#include <swift_vio/imu/BoundedImuDeque.hpp>

#include <vio/VimapContainer.h>
#ifdef HAVE_BSPLINES
#include <bsplines/SO3BSpline.hpp>
#include <bsplines/EuclideanBSpline.hpp>
#include <bsplines/NsecTimePolicy.hpp>
#endif

namespace simul {

okvis::ImuSensorReadings interpolate(const okvis::ImuSensorReadings &left,
                                     const okvis::ImuSensorReadings &right,
                                     double ratio);

class SimDataInterface {
 protected:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  bool addImageNoise_;                ///< Add noise to image observations
  static const double imageNoiseMag_; // pixel unit

  bool addImuNoise_;

  okvis::Time startTime_;
  okvis::Time finishTime_;

  // reference variables of the same length used for computing RMSEs.
  std::vector<okvis::Time> times_;
  Eigen::AlignedVector<okvis::kinematics::Transformation> ref_T_WS_list_;
  Eigen::AlignedVector<Eigen::Vector3d> ref_v_WS_list_;

  okvis::ImuMeasurementDeque originalBiases_; // biases for the original data.

  okvis::ImuMeasurementDeque refBiases_; // newly simulated biases.

  // imu meas. covering at least [start, finish].
  okvis::ImuMeasurementDeque imuMeasurements_;
  okvis::ImuParameters imuParameters_;

  // landmarks of coordinates in a world frame.
  std::vector<Eigen::Vector4d, Eigen::aligned_allocator<Eigen::Vector4d>>
      homogeneousPoints_;
  // Warn: To avoid conflicits with ids used in the backend estimator,
  // okvis::IdProvider should be used for generating Ids.
  std::vector<uint64_t> lmIds_;

  // variables for iterations
  std::vector<okvis::Time>::const_iterator refTimeIter_;
  size_t refIndex_;
  okvis::ImuMeasurementDeque::const_iterator refBiasIter_;

  okvis::ImuMeasurementDeque latestImuMeasurements_;
  okvis::Time lastRefNFrameTime_;

public:
  SimDataInterface(const okvis::ImuParameters& imuParams, bool addImageNoise, bool addImuNoise) :
    addImageNoise_(addImageNoise), addImuNoise_(addImuNoise), imuParameters_(imuParams) {}

  virtual ~SimDataInterface() {}

  /**
   * @brief rewind prepare for iteration at the start. Call this after resetImuBiases.
   * @return whether rewind is successful.
   */
  virtual bool rewind() = 0;

  virtual bool nextNFrame() = 0;

  /**
   * @brief addFeaturesToNFrame
   * @param[in] refCameraSystem
   * @param[out] multiFrame will be assigned keypoints for individual frames.
   * @param[out] keypointIndexForLandmarks keypoint indices for landmarks in frames.
   */
  virtual void addFeaturesToNFrame(
      std::shared_ptr<const okvis::cameras::NCameraSystem> refCameraSystem,
      std::shared_ptr<okvis::MultiFrame> multiFrame,
      std::vector<std::unordered_map<size_t, size_t>> *keypointIndexForLandmarks) const = 0;

  virtual int expectedNumNFrames() const = 0;

  virtual void navStateAtStart(swift_vio::InitialNavState* initialStateAndCov) const = 0;

  virtual void initializeLandmarkGrid(LandmarkGridType gridType, double landmarkRadius, double minDepth = 1.5,
                                      const okvis::cameras::NCameraSystem *refCameraSystem = nullptr) = 0;

  /**
   * @brief reset and simulate IMU biases again.
   */
  virtual void resetImuBiases(const okvis::ImuParameters &imuParameters,
                              const SimImuParameters &simParameters,
                              const std::string &imuLogFile);

  void saveRefMotion(const std::string &truthFile);

  void saveLandmarkGrid(const std::string &gridFile) const;

  okvis::Time currentTime() const {
    return *refTimeIter_;
  }

  okvis::kinematics::Transformation currentPose() const {
    return ref_T_WS_list_[refIndex_];
  }

  Eigen::Vector3d currentVelocity() const {
    return ref_v_WS_list_[refIndex_];
  }

  okvis::ImuSensorReadings currentBiases() const;

  /**
   * @brief imuMeasurementsSinceLastNFrame
   * @return IMU measurement since the last NFrame's time - delta until current NFrame's time + delta.
   * So it has overlap with previous IMU segment.
   */
  okvis::ImuMeasurementDeque imuMeasurementsSinceLastNFrame() const {
    return latestImuMeasurements_;
  }

  okvis::ImuMeasurementDeque getImuMeasurements(okvis::Time imuDataBeginTime,
                                                okvis::Time imuDataEndTime) const {
    return swift_vio::getImuMeasurements(imuDataBeginTime, imuDataEndTime,
                                         imuMeasurements_, nullptr);
  }

  const std::vector<Eigen::Vector4d, Eigen::aligned_allocator<Eigen::Vector4d>>
      &homogeneousPoints() const {
    return homogeneousPoints_;
  }

  const std::vector<uint64_t> &landmarkIds() const { return lmIds_; }

  Eigen::Vector4d landmarkInWorld(uint64_t lmId) const {
    std::vector<uint64_t>::const_iterator it = std::find(lmIds_.begin(), lmIds_.end(), lmId);
    if (it == lmIds_.end()) {
      return Eigen::Vector4d(0, 0, 0, 0);
    } else {
      return homogeneousPoints_[std::distance(lmIds_.begin(), it)];
    }
  }

  const okvis::ImuParameters& imuParameters() const {
    return imuParameters_;
  }

  okvis::ImuParameters referenceImuParameters() const {
    okvis::ImuParameters imuParams(imuParameters_);
    okvis::ImuSensorReadings biases = currentBiases();
    imuParams.g0 = biases.gyroscopes;
    imuParams.a0 = biases.accelerometers;
    return imuParams;
  }
};

/**
 * @brief Load and play VIO discrete time trajectory, landmarks, and observations, in maplab csv format.
 * This class may add noise to the observations and IMU data.
 */
class SimFromRealData : public SimDataInterface {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /**
   * @brief SimFromRealData
   * @param dataDir
   * @param imuYaml parameters in imuYaml will be used to update internal
   * imuParameters which is initialized from imuParameters.
   * @param imuParameters to initialize the internal imuParameters.
   * @param addImageNoise
   * @param addImuNoise
   */
  SimFromRealData(const std::string &dataDir, const std::string &imuYaml,
                  const okvis::ImuParameters &imuParameters, bool addImageNoise,
                  bool addImuNoise);

  virtual ~SimFromRealData() {}

  void initializeLandmarkGrid(LandmarkGridType /*gridType*/, double /*maxDepth*/, double minDepth,
                              const okvis::cameras::NCameraSystem *refCameraSystem) final;

  bool rewind() final;

  bool nextNFrame() final;

  void addFeaturesToNFrame(
      std::shared_ptr<const okvis::cameras::NCameraSystem> refCameraSystem,
      std::shared_ptr<okvis::MultiFrame> multiFrame,
      std::vector<std::unordered_map<size_t, size_t>> *keypointIndexForLandmarks) const final;

  int expectedNumNFrames() const final;

  void navStateAtStart(swift_vio::InitialNavState* initialStateAndCov) const final;

private:
  okvis::kinematics::Transformation
      T_newW_oldW_; // To transform entities in the world frame used by the real
                    // data to a new world frame with z along negative gravity.

  vio::VimapContainer vimap_;
};

/**
 * @brief Given a specified continuous-time curve, and predefined landmark grid,
 * simulate IMU data, and landmark observations.
 */
class CurveData : public SimDataInterface {
private:
  static const int kCameraIntervalRatio = 10; // #imu meas. for 1 camera nframe.
  const double kDuration = 300.0; // length of motion in seconds
  std::shared_ptr<CircularSinusoidalTrajectory> trajectory_;

public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  CurveData(SimulatedTrajectoryType trajectoryType,
            const okvis::ImuParameters &imuParameters, bool addImageNoise, bool addImuNoise);

  virtual ~CurveData() {}

  void initializeLandmarkGrid(LandmarkGridType gridType, double landmarkRadius, double minDepth,
                              const okvis::cameras::NCameraSystem *refCameraSystem) final;

  bool rewind() final;

  bool nextNFrame() final;

  void addFeaturesToNFrame(
      std::shared_ptr<const okvis::cameras::NCameraSystem> refCameraSystem,
      std::shared_ptr<okvis::MultiFrame> multiFrame,
      std::vector<std::unordered_map<size_t, size_t>> *keypointIndexForLandmarks) const final;

  int expectedNumNFrames() const final {
    return times_.size() / kCameraIntervalRatio + 1;
  }

  void navStateAtStart(swift_vio::InitialNavState* initialStateAndCov) const final;
};

#ifdef HAVE_BSPLINES
/**
 * @brief Given a discrete-time trajectory in TUM format, fit a spline to the trajectory,
 * then either simulate the landmarks so that there are enough observations in each frame or load predefined landmarks,
 * at last generate the landmark observations.
 */
class SimFromSplineData : public SimDataInterface {
public:
  const int kCameraRate = 20;
  const int kImuRate = 200;
  const size_t kNumPointInFrame = 50;
  static const int kSplineOrder = 5;

private:
  std::shared_ptr<bsplines::EuclideanBSpline<kSplineOrder, 3, bsplines::NsecTimePolicy>> translation_;
  std::shared_ptr<bsplines::SO3BSpline<kSplineOrder, bsplines::NsecTimePolicy>> rotation_;

  okvis::Duration dtCamera;
  okvis::Duration dtImu;
  std::string landmarkCsv;

public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  /**
   * @brief SimFromSplineData
   * @param tumTrajFile traj file in TUM format.
   * @param landmarkCsv landmark file has a header as the first line. Following lines have the format [id,x,y,z].
   * The coordinate frame for x,y,z is the same as the world frame of the trajectory.
   * @param imuYaml
   * @param imuParameters
   * @param addImageNoise
   * @param addImuNoise
   */
  SimFromSplineData(const std::string &tumTrajFile,
                    const std::string &landmarkCsv,
                    const std::string &imuYaml,
                    const okvis::ImuParameters &imuParameters,
                    bool addImageNoise, bool addImuNoise);

  virtual ~SimFromSplineData() {}

  void initializeLandmarkGrid(LandmarkGridType gridType, double maxDepth, double minDepth,
                              const okvis::cameras::NCameraSystem *refCameraSystem) final;

  bool rewind() final;

  bool nextNFrame() final;

  void addFeaturesToNFrame(
      std::shared_ptr<const okvis::cameras::NCameraSystem> refCameraSystem,
      std::shared_ptr<okvis::MultiFrame> multiFrame,
      std::vector<std::unordered_map<size_t, size_t>> *keypointIndexForLandmarks) const final;

  int expectedNumNFrames() const final;

  void navStateAtStart(swift_vio::InitialNavState* initialStateAndCov) const final;

  void generatePoints(
      const okvis::cameras::NCameraSystem *refCameraSystem,
      size_t camId, size_t numNewPoints, double maxDepth, double minDepth);

  /**
   * @brief load landmarks.
   * The landmark ids are regenerated from IdProvider to avoid conflicts to Ids in estimators.
   * @param lmkCsv
   * @return number of landmarks.
   */
  size_t loadLandmarks(const std::string& lmkCsv);
};
#endif

void saveCameraParameters(
    std::shared_ptr<okvis::cameras::NCameraSystem> cameraSystem,
    const std::string cameraFile);

/**
 * @brief loadImuYaml
 * @param[in] imuYaml imu yaml in the format of the Kalibr output.
 * @param[out] imuParams. If imuYaml has the gravity_in_target field, then it will override the gravity in imuParams.
 * @param[out] g_W gravity vector in the external world frame, usually the calibration target frame.
 */
void loadImuYaml(const std::string& imuYaml, okvis::ImuParameters* imuParams, Eigen::Vector3d *g_W);

} // namespace simul
#endif // INCLUDE_SWIFT_VIO_SIM_DATA_INTERFACE_HPP_
