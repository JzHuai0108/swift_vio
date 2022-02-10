#ifndef INCLUDE_SWIFT_VIO_MESSAGES_H_
#define INCLUDE_SWIFT_VIO_MESSAGES_H_

#include <okvis/MultiFrame.hpp>
#include <okvis/FrameTypedefs.hpp>

namespace swift_vio {

struct CameraTemporalParams {
  int camId;
  double timeOffset;
  double frameReadoutTime;
};

struct NFrameSyncerInput {
  std::vector<CameraTemporalParams> cameraParams;
};

struct CameraFrontendInput {
  std::shared_ptr<okvis::MultiFrame> nframe;
  bool asKeyframe; // Should the frame be a keyframe?
};

struct CameraFrontendOutput {
  std::shared_ptr<okvis::MultiFrame> nframe; // Multiframe including the descriptors of all the keypoints.
  bool asKeyframe; // Should the frame be a keyframe?
};

struct LoopDetectorInput {

};

/// @brief This struct contains the results of the optimization for ease of publication.
///        It is also used for publishing poses that have been propagated with the IMU
///        measurements.
struct OptimizationResults {
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  okvis::Time stamp;                          ///< Timestamp of the optimized/propagated pose.
  okvis::kinematics::Transformation T_WS;     ///< The pose.
  okvis::SpeedAndBias speedAndBiases;         ///< The speeds and biases.
  Eigen::Matrix<double, 3, 1> omega_S;        ///< The rotational speed of the sensor.
  /// The relative transformation of the cameras to the sensor (IMU) frame
  std::vector<okvis::kinematics::Transformation,
      Eigen::aligned_allocator<okvis::kinematics::Transformation> > vector_of_T_SCi;

  okvis::MapPointVector landmarksVector;      ///< Vector containing the current landmarks.
  okvis::MapPointVector transferredLandmarks; ///< Vector of the landmarks that have been marginalized out.
  bool onlyPublishLandmarks;                  ///< Boolean to signalise the publisherLoop() that only the landmarks should be published
  int frameIdInSource;
  bool isKeyframe;
  Eigen::Matrix<double, Eigen::Dynamic, 1> imuExtraParams_;
  ///< optimized extrinsics, projection intrinsic parameters, distortion, time delay, readout time of cameras.
  std::vector<Eigen::VectorXd, Eigen::aligned_allocator<Eigen::VectorXd>> variableCameraParams_;

  Eigen::Matrix<double, Eigen::Dynamic, 1> stateStd_;  ///< std. dev. of nav, imu, [cam extrinsic, intrinsic, td tr] parameters
};

};  // namespace swift_vio

#endif
