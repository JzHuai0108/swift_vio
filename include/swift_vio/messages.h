/**
 * @file   messages.h
 * @author Jianzhu Huai
 *
 * @brief  Messages between FeatureAssciation frontend, estimation backend, and loop closure module.
 */

#ifndef INCLUDE_SWIFT_VIO_MESSAGES_H_
#define INCLUDE_SWIFT_VIO_MESSAGES_H_

#include <okvis/FrameTypedefs.hpp>
#include <swift_vio/Frame.hpp>
#include <swift_vio/MapPoint.h>
#include <swift_vio/MultiFrame.hpp>
#include <swift_vio/memory.h>

namespace swift_vio {

struct CameraTemporalParams {
  int camId;
  double timeOffset;
  double frameReadoutTime;
};

struct NFrameSyncerInput {
  std::vector<CameraTemporalParams> cameraParams;
};

struct VisualMatcherInput {
  std::shared_ptr<const MultiFrame> currentNFrame;
  bool asKeyframe; // Should the frame be a keyframe?
};

struct VisualMatcherOutput {
  std::shared_ptr<const MultiFrame> currentNFrame; // Multiframe including the descriptors of all the keypoints.
  std::shared_ptr<const MultiFrame> closestKeyframe; // Cloest keyframe used in frontend feature association whose images are copied and used for visualization.

  Eigen::AlignedMap<uint64_t, okvis::kinematics::Transformation> keyframePoses; // poses of previous keyframes.
  PointMap landmarkObservations; // observations of landmarks due to the frontend feature association.
  // They will be merged into the landmarkMap in the estimator, and set landmark ids for currentNFrame.
  // Some existing landmarks in the backend acquire new observations.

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

  MapPointVector landmarksVector;      ///< Vector containing the current landmarks.
  MapPointVector transferredLandmarks; ///< Vector of the landmarks that have been marginalized out.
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
