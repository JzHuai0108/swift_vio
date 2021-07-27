/**
 * @file   SerialKFVio.cpp
 * @brief  The VIO system that tracks features and estimates states sequentially
 * in contrast to ThreadedKFVio which tracks features and estimates states
 * simultaneously.
 * @author Jianzhu Huai
 */

#include "swift_vio/SerialKFVio.h"

namespace swift_vio {
SerialKFVio::SerialKFVio(const okvis::VioParameters& /*parameters*/) {
  // start the main process thread
}

SerialKFVio::~SerialKFVio() {
  // shut down the main process thread
}

bool SerialKFVio::addImage(const okvis::Time & /*stamp*/,
                           size_t /*cameraIndex*/, const cv::Mat & /*image*/,
                           const std::vector<cv::KeyPoint> * /*keypoints*/,
                           int /*frameIdInSource*/, bool * /*asKeyframe*/) {
  return false;
}

bool SerialKFVio::addKeypoints(const okvis::Time & /*stamp*/,
                               size_t /*cameraIndex*/,
                               const std::vector<cv::KeyPoint> & /*keypoints*/,
                               const std::vector<uint64_t> & /*landmarkIds*/,
                               const cv::Mat & /*descriptors*/,
                               bool * /*asKeyframe*/) {
  return false;
}

bool SerialKFVio::addImuMeasurement(const okvis::Time & /*stamp*/,
                                    const Eigen::Vector3d & /*alpha*/,
                                    const Eigen::Vector3d & /*omega*/) {
  return false;
}

void SerialKFVio::display() {}

void SerialKFVio::process() {
  // IMU propagation and publish poses at IMU rate in ImuConsumerLoop

  // while image
  // find the IMU canopy
  // frontend track features
  // if not initialized
  //    frontend check motion
  //    initialize the estimator
  //    continue
  // add feature tracks to the estimator
  // estimator solve and optimize
  // publish and save results
}

} // namespace swift_vio
