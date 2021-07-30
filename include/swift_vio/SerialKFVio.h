#ifndef SWIFT_VIO_SERIAL_KF_VIO_H
#define SWIFT_VIO_SERIAL_KF_VIO_H

#include <okvis/VioInterface.hpp>
#include <okvis/Parameters.hpp>

namespace swift_vio {
class SerialKFVio final : public okvis::VioInterface {
public:
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW
  SerialKFVio(const okvis::VioParameters& parameters);

  virtual ~SerialKFVio();

  bool addImage(const okvis::Time &stamp, size_t cameraIndex,
                const cv::Mat &image,
                const std::vector<cv::KeyPoint> *keypoints = 0,
                int frameIdInSource = -1, bool *asKeyframe = 0) final;

  bool addKeypoints(const okvis::Time &stamp, size_t cameraIndex,
                    const std::vector<cv::KeyPoint> &keypoints,
                    const std::vector<uint64_t> &landmarkIds,
                    const cv::Mat &descriptors = cv::Mat(),
                    bool *asKeyframe = 0) final;

  bool addImuMeasurement(const okvis::Time &stamp, const Eigen::Vector3d &alpha,
                         const Eigen::Vector3d &omega) final;

  void display() final;

  void process();
};
} // namespace swift_vio
#endif // SWIFT_VIO_SERIAL_KF_VIO_H
