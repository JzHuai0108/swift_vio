#ifndef CAMERAFRONTENDBASE_H
#define CAMERAFRONTENDBASE_H

#include <swift_vio/messages.h>
#include <atomic>
#include <okvis/VioParametersReader.hpp>
#include <swift_vio/MultiFrame.hpp>

namespace swift_vio {
class CameraFrontendBase {
 public:
  CameraFrontendBase(size_t numCameras) :
    numNFrames_(0), numKeyframes_(0),
    numCameras_(numCameras) {
  }

  virtual ~CameraFrontendBase() {
  }
  /// @name
  /// In the derived class, the following methods (and nothing else) have to be implemented:
  ///@{
  /**
   * @brief Detection and descriptor extraction on a per image basis.
   * @param cameraIndex   Index of camera to do detection and description.
   * @param frameOut      Multiframe containing the frames.
   *                      Resulting keypoints and descriptors are saved in here.
   * @return True if successful.
   */
  virtual bool detectAndDescribe(
      size_t cameraIndex, std::shared_ptr<MultiFrame> frameOut) = 0;

  /**
   * @brief Matching
   * @param estimator       EstimatorBase.
   * @param params          Configuration parameters.
   * @param[in, out] nframes     Multiframe including the descriptors of all the keypoints.
   * @param[out] asKeyframe Should the frame be a keyframe?
   * @return True if successful.
   */
  virtual bool dataAssociation(
      std::shared_ptr<const MultiFrame> input,
      const okvis::VioParameters & params,
      std::shared_ptr<VisualMatcherOutput> output) = 0;

  ///@}

  int numNFrames() const {
    return numNFrames_;
  }

  int numKeyframes() const {
    return numKeyframes_;
  }

  std::atomic_int numNFrames_;
  std::atomic_int numKeyframes_;

  const size_t numCameras_;   ///< Number of cameras in the configuration.
};
}  // namespace swift_vio
#endif // CAMERAFRONTENDBASE_H
