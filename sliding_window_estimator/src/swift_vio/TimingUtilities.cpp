#include "swift_vio/TimingUtilities.h"
#include <cmath>

namespace swift_vio {
TimingUtilities::TimingUtilities() {}

okvis::Time
TimingUtilities::computeImuDataWaitUntilTime(std::shared_ptr<const CameraRig> cameraSystem,
                            ConstMultiFramePtr frame,
                            okvis::Duration temporal_overlap) {
  okvis::Time latestFrameTime(0);
  for (size_t i = 0u; i < cameraSystem->numCameras(); ++i) {
    latestFrameTime =
        std::max(latestFrameTime,
                 frame->timestamp(i) +
                     okvis::Duration(
                         cameraSystem->getImageDelay(i) +
                         std::abs(cameraSystem->getReadoutTime(i)) * 0.5));
  }
  return latestFrameTime + temporal_overlap;
}

okvis::Time TimingUtilities::computeStateTimestamp(const CameraRig &cameraSystem,
                                  ConstMultiFramePtr frame) {
  std::vector<double> delays(cameraSystem.numCameras());
  for (size_t i = 0; i < delays.size(); ++i) delays[i] = cameraSystem.getImageDelay(i);
  return computeStateTimestamp(delays, frame);
}

okvis::Time TimingUtilities::computeStateTimestamp(const std::vector<double> &cameraDelays,
                                                  ConstMultiFramePtr frame) {
  CHECK_EQ(cameraDelays.size(), frame->numFrames());
  CHECK(!cameraDelays.empty());
  std::vector<okvis::Duration> predictedMidRowTimes(cameraDelays.size());
  for (size_t i = 0u; i < cameraDelays.size(); ++i) {
    predictedMidRowTimes[i] = frame->timestamp(i) - frame->timestamp(0) +
                              okvis::Duration(cameraDelays[i]);
  }

  okvis::Duration cumDuration = predictedMidRowTimes[0];
  for (size_t i = 1u; i < cameraDelays.size(); ++i) {
    cumDuration += predictedMidRowTimes[i];
  }
  okvis::Duration delta;
  delta.fromNSec(cumDuration.toNSec() / static_cast<int64_t>(cameraDelays.size()));
  return frame->timestamp(0) + delta;
}
}  // namespace swift_vio
