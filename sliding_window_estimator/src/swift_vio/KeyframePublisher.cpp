#include <swift_vio/KeyframePublisher.hpp>
#include <csfm_msgs/QueryKeyframe.h>

namespace swift_vio {
KeyframePublisher::KeyframePublisher(ros::NodeHandle &n) {
  publisher_ = n.advertise<csfm_msgs::QueryKeyframe>("query_keyframe", maxLoopFrameQueueSize_);
}

void toKeyframeRosMessage(const LoopQueryKeyframeMessage &message, csfm_msgs::QueryKeyframe *rosMsg) {

}

void KeyframePublisher::publish(const LoopQueryKeyframeMessage &message) const {
  boost::shared_ptr<csfm_msgs::QueryKeyframe> keyframeMsg(
      new csfm_msgs::QueryKeyframe());
  toKeyframeRosMessage(message, &(*keyframeMsg));
  publisher_.publish(keyframeMsg);
}

} // namespace swift_vio