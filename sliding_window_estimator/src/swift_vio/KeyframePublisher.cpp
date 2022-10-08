#include <swift_vio/KeyframePublisher.hpp>
#include <csfm_msgs/QueryMultiFrame.h>

#include <cv_bridge/cv_bridge.h>
#include <sensor_msgs/image_encodings.h>

namespace swift_vio {
KeyframePublisher::KeyframePublisher(ros::NodeHandle &n) : numPublishedKeyframes_(0u) {
  publisher_ = n.advertise<csfm_msgs::QueryMultiFrame>("query_keyframe", maxLoopFrameQueueSize_);
}

void toKeyframeRosMessage(const LoopQueryKeyframeMessage &message, size_t seq, csfm_msgs::QueryMultiFrame *rosMsg) {
  rosMsg->header.stamp = ros::Time(message.stamp_.sec, message.stamp_.nsec);
  rosMsg->header.frame_id = std::to_string(message.id_);
  rosMsg->myseq = seq;
  rosMsg->T_WB.pose.position.x = message.T_WB_.r().x();
  rosMsg->T_WB.pose.position.y = message.T_WB_.r().y();
  rosMsg->T_WB.pose.position.z = message.T_WB_.r().z();

  rosMsg->T_WB.pose.orientation.x = message.T_WB_.q().x();
  rosMsg->T_WB.pose.orientation.y = message.T_WB_.q().y();
  rosMsg->T_WB.pose.orientation.z = message.T_WB_.q().z();
  rosMsg->T_WB.pose.orientation.w = message.T_WB_.q().w();
  for (int i = 0; i < 6; ++i) {
    memcpy(rosMsg->T_WB.covariance.data() + i * 6,
           message.getCovariance().row(i).data(), sizeof(double) * 6);
  }
  size_t numcameras = message.nframe_->numFrames();
  rosMsg->query.resize(numcameras);
  for (size_t i = 0; i < numcameras; ++i) {
    auto &frame = rosMsg->query.at(i);

    size_t camId = i;
    frame.cameraId = camId;
    frame.stamp.sec = message.nframe_->timestamp(camId).sec;
    frame.stamp.nsec = message.nframe_->timestamp(camId).nsec;

    cv_bridge::CvImage out_msg;
    out_msg.header.stamp = frame.stamp;
    out_msg.encoding = sensor_msgs::image_encodings::TYPE_8UC1;
    out_msg.image    = message.nframe_->image(camId);
    frame.image = *out_msg.toImageMsg();

    frame.keypointList;
    frame.descriptors;
  }

  rosMsg->system;
  rosMsg->odometryConstraintList;
}

void KeyframePublisher::publish(const LoopQueryKeyframeMessage &message) const {
  boost::shared_ptr<csfm_msgs::QueryMultiFrame> keyframeMsg(
      new csfm_msgs::QueryMultiFrame());
  ++numPublishedKeyframes_;
  toKeyframeRosMessage(message, numPublishedKeyframes_, keyframeMsg.get());
  publisher_.publish(keyframeMsg);
}

} // namespace swift_vio
