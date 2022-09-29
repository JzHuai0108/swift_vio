/**
 * @file loop_closure_node.cpp
 * @brief This file includes the ROS node implementation.
 * @author Jianzhu Huai
 */

#include <chrono>
#include <fstream>
#include <functional>
#include <iostream>
#include <memory>
#include <string>
#include <thread>

#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wnon-virtual-dtor"
#include <ros/ros.h>
#pragma GCC diagnostic pop

#include <image_transport/image_transport.h>
#include <glog/logging.h>

#include <csfm_msgs/QueryKeyframe.h>

#include <loop_closure/LoopClosureDetectorParams.h>
#include <loop_closure/FactoryMethods.hpp>
#include <loop_closure/LoopClosureMethod.hpp>
#include <loop_closure/LoopClosureModule.hpp>
#include <loop_closure/LoopClosureParameters.hpp>
#include <loop_closure/PgoPublisher.hpp>
#include <swift_vio/IoUtil.hpp>

DECLARE_string(output_dir);

DEFINE_string(vocabulary_path,
              "loop_closure/vocabulary/ORBvoc.yml",
              "Path to BoW vocabulary file for LoopClosureDetector module.");

void toKeyframeCppMessage(const boost::shared_ptr<const csfm_msgs::QueryKeyframe>& msg,
    swift_vio::LoopQueryKeyframeMessage* keyframeCpp) {

}

void keyframeHandler(const boost::shared_ptr<csfm_msgs::QueryKeyframe const>& msg, 
    swift_vio::LoopClosureModule& loopClosureModule) {
  std::shared_ptr<swift_vio::LoopQueryKeyframeMessage> keyframeCpp(
    new swift_vio::LoopQueryKeyframeMessage());
  toKeyframeCppMessage(msg, &(*keyframeCpp));
  loopClosureModule.push(keyframeCpp);
};

int main(int argc, char **argv) {
  google::ParseCommandLineFlags(&argc, &argv, true); // true to strip gflags
  google::InitGoogleLogging(argv[0]);
  FLAGS_logtostderr = 1;
  FLAGS_stderrthreshold = 0; // INFO: 0, WARNING: 1, ERROR: 2, FATAL: 3
  FLAGS_colorlogtostderr = 1;

  const std::string nodeName = "loop_closure_node";
  ros::init(argc, argv, nodeName);
  ros::NodeHandle nh(nodeName);

  std::string lcdConfigFilename;
  if (argc >= 2) {
    lcdConfigFilename = argv[1];
  } else {
    LOG(ERROR) << "Usage:" << argv[0] << " <config yml> [extra gflags]";
    return 1;
  }

  swift_vio::PgoPublisher pgoPublisher;
  std::shared_ptr<swift_vio::LoopClosureDetectorParams> lcParams(
      new swift_vio::LoopClosureDetectorParams());
  if (lcdConfigFilename.empty()) {
    LOG(WARNING) << "Default parameters for loop closure will be used as no "
                    "configuration filename is provided!";
  } else {
    lcParams->parseYAML(lcdConfigFilename);
  }

  std::shared_ptr<swift_vio::LoopClosureMethod> loopClosureMethod =
      swift_vio::createLoopClosureMethod(lcParams);
  Eigen::IOFormat myformat = swift_vio::kSpaceInitFmt;
  swift_vio::LoopClosureModule loopClosureModule(loopClosureMethod);
  std::string path = swift_vio::removeTrailingSlash(FLAGS_output_dir);
  pgoPublisher.setCsvFile(path + "/online_pgo.csv");
  loopClosureModule.appendStateCallback(
      std::bind(&swift_vio::PgoPublisher::csvSaveStateAsCallback, &pgoPublisher,
                std::placeholders::_1, std::placeholders::_2));

  loopClosureModule.startThreads();

  boost::function<void(const boost::shared_ptr<csfm_msgs::QueryKeyframe const>&)> callback =
      boost::bind(keyframeHandler, _1, boost::ref(loopClosureModule));
  ros::Subscriber sub_keyframe = nh.subscribe("/sliding_window_estimator/query_keyframe", 100, 
      callback);

  ros::Rate rate(20);
  while (ros::ok()) {
    ros::spinOnce();
    rate.sleep();
  }

  loopClosureModule.shutdown();
  return 0;
}
