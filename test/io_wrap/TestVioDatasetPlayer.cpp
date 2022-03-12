
#include <gtest/gtest.h>
#include <iostream>
#include <thread>

#include <okvis/Parameters.hpp>
#include "../test/swift_vio/MockVioSystem.hpp"
#include "io_wrap/Player.hpp"

TEST(Player, removeTrailingSlash) {
  std::string path1 = "/a/b";
  ASSERT_EQ(path1, swift_vio::removeTrailingSlash(path1));
  std::string path2 = "/a/b/";
  ASSERT_EQ("/a/b", swift_vio::removeTrailingSlash(path2));
  std::string path3 = "/a\\b\\";
  ASSERT_EQ("/a\\b", swift_vio::removeTrailingSlash(path3));
  std::string path4 = "/a/b//";
  ASSERT_EQ("/a/b", swift_vio::removeTrailingSlash(path4));
}

TEST(Player, VioDatasetPlayer) {
  std::shared_ptr<swift_vio::VioSystemBase> mvi(new swift_vio::MockVioSystem());
  okvis::VioParameters parameters;

  swift_vio::InputData input;
  swift_vio::InitialNavState initialState;
  swift_vio::FrontendOptions frontendOptions;
  okvis::SensorsInformation sensors_information;

  input.videoFile = "";
  input.timeFile = "";
  input.imageFolder = "";
  input.imuFile = "";

  frontendOptions.useMedianFilter = false;

  sensors_information.cameraRate = 20;
  sensors_information.imageDelay = 10;

  parameters.input = input;
  parameters.initialState = initialState;
  parameters.frontendOptions = frontendOptions;
  parameters.sensors_information = sensors_information;

  //  ros::NodeHandle nh("player_node");
  ros::Time::init();
  swift_vio::Player player(mvi, parameters);
  std::thread playerThread(&swift_vio::Player::Run, std::ref(player));
  playerThread.join();

  std::this_thread::sleep_for(std::chrono::seconds(2));
  std::cout << "finished processing the dataset at " << std::endl;
}

TEST(Player, parseCommaSeparatedTopics) {
  {
    std::string topics = "/cam0/image_raw,/cam1/image_raw";
    std::vector<std::string> expected_list{"/cam0/image_raw",
                                           "/cam1/image_raw"};
    std::vector<std::string> topic_list =
        swift_vio::parseCommaSeparatedTopics(topics);
    for (size_t i = 0; i < expected_list.size(); ++i) {
      EXPECT_EQ(expected_list[i], topic_list[i]);
    }
  }
  {
    std::string topics = "/cam0/image_raw,";
    std::vector<std::string> expected_list{"/cam0/image_raw"};
    std::vector<std::string> topic_list =
        swift_vio::parseCommaSeparatedTopics(topics);
    for (size_t i = 0; i < expected_list.size(); ++i) {
      EXPECT_EQ(expected_list[i], topic_list[i]);
    }
  }
}
