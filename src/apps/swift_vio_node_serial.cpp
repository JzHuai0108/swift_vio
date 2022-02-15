/**
 * @file   swift_vio_node_serial.cpp
 * @author Jianzhu Huai
 *
 * @brief  Run swift VIO in serial mode. Compared to swift_vio_node_synchronous,
 * this node uses a single thread.
 */
#include <iostream>

int main(int argc, char **argv) {
  int i = 0;
  while (i < 100) {
    // grab n frames of the NCameraSystem
    // grab the corresponding IMU data with an advance to compensate for
    // potential camera time delays. feed n frames to the VIO system by
    // vio.addImage feed the IMU data to the Vio system by vio.addImu

    // vio.serialProcessNFrame();
    ++i;
    std::cout << "Processing " << i
              << " th NFrame and corresponding IMU data!\n";
  }
  return 0;
}
