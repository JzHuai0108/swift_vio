# Building SwiftVIO

These notes describe the recent **ROS 1 Noetic / C++17** core build. A fresh public CI build is still pending. Use a SwiftVIO revision containing these instructions; the maintainer's current release work is on `test_imu`.

## Sources

```bash
export SWIFT_WS="$HOME/swift_vio_ws"
mkdir -p "$SWIFT_WS/src"
cd "$SWIFT_WS"
git clone https://github.com/JzHuai0108/swift_vio.git src/swift_vio
# Check out the intended SwiftVIO release revision before proceeding.
wstool init src
wstool merge -t src src/swift_vio/sliding_window_estimator/dependencies.rosinstall
# Optional loop closure:
# wstool merge -t src src/swift_vio/loop_closure/dependencies.rosinstall
wstool update -t src
```

The OKVIS manifest now pins the committed calibration/integration fixes; no local patch step is needed. Publish the local BSD metadata updates in `vio_common` and `csfm_msgs` and update their pins before making a release. See [dependencies](DEPENDENCY_AUDIT.md).

## External libraries

Install ROS development dependencies (catkin tools, messages, cv_bridge, image transport, tf, PCL integration and gps_common), Eigen, OpenCV, Boost, glog/gflags, SuiteSparse and GoogleTest. Build/install these external libraries into a discoverable prefix such as `SWIFT_DEPS`:

| Library | Recent tested version/revision |
| --- | --- |
| Ceres | [2.1.0](https://github.com/ceres-solver/ceres-solver/tree/2.1.0) |
| GTSAM (optional) | [`8c98eefb24f846267119f7f81466dd660f195b06`](https://github.com/borglab/gtsam/tree/8c98eefb24f846267119f7f81466dd660f195b06), including **gtsam_unstable** |
| OpenGV | [`306a54e6c6b94e2048f820cdf77ef5281d4b48ad`](https://github.com/laurentkneip/opengv/tree/306a54e6c6b94e2048f820cdf77ef5281d4b48ad) |
| BRISK | 2.0.5; archive in the pinned OKVIS fork, `external_libs/brisk-2.0.5.zip` |
| Sophus | Revision pinned in the estimator manifest |

## Build and focused checks

GTSAM is discovered optionally. If either GTSAM or `gtsam_unstable` (or their exported targets)
is missing, CMake skips the GTSAM research sources, tests and `propag_by_preint` application.
The filter and Ceres-based `SlidingWindowSmoother` do not require GTSAM. To skip discovery even
when it is installed, add `-DCMAKE_DISABLE_FIND_PACKAGE_GTSAM=ON` to the CMake arguments below;
use `OFF` to restore automatic discovery. GTSAM-backed fixed-lag estimators remain historical
research code and are not enabled by the synchronous node's current backend factory.

With the external libraries already installed:

```bash
source /opt/ros/noetic/setup.bash
export SWIFT_DEPS="$HOME/swift_deps"
export CMAKE_PREFIX_PATH="$SWIFT_DEPS:${CMAKE_PREFIX_PATH}"
cd "$SWIFT_WS"
catkin init
catkin config --extend /opt/ros/noetic --merge-devel --cmake-args \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DCATKIN_ENABLE_TESTING=OFF \
  -DBUILD_APPS=OFF -DSWIFT_BUILD_CALIBRATION_TESTS=ON \
  -DUSE_SYSTEM_CERES=ON -DUSE_SYSTEM_BRISK=ON -DUSE_SYSTEM_OPENGV=ON \
  -Dokvis_DIR="$SWIFT_WS/devel/lib/CMake/okvis"
catkin build --no-deps -j6 -p2 \
  catkin_simple csfm_msgs vio_common okvis sliding_window_estimator
source devel/setup.bash
devel/lib/sliding_window_estimator/swift_vio_calibration_test
```

Set the installed libraries' actual CMake package paths if automatic discovery fails. Sixteen focused calibration/integration checks passed in the recent local build; this does not validate every optional simulation or loop-closure package. The current spline CMake/package-metadata mismatch also needs attention for a full workspace build. See the [README bag example](../README.md#running-a-ros-1-bag) after building.
