# Building SwiftVIO

These notes describe the **ROS 1 Noetic / C++17** core build on `main`. A fresh public CI build is
still pending. Local isolated builds of all application targets, with and without GTSAM, passed
along with all 16 focused calibration tests in each configuration.

## Sources

```bash
export SWIFT_WS="$HOME/swift_vio_ws"
mkdir -p "$SWIFT_WS/src"
cd "$SWIFT_WS"
git clone --branch main https://github.com/JzHuai0108/swift_vio.git src/swift_vio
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

### Optional GTSAM source build

The older README included a GTSAM source-build recipe. The following uses the revision and options
from the recent local build. Choose a writable dependency prefix and make sure GTSAM's own build
dependencies, including Boost, Eigen and TBB, are available.

```bash
export SWIFT_DEPS="$HOME/swift_deps"
mkdir -p "$HOME/slam_src"
git clone https://github.com/borglab/gtsam.git "$HOME/slam_src/gtsam"
git -C "$HOME/slam_src/gtsam" checkout 8c98eefb24f846267119f7f81466dd660f195b06
cmake -S "$HOME/slam_src/gtsam" -B "$HOME/slam_src/gtsam/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$SWIFT_DEPS" \
  -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
  -DGTSAM_BUILD_UNSTABLE=ON -DGTSAM_USE_SYSTEM_EIGEN=ON \
  -DGTSAM_BUILD_PYTHON=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF
cmake --build "$HOME/slam_src/gtsam/build" -j6
cmake --install "$HOME/slam_src/gtsam/build"
```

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

Set the installed libraries' actual CMake package paths if automatic discovery fails, for example
`-DCeres_DIR="$SWIFT_DEPS/lib/cmake/Ceres"`. Keep the same Eigen and glog installations visible to
Ceres, OKVIS and SwiftVIO; mixing system, custom-prefix and conda libraries can cause build or
runtime incompatibilities. In particular, an Eigen/Ceres mismatch was the reason for the custom
Eigen installation in the older Ubuntu 16 instructions.

The focused checks do not validate every optional simulation or loop-closure package. The spline
CMake/package-metadata mismatch also needs attention for a full workspace build. See the
[README bag example](../README.md#running-a-ros-1-bag) after building.

### Build options and older test suites

These options from the older README are still relevant; pass them through `catkin config
--cmake-args` when configuring the corresponding build:

- `-DDO_TIMING=ON` enables the estimator's timing instrumentation; the default is `OFF`.
- `-DUSE_SANITIZER=Address` enables AddressSanitizer for debugging. Clear it with
  `-DUSE_SANITIZER=OFF` for a normal build. Instrumentation adds overhead.
- `-DSWIFT_BUILD_CALIBRATION_TESTS=ON` builds the focused executable shown above, independently of
  the broader catkin test suite.
- `-DCATKIN_ENABLE_TESTING=ON` enables the historical `sliding_window_estimator_test` target.
  `-DBUILD_TESTS=ON` separately enables OKVIS dependency tests. These are different switches; the
  recent core build keeps both broad suites disabled.

After configuring and building the broader catkin suite, its historical entry points are:

```bash
catkin build sliding_window_estimator --catkin-make-args run_tests
# Or select tests from the built GoogleTest executable:
rosrun sliding_window_estimator sliding_window_estimator_test --gtest_filter='*Eigen*'
```

The broad suites contain legacy experiments and have not been revalidated as a whole. For example,
the GTSAM test list includes right-invariant factors whose implementation files are currently
commented out in CMake; enabling that suite can require restoring those modules first. The
historical [EuRoC smoke test](../evaluation/smoke_test.py) and [dataset evaluation
driver](../evaluation/main_evaluation.py) also remain, with their original evaluation-tool and
dataset dependencies.

### Historical setup and development notes

The [older `zed2i` README](https://github.com/JzHuai0108/swift_vio/blob/73ab41495603989174956d7811d5e03d751b526e/README.md)
contains the original ROS Kinetic/Melodic, Ubuntu 16 Eigen, and RoboStack/mamba environment recipes,
plus simulation and live-topic examples. Those environment recipes have not been revalidated for
the current `main` revision; use the Noetic instructions above for the recently checked build.
The RoboStack note's useful requirement is to build Ceres against the environment's glog and make
that same Ceres/glog installation visible to the catkin build; its machine-specific paths and CUDA
architecture are not general prerequisites.

The [development notes](Develop.md) retain QtCreator setup and debugging guidance. Their Python 2
linter installation section is historical. `CMAKE_PREFIX_PATH` must point to the same ROS overlay
and dependency prefixes in the IDE and terminal builds.
