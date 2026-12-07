# Build

ROS 1 Noetic, C++17. See [dependencies](dependency.md) and the [bag example](../README.md#running-a-ros-1-bag).

## Sources

```bash
export SWIFT_WS="$HOME/swift_vio_ws"
export SWIFT_DEPS="$HOME/swift_deps"
mkdir -p "$SWIFT_WS/src"
cd "$SWIFT_WS"
git clone --branch main https://github.com/JzHuai0108/swift_vio.git src/swift_vio
wstool init src
wstool merge -t src src/swift_vio/sliding_window_estimator/dependencies.rosinstall
wstool update -t src
```

## External libraries

Install ROS development packages, Eigen, OpenCV, Boost, glog/gflags, SuiteSparse, TBB and GoogleTest.
Install the following libraries under `SWIFT_DEPS`:

| Library | Version |
| --- | --- |
| Ceres | 2.1.0 |
| OpenGV | `306a54e6c6b94e2048f820cdf77ef5281d4b48ad` |
| BRISK | 2.0.5, bundled in `src/okvis/external_libs/brisk-2.0.5.zip` |
| Sophus | Revision in the estimator manifest |

## Estimator

```bash
source /opt/ros/noetic/setup.bash
export CMAKE_PREFIX_PATH="$SWIFT_DEPS:${CMAKE_PREFIX_PATH}"
export LD_LIBRARY_PATH="$SWIFT_DEPS/lib:${LD_LIBRARY_PATH:-}"
cd "$SWIFT_WS"
catkin init
catkin config --extend /opt/ros/noetic --merge-devel --cmake-args \
  -DCMAKE_BUILD_TYPE=Release -DBUILD_TESTS=OFF -DCATKIN_ENABLE_TESTING=OFF \
  -DBUILD_APPS=OFF -DSWIFT_BUILD_CALIBRATION_TESTS=ON \
  -DUSE_SYSTEM_CERES=ON -DUSE_SYSTEM_BRISK=ON -DUSE_SYSTEM_OPENGV=ON \
  -DCeres_DIR="$SWIFT_DEPS/lib/cmake/Ceres" \
  -Dbrisk_DIR="$SWIFT_DEPS/lib/CMake/brisk" \
  -Dopengv_DIR="$SWIFT_DEPS/lib/CMake/opengv" \
  -DSophus_DIR="$SWIFT_DEPS/lib/cmake/Sophus" \
  -Dokvis_DIR="$SWIFT_WS/devel/lib/CMake/okvis"
catkin build --no-deps -j6 -p2 \
  catkin_simple csfm_msgs vio_common okvis sliding_window_estimator
source devel/setup.bash
devel/lib/sliding_window_estimator/swift_vio_calibration_test
```

Use consistent Eigen, Ceres and glog installations across the workspace.

## GTSAM (optional)

Build GTSAM and `gtsam_unstable` together for loop closure or GTSAM research targets:

```bash
mkdir -p "$HOME/slam_src"
git clone https://github.com/borglab/gtsam.git "$HOME/slam_src/gtsam"
git -C "$HOME/slam_src/gtsam" checkout 8c98eefb24f846267119f7f81466dd660f195b06
cmake -S "$HOME/slam_src/gtsam" -B "$HOME/slam_src/gtsam/build" \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$SWIFT_DEPS" \
  -DGTSAM_BUILD_UNSTABLE=ON -DGTSAM_USE_SYSTEM_EIGEN=ON \
  -DGTSAM_BUILD_TESTS=OFF -DGTSAM_BUILD_EXAMPLES_ALWAYS=OFF \
  -DGTSAM_BUILD_PYTHON=OFF -DGTSAM_BUILD_WITH_MARCH_NATIVE=OFF
cmake --build "$HOME/slam_src/gtsam/build" -j6
cmake --install "$HOME/slam_src/gtsam/build"
export GTSAM_DIR="$SWIFT_DEPS/lib/cmake/GTSAM"
export GTSAM_UNSTABLE_DIR="$SWIFT_DEPS/lib/cmake/GTSAM_UNSTABLE"
catkin config --append-args --cmake-args \
  -DCMAKE_DISABLE_FIND_PACKAGE_GTSAM=OFF \
  -DGTSAM_DIR="$GTSAM_DIR" -DGTSAM_UNSTABLE_DIR="$GTSAM_UNSTABLE_DIR"
```

## Loop closure

After installing GTSAM, fetch and build the loop-closure dependencies:

```bash
cd "$SWIFT_WS"
wstool merge -t src src/swift_vio/loop_closure/dependencies.rosinstall
wstool update -t src
cmake -S src/kimera_rpgo -B build-kimera \
  -DCMAKE_BUILD_TYPE=Release -DCMAKE_INSTALL_PREFIX="$SWIFT_DEPS" \
  -DGTSAM_DIR="$GTSAM_DIR" -DGTSAM_UNSTABLE_DIR="$GTSAM_UNSTABLE_DIR" \
  -DGTSAM_BUILD_TESTS=OFF
cmake --build build-kimera --target KimeraRPGO -j6
cmake --install build-kimera
catkin config --append-args --cmake-args \
  -DKimeraRPGO_DIR="$SWIFT_DEPS/lib/cmake/KimeraRPGO"
catkin build --no-deps dbow2 loop_closure_module
```

Both projects check that the GTSAM packages come from one installation. Rebuild Kimera-RPGO after
changing GTSAM. Supply the ORB vocabulary at `src/swift_vio/loop_closure/vocabulary/ORBvoc.yml`.

## Spline simulations

```bash
catkin config --skiplist ceres_bridge
catkin build bsplines sliding_window_estimator
```

## Options

- `-DCMAKE_DISABLE_FIND_PACKAGE_GTSAM=ON`: core build with GTSAM discovery disabled.
- `-DDO_TIMING=ON`: timing instrumentation.
- `-DUSE_SANITIZER=Address`: AddressSanitizer.
- `-DSWIFT_BUILD_CALIBRATION_TESTS=ON`: focused core tests.
- `-DCATKIN_ENABLE_TESTING=ON`: legacy package tests; image/GUI fixtures need their data and display.

## Dependency revisions

Manifest `version:` fields select revisions; `src/.rosinstall` stores the workspace selection.
Catkin builds the checked-out files. Record each repository's `HEAD` and local patches with build results.
