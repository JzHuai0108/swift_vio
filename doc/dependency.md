# Dependencies

Source URLs and revisions: [estimator manifest](../sliding_window_estimator/dependencies.rosinstall)
and [loop-closure manifest](../loop_closure/dependencies.rosinstall). Installation: [build guide](build.md).

| Package | Source | License / use |
| --- | --- | --- |
| OKVIS fork | [JzHuai0108/okvis](https://github.com/JzHuai0108/okvis) | BSD 3-clause; shared estimator and geometry utilities |
| vio_common | [JzHuai0108/vio_common](https://github.com/JzHuai0108/vio_common) | BSD 3-clause |
| csfm_msgs | [JzHuai0108/csfm_msgs](https://github.com/JzHuai0108/csfm_msgs) | BSD; ROS messages |
| Sophus | [JzHuai0108/Sophus](https://github.com/JzHuai0108/Sophus) | MIT |
| Kimera-RPGO | [JzHuai0108/Kimera-RPGO](https://github.com/JzHuai0108/Kimera-RPGO) | BSD 2-clause; loop closure |
| DBoW2 | [dorian3d/DBoW2](https://github.com/dorian3d/DBoW2) | BSD with attribution terms; loop closure |
| lie_splines | [JzHuai0108/lie_splines](https://github.com/JzHuai0108/lie_splines) | MIT/BSD; simulations |
| catkin_simple / schweizer_messer | [catkin_simple](https://github.com/catkin/catkin_simple), [schweizer_messer](https://github.com/ethz-asl/schweizer_messer) | BSD-family |
| Ceres / GTSAM / OpenGV / BRISK | [Ceres](https://github.com/ceres-solver/ceres-solver), [GTSAM](https://github.com/borglab/gtsam), [OpenGV](https://github.com/laurentkneip/opengv), [BRISK](https://github.com/ethz-asl/ethzasl_brisk) | BSD-family; retain third-party notices |

System dependencies: ROS 1 Noetic, Eigen, OpenCV, Boost, glog/gflags, SuiteSparse, TBB, and GoogleTest.
Their component licenses apply; SuiteSparse includes LGPL/GPL components.

- **GTSAM:** optional for estimator research targets; required with `gtsam_unstable` for loop closure.
  Use the same installation for SwiftVIO and Kimera-RPGO.
- **Splines:** SwiftVIO uses `bsplines`, `sparse_block_matrix`, and Schweizer Messer packages.
  Exclude `ceres_bridge` when building just these [simulation dependencies](build.md#spline-simulations).
- **Loop closure:** builds independently of the estimator. Shared `swift_vio/...` helpers come from
  the OKVIS fork; runtime keyframe messages use `csfm_msgs`.

The separately downloaded ORB-SLAM2 vocabulary carries [GPL notices](../loop_closure/vocabulary/LICENSE.txt).
