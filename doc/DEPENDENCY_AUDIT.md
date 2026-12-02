# Dependencies and licensing

SwiftVIO's offline ROS 1 estimator uses publicly accessible source dependencies. The recent core build does not require the proprietary ZED SDK or MATLAB. MATLAB is needed only for optional MATLAB research scripts; device acquisition interfaces have separate requirements.

| Dependency | Public source | License notes |
| --- | --- | --- |
| OKVIS fork | [JzHuai0108/okvis](https://github.com/JzHuai0108/okvis) | BSD 3-clause; use the pinned fork with the calibration/integration fixes. |
| vio_common | [JzHuai0108/vio_common](https://github.com/JzHuai0108/vio_common) | Local license file and package declaration now agree on BSD. Publish a matching dependency revision before updating the pin. |
| csfm_msgs | [Bitbucket JzHuai0108/csfm_msgs](https://bitbucket.org/JzHuai0108/csfm_msgs) | Local BSD license text and package declaration are present. Publish a matching dependency revision before updating the pin. |
| Sophus fork | [JzHuai0108/Sophus](https://github.com/JzHuai0108/Sophus) | MIT. |
| Kimera-RPGO fork | [JzHuai0108/Kimera-RPGO](https://github.com/JzHuai0108/Kimera-RPGO) | BSD 2-clause; optional loop closure. |
| lie_splines | [Bitbucket JzHuai0108/lie_splines](https://bitbucket.org/JzHuai0108/lie_splines) | MIT at the top level; BSD notices in constituent packages. |
| catkin_simple / schweizer_messer | [catkin_simple](https://github.com/catkin/catkin_simple), [schweizer_messer](https://github.com/ethz-asl/schweizer_messer) | BSD-family declarations/notices. |
| Ceres / GTSAM / OpenGV / BRISK | [Ceres](https://github.com/ceres-solver/ceres-solver), [GTSAM](https://github.com/borglab/gtsam), [OpenGV](https://github.com/laurentkneip/opengv), [BRISK](https://github.com/ethz-asl/ethzasl_brisk) | BSD-family core licenses; preserve their third-party notices. |
| DBoW2 | [dorian3d/DBoW2](https://github.com/dorian3d/DBoW2) | BSD plus upstream attribution terms; optional loop closure. |
| Eigen / OpenCV / Boost / glog / gflags / GoogleTest | Their public upstream distributions | MPL2, BSD/Apache2, Boost and BSD-family licenses, depending on component/version. |
| SuiteSparse / ROS / PCL integration | Their public upstream distributions | Component-specific licenses; SuiteSparse includes LGPL/GPL components. Record the libraries actually redistributed. |

The estimator and loop-closure [HTTPS manifests](../sliding_window_estimator/dependencies.rosinstall) pin custom forks. The current `vio_common`/`csfm_msgs` pins precede the local BSD metadata fixes; do not assume a fresh checkout already includes those edits. GTSAM is optional: its research sources/tests and `propag_by_preint` application require both GTSAM and `gtsam_unstable` with exported targets. Its historical fixed-lag backends are separate from the Ceres-based `SlidingWindowSmoother`; the filter and Ceres smoother build without GTSAM. Use `-DCMAKE_DISABLE_FIND_PACKAGE_GTSAM=ON` to skip discovery explicitly. GTSAM is therefore not declared as a mandatory ROS package dependency. Spline simulations are optional in CMake but remain declared in historical package metadata.

The optional ORB-SLAM2 vocabulary has [separate GPL notices](../loop_closure/vocabulary/LICENSE.txt). Its large vocabulary files are ignored by Git and downloaded separately; SwiftVIO's BSD license does not replace their license.

Before a release, publish matching dependency revisions, pin remaining branch-based helpers, run a clean public build/CI job, and preserve upstream notices. See [build notes](PUBLIC_BUILD.md). Dataset-processing logs and access-check dumps are deliberately kept outside this repository.
