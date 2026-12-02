# SwiftVIO

**Sliding WIndow FilTers for Visual–Inertial Odometry**

SwiftVIO is a research codebase for visual–inertial odometry and related SLAM experiments. It brings
together a keyframe-based sliding-window filter, an OKVIS-derived optimization-based smoother, and
camera/IMU calibration research.

## A note from the maintainer

I am **Jianzhu Huai**. I have maintained this codebase since my doctoral studies at **The Ohio State
University**. It has grown alongside my thesis work [1], the MARS logger paper [2], rolling-shutter
readout calibration [3], the AAAI consistency-analysis paper [4], continuous-time rolling-shutter
camera–IMU calibration in IEEE Sensors Journal [5], the SwiftVIO work published in IEEE Transactions
on Robotics [6], and the SNAIL Radar benchmark [7].

I postponed opening this repository because I was worried about maintenance commitments and the work
needed to tidy up a research codebase. Maintenance has fallen behind. Some publication-specific
modules may no longer work as described in the papers without restoring their historical
dependencies, configurations, and data.

As the maintainer, I stand behind this historical statement: **the codebase contained the code
necessary to reproduce the VIO/SLAM results reported in these papers at the time they were
published.** This does not mean that today's checkout reproduces every paper unchanged, or that
every companion experiment is a supported entry point in this repository.

With the arrival of AI agents, I would like to share this work so that researchers, developers, and
AI-assisted tools can draw inspiration from our previous research. Please examine the assumptions,
preserve attribution, and verify experimental results when building on it. Reproducible bug reports,
documentation improvements, and carefully checked contributions are welcome.

## What is implemented

- **Monocular + IMU, stereo + IMU, and multiple-camera + IMU configurations.** Camera states and
  observation handling are indexed by camera; recent SNAIL experiments exercise the stereo
  configuration, but we have done tests with multiple cameras as shown in the [youtube
  video](https://www.youtube.com/watch?v=5q5tZYWdxsc).
- **Per-camera calibration states:** projection intrinsics (focal length and principal point), lens
  distortion, extrinsics, camera–IMU time offset, and rolling-shutter frame readout time. Both the
  filter and smoother include intrinsic/distortion parameter blocks and Jacobians. The
  representation and calibration noise/prior settings determine which parameters are fixed or
  estimated; the recent SNAIL runs fix intrinsics, distortion, extrinsics and readout. Additional
  IMU-calibration research paths are also present; their coverage differs between backends.
- **`SlidingWindowFilter`:** the keyframe-based structureless sliding-window filter described in the
  T-RO paper [6], combining structureless measurements with persistent state/landmark information.
- **`SlidingWindowSmoother`:** an optimization-based keyframe smoother derived from OKVIS, extended
  here with per-camera time-offset and readout-time estimation alongside camera-extrinsic
  calibration. It is a research implementation and has received less testing than the filter. Recent
  SNAIL trials also show that it can be more sensitive to initialization.
- **Discrete-time batch visual–inertial calibration:**
  [ViBundleAdjustment](sliding_window_estimator/include/swift_vio/ViBundleAdjustment.h), with the
  [vi_bundle_adjustment application](sliding_window_estimator/src/apps/vi_bundle_adjustment.cpp),
  uses Ceres to optimize a trajectory represented by discrete poses/velocities/biases together with
  per-camera extrinsics, time offsets and readout times. It consumes initialized trajectory,
  landmark observations and IMU data in maplab CSV format, including calibration-target experiments.
  Intrinsic/distortion optimization is available through `VisualInertialBAOptions`; the supplied
  application keeps intrinsics fixed by default. This historical research entry point needs
  configuration maintenance and has not been validated in the recent SNAIL tests.
- **Related research modules:** loop closure and pose-graph tooling, simulations, and historical
  OKVIS/GTSAM/right-invariant estimator experiments. Their presence does not imply that every legacy
  backend is selectable through the current synchronous node; its main backend factory selects the
  filter or the smoother.

Implementation entry points include [the backend
factory](sliding_window_estimator/src/swift_vio/VioFactoryMethods.cpp), [the
filter](sliding_window_estimator/src/swift_vio/SlidingWindowFilter.cpp), [the
smoother](sliding_window_estimator/src/swift_vio/SlidingWindowSmoother.cpp), and [the calibration
parameter blocks](sliding_window_estimator/src/swift_vio/EstimationHelper.cpp).

Calibration requires informative motion. Enabling a parameter does not make it observable: planar or
weakly excited motion can leave extrinsics and temporal parameters poorly constrained. Fixing
independently known geometry/readout time is often a useful controlled experiment.

## Related open VIO projects

These capabilities overlap with other open systems.

| Project | Relevant approach and capabilities |
| --- | --- |
| [OKVIS](https://github.com/ethz-asl/okvis) | Keyframe-based nonlinear visual–inertial optimization; the architectural foundation for much of this repository. The original implementation already has camera-extrinsic calibration options. SwiftVIO's smoother adds temporal/readout calibration to that lineage. |
| [OpenVINS](https://github.com/rpng/open_vins) | An MSCKF-based estimator with monocular, stereo and multi-camera support and online spatial, intrinsic and camera–IMU temporal calibration. Its inspected state has one shared camera–IMU time-offset scalar, alongside per-camera extrinsics/intrinsics. SwiftVIO instead has per-camera delay and rolling-shutter readout states. |
| [VINS-Mono](https://github.com/HKUST-Aerial-Robotics/VINS-Mono) | Monocular nonlinear optimization with online extrinsic/time-offset calibration and rolling-shutter support. Its documented rolling-shutter configuration supplies the readout time. See VINS-Fusion for the related stereo implementation. |
| [Ctrl-VIO](https://github.com/APRIL-ZJU/Ctrl-VIO) | A continuous-time B-spline VIO system that also estimates rolling-shutter line delay. Its trajectory representation differs from SwiftVIO's discrete keyframe filter/smoother. |

The comparison follows the projects' own documentation and source as checked on **2026-12-02**:
[OpenVINS features](https://github.com/rpng/open_vins/blob/master/ReadMe.md), [VINS-Mono
temporal/rolling-shutter
configuration](https://github.com/HKUST-Aerial-Robotics/VINS-Mono#5-run-with-your-device), and
[Ctrl-VIO](https://github.com/APRIL-ZJU/Ctrl-VIO#readme). Please consult those projects for their
current scope and supported configurations.

**Temporal-model comparison with OpenVINS.** Both use the additive convention `t_imu = t_camera +
td`; their offset signs are the same. SwiftVIO's `td` refers to the middle row under its
rolling-shutter model. OpenVINS stores camera-clock clone timestamps, shifts the IMU propagation
interval using its shared offset, and includes angular-velocity/velocity time-offset Jacobians when
augmenting clone covariance. SwiftVIO keeps nominal state epochs fixed in the IMU timeline and
evaluates per-camera row observation times relative to those epochs, with delay/readout derivatives
in the observation factors. These are different state/linearization choices; I personally feel our approach is easier to understand. See OpenVINS [state
definition](https://github.com/rpng/open_vins/blob/master/ov_msckf/src/state/State.h),
[propagation](https://github.com/rpng/open_vins/blob/master/ov_msckf/src/state/Propagator.cpp) and
[clone
augmentation](https://github.com/rpng/open_vins/blob/master/ov_msckf/src/state/StateHelper.cpp), and
SwiftVIO's [state epochs](sliding_window_estimator/src/swift_vio/TimingUtilities.cpp) and
[camera-parameter handling](sliding_window_estimator/src/swift_vio/EstimationHelper.cpp).

## Build status and dependencies

The recent local build uses **ROS 1 Noetic, C++17, Ceres 2.1.0, GTSAM including `gtsam_unstable`,
OpenGV, BRISK 2.0.5, Sophus, Eigen, OpenCV, glog/gflags and ROS dependencies**. Algorithmically, the
historical GTSAM [`FixedLagSmoother`](sliding_window_estimator/src/gtsam/FixedLagSmoother.cpp) and
[`RiFixedLagSmoother`](sliding_window_estimator/src/gtsam/RiFixedLagSmoother.cpp) are distinct from
the Ceres-based `SlidingWindowSmoother`. The [common-library
build](sliding_window_estimator/CMakeLists.txt) now discovers GTSAM optionally: its research
modules, tests and `propag_by_preint` application are enabled only when both GTSAM and
`gtsam_unstable` export their expected targets. The filter and Ceres smoother can build without
them. Set `-DCMAKE_DISABLE_FIND_PACKAGE_GTSAM=ON` to explicitly skip GTSAM discovery. B-spline
simulation packages are optional in CMake but remain listed in historical package manifests.

See the [dependency notes](doc/DEPENDENCY_AUDIT.md) and [build instructions](doc/PUBLIC_BUILD.md).
The dependency manifests now use anonymous HTTPS URLs and verified revisions for the custom forks:

- [Estimator dependencies](sliding_window_estimator/dependencies.rosinstall)
- [Loop-closure dependencies](loop_closure/dependencies.rosinstall)

Historical configurations and research modules may require additional dependencies; see the build
notes for the currently tested core targets.

### Running a ROS 1 bag

After building and sourcing the workspace, a typical synchronous invocation is:

```bash
source "$SWIFT_WS/devel/setup.bash"
rosrun sliding_window_estimator swift_vio_node_synchronous \
  "$SWIFT_WS/src/swift_vio/sliding_window_estimator/config/zed2/config_zed2_shared_clock_640.yaml" \
  --bagname=/path/to/calibration.bag \
  --camera_topics=/zed2i/zed_node/left_raw/image_raw_gray/compressed,/zed2i/zed_node/right_raw/image_raw_gray/compressed \
  --imu_topic=/zed2i/zed_node/imu/data \
  --imu_lookahead_s=0.5 --temporal_imu_data_overlap_s=0.2 \
  --loopclosure=false --dump_output_option=3 --output_dir=/path/to/fresh_output
```

This particular calibration file is for the SNAIL camera, **serial 31461455 at 640×360**. It is not
a generic ZED calibration. Supply the correct intrinsics, distortion, transforms, readout and topics
for your own sensor.

Select `SlidingWindowFilter` or `SlidingWindowSmoother` under `optimization.algorithm`. The smoother
uses `VioInitializer`; initializing it from `ImuInitializer` is not supported by the current
implementation. Calibration values in example files are initial conditions/configuration, not
automatically approved corrections for a dataset.

### Timestamp convention

For the recent rolling-shutter factors, the row time is modeled as:

```text
t_row = image_header_time + image_delay
        + image_readout_time * (row / image_height - 0.5)
```

Times are in seconds. `image_delay` is added to camera time to express the row exposure in the input
IMU clock. Check the sensor's exposure/timestamp convention before interpreting a fitted delay as
hardware latency. A shared SDK clock does not undo timestamp changes introduced by later dataset
processing.

For the SNAIL ZED image overhaul, the preparation policy is **zero additional camera–IMU timestamp
correction**: apply the same IMU-derived clock mapping and IMU-to-INS shift to all raw ZED
measurement headers, preserving their SDK-relative timing. VIO camera-delay estimation is optional
research diagnostics and is not required for this policy. The timing plots below show
estimator/model residuals, not camera corrections applied by the overhaul.

## SNAIL Radar trajectory examples

These are stereo `SlidingWindowFilter` results with fixed camera geometry and nominal 14.4 ms
readout, estimated camera delays, and loop closure disabled. The full reference trajectories are
converted from the XT32 LiDAR origin to the ZED IMU origin using each sequence's extrinsics. We
interpolate reference poses at the CSV state timestamps, then fit one rigid **SE(3)** transform over
all matched 3D positions. Scale remains **1** and timestamps remain unchanged.

![Six SNAIL Radar trajectories aligned to their full references with SE(3)](doc/images/snail_representative_trajectories.png)

<!-- snail-table:start -->
| Platform | Sequence | Reference length (km) | 3D position RMSE (m) |
| --- | --- | ---: | ---: |
| Handheld | 20230920/data1 | 0.08 | 2.28 |
| Handheld | 20230921/data3 | 2.03 | 257.24 |
| Ebike | 20231105_aft/data2 | 0.17 | 1.07 |
| Ebike | 20231105/data2 | 2.03 | 22.80 |
| SUV | 20240123/data3 | 2.23 | 36.77 |
| SUV | 20231208/data5 | 4.61 | 157.44 |
<!-- snail-table:end -->

The six examples cover two routes per platform, selected by route length and recording-date
diversity. They include a challenging handheld run with substantial drift.
These figures use existing SNAIL calibration runs with raw-image refreshes and retained released IMU
timestamps.

The [PDF figure](doc/images/snail_representative_trajectories.pdf) accompanies the overview. Regenerate it
from the included data with:

```bash
python3 tools/python/plot_snail_readme.py
```

To evaluate all sequences from the local dataset and refresh the six examples:

```bash
python3 tools/python/plot_snail_readme.py \
  --dataset-root /path/to/SNAILRadar \
  --batch /path/to/image_overhaul_20261201 \
  --output /path/to/trajectory_review --publish-readme
```

All-sequence plots and detailed reports go to `--output`; only the representative figure/data enter
this repository. Plotting dependencies are NumPy, SciPy and Matplotlib.

### Camera timing example: 20240123/data3

![Camera-delay, stereo-disagreement and speed diagnostics](doc/images/snail_20240123_data3_timing.png)

The approximately 75 ms fitted values are residuals in the processed input timeline. Agreement
between seeds or cameras measures consistency.

### Videos

- [Keyframe-based sliding-window filter with full
  self-calibration](https://www.youtube.com/watch?v=DeylCUuS-zU&t=4s)
- [SwiftVIO on Hilti SLAM 2022, exp01](https://www.youtube.com/watch?v=5q5tZYWdxsc)

## Acknowledgments and licensing

We especially thank **Stefan Leutenegger and the authors and contributors of OKVIS**. Much of the
frontend, data structures and optimization infrastructure builds on their work [8]. We also
acknowledge the authors of the libraries and related systems linked above.

SwiftVIO is released under the [BSD 3-clause license](LICENSE), with the original OKVIS notice
retained for derived portions. Third-party components and the optional ORB-SLAM2 vocabulary retain
their own licenses; see the [dependency notes](doc/DEPENDENCY_AUDIT.md). Optional MATLAB scripts
require MATLAB; the offline ROS-bag estimator does not require the proprietary ZED SDK used for
acquisition.

## References

1. **Jianzhu Huai.** *Collaborative SLAM with Crowdsourced Data.* Ph.D. dissertation, The Ohio State
   University, 2017. [OhioLINK
   record](https://rave.ohiolink.edu/etdc/view?acc_num=osu1483669256597152).
2. **Jianzhu Huai, Yujia Zhang, and Alper Yilmaz.** *The Mobile AR Sensor Logger for Android and iOS
   Devices.* IEEE SENSORS, 2019, pp. 1–4. [DOI:
   10.1109/SENSORS43011.2019.8956816](https://doi.org/10.1109/SENSORS43011.2019.8956816).
3. **Jianzhu Huai, Yuan Zhuang, Binliang Wang, Chongyang Zhang, Yuxin Shao, Jicheng Tang, and Alper
   Yilmaz.** *Automated Rolling Shutter Calibration with an LED Panel.* Optics Letters, 48(4),
   847–850, 2023. [DOI: 10.1364/OL.474375](https://doi.org/10.1364/OL.474375).
4. **Jianzhu Huai, Yukai Lin, Yuan Zhuang, and Min Shi.** *Consistent Right-Invariant Fixed-Lag
   Smoother with Application to Visual Inertial SLAM.* AAAI, 35(7), 6084–6092, 2021. [DOI:
   10.1609/aaai.v35i7.16758](https://doi.org/10.1609/aaai.v35i7.16758).
5. **Jianzhu Huai, Yuan Zhuang, Yukai Lin, Grzegorz Jóźków, Qicheng Yuan, and Dong Chen.**
   *Continuous-Time Spatiotemporal Calibration of a Rolling Shutter Camera-IMU System.* IEEE Sensors
   Journal, 22(8), 7920–7930, 2022. [DOI:
   10.1109/JSEN.2022.3152572](https://doi.org/10.1109/JSEN.2022.3152572).
6. **Jianzhu Huai, Yukai Lin, Yuan Zhuang, Charles K. Toth, and Dong Chen.** *Observability Analysis
   and Keyframe-Based Filtering for Visual Inertial Odometry with Full Self-Calibration.* IEEE
   Transactions on Robotics, 38(5), 3219–3237, 2022. [DOI:
   10.1109/TRO.2022.3172474](https://doi.org/10.1109/TRO.2022.3172474).
7. **Jianzhu Huai, Binliang Wang, Yuan Zhuang, Yiwen Chen, Qipeng Li, and Yulong Han.** *SNAIL
   Radar: A Large-Scale Diverse Benchmark for Evaluating 4D-Radar-Based SLAM.* The International
   Journal of Robotics Research, 44(12), 1941–1958, 2025. [DOI:
   10.1177/02783649251329048](https://doi.org/10.1177/02783649251329048).
8. **Stefan Leutenegger, Simon Lynen, Michael Bosse, Roland Siegwart, and Paul Furgale.**
   *Keyframe-Based Visual–Inertial Odometry Using Nonlinear Optimization.* The International Journal
   of Robotics Research, 2015. [OKVIS project and publication
   links](https://github.com/ethz-asl/okvis).
