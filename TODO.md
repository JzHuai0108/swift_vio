# SwiftVIO TODO

Reviewed against the current sources on 2026-12-07. Completed fixes, obsolete factor names,
and old environment/tuning notes have been removed. Historical failures below need reproduction
before they are treated as current bugs.

## Build and release

- [ ] Run a clean public CI build using the pinned dependencies and focused calibration tests,
  with and without GTSAM. See [build instructions](doc/build.md).
- [ ] Revalidate the broader legacy test suites, including their optional GTSAM factor sources.
  The focused calibration tests do not cover the whole suite.

## Loop closure and feature processing

- [ ] Check the camera/body frame convention in the loop constraint: the historical PnP and
  nonlinear-refinement poses differed by approximately `T_BC`. Add a regression case if reproduced.
- [ ] Evaluate a Ceres-based pose-graph backend to reduce the optional loop-closure module's
  dependence on GTSAM/Kimera-RPGO.
- [ ] Evaluate learned feature descriptors against the current BRISK baseline.
- [ ] Profile matching/optimization synchronization before changing the threading model; old
  reports of long waits need measurements on the current implementation.
- [ ] Evaluate a row-wise pose/velocity lookup for rolling-shutter frames with many observations.
- [ ] Review landmark admission for low-disparity tracks and its effect on pose-covariance rank.
  Distinguish storing a track from adding its optimization residuals.

## Numerical validation and research

- [ ] Reproduce the historical `ThreadedKFVio` mock-backend failure before changing the OKVIS
  integration; record the dependency revision and selected test.
- [ ] Recheck the historical RI-FLS failure on EuRoC MH_04 if that GTSAM research backend is
  enabled again; it is separate from the current Ceres smoother.
- [ ] Test calibration consistency after marginalization using simulated extrinsic estimation
  and normalized estimation error squared (NEES).
- [ ] Evaluate using all available feature tracks for the latest-state update, following the
  MSCKF approach.
- [ ] Compare IMU intrinsic models in a common experiment: `MG_TS_MA`, full-matrix models,
  Kalibr's scaled-misalignment model, TUM VI's model, and observability-oriented gyro-frame models.
- [ ] Review the IMU/camera model interfaces so state blocks and factor Jacobians can be reused
  across filtering and optimization without tying them to one sensor parameterization.
