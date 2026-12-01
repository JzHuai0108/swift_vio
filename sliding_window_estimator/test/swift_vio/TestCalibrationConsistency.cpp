#include <gtest/gtest.h>
#include <swift_vio/imu/ImuOdometry.h>
#include <swift_vio/imu/SimpleImuOdometry.hpp>
#include <swift_vio/EkfUpdater.h>
#include <swift_vio/SlidingWindowSmoother.h>
#include <swift_vio/VioVisualizer.hpp>
#include <swift_vio/imu/BoundedImuDeque.hpp>
#include <swift_vio/SlidingWindowFilter.h>
#include <swift_vio/FrameTypedefs.hpp>
#include <swift_vio/ceres/RsReprojectionError.hpp>
#include <swift_vio/ceres/RsReprojectionErrorAidp.hpp>
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/cameras/RadialTangentialDistortion.hpp>
#include <okvis/cameras/RadialTangentialDistortion8.hpp>
#include <Eigen/Eigenvalues>
#include <swift_vio/ceres/ScalarError.hpp>
#include <swift_vio/ceres/EuclideanParamBlockSized.hpp>
#include <okvis/ceres/MarginalizationError.hpp>

namespace {
class FailedMarginalizationFactor : public okvis::ceres::ScalarError {
 public:
  explicit FailedMarginalizationFactor(bool nonFinite) : ScalarError(0,1), nonFinite_(nonFinite) {}
  bool EvaluateWithMinimalJacobians(double const* const*, double* residual,
      double** jacobians, double** minimal) const override {
    residual[0] = nonFinite_ ? std::numeric_limits<double>::quiet_NaN() : 0;
    jacobians[0][0] = minimal[0][0] = 1;
    return nonFinite_;
  }
 private:
  bool nonFinite_;
};

TEST(CalibrationMarginalization, RejectsFailedAndNonFiniteFactors) {
  for (bool nonFinite : {false,true}) {
    okvis::ceres::Map map;
    auto block = std::make_shared<okvis::ceres::EuclideanParamBlockSized<1>>(
        Eigen::Matrix<double,1,1>::Zero(),1);
    ASSERT_TRUE(map.addParameterBlock(block));
    auto factor = std::make_shared<FailedMarginalizationFactor>(nonFinite);
    auto residualId = map.addResidualBlock(factor,nullptr,block);
    okvis::ceres::MarginalizationError marginalization(map);
    EXPECT_THROW(marginalization.addResidualBlock(residualId),
        okvis::ceres::MarginalizationError::Exception);
  }
}

TEST(CalibrationCameraCopies, RigCopiesDoNotAliasMutableCalibration) {
  using Geometry = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
  auto geometry = std::static_pointer_cast<Geometry>(Geometry::createTestObject());
  geometry->setImageDelay(0.06);
  swift_vio::CameraRig rig;
  rig.addCamera(std::make_shared<okvis::kinematics::Transformation>(),geometry,"FIXED","FIXED");
  auto copy = rig.deepCopy();
  auto pointerCopy = rig.deepCopyPtr();
  copy.setImageDelay(0,-0.2);
  pointerCopy->setReadoutTime(0,0.03);
  EXPECT_DOUBLE_EQ(rig.getImageDelay(0),0.06);
  EXPECT_NE(rig.getReadoutTime(0),0.03);
}

TEST(CalibrationCameraCopies, VisualizerCannotModifyInputCalibration) {
  using Geometry = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
  auto geometry = std::static_pointer_cast<Geometry>(Geometry::createTestObject());
  geometry->setImageDelay(0.06);
  okvis::VioParameters parameters;
  parameters.visualization.displayImages = false;
  parameters.nCameraSystem.addCamera(std::make_shared<okvis::kinematics::Transformation>(),
      geometry,okvis::cameras::DistortionType::RadialTangential,"FIXED","FIXED",false);
  swift_vio::VioVisualizer visualizer(parameters,"copy regression");
  visualizer.parametersMutable().nCameraSystem.setImageDelay(0,-0.2);
  EXPECT_DOUBLE_EQ(parameters.nCameraSystem.cameraGeometry(0)->imageDelay(),0.06);
}

TEST(CalibrationImuBuffer, EmptyAndUnsupportedIntervalsAreSafe) {
  swift_vio::BoundedImuDeque buffer;
  okvis::ImuMeasurementDeque empty;
  EXPECT_EQ(buffer.push_back(empty), 0);
  EXPECT_EQ(buffer.pop_front(okvis::Time(5)), 0);
  EXPECT_TRUE(buffer.find(okvis::Time(1), okvis::Time(2), true).empty());
  okvis::ImuMeasurementDeque measurements;
  for (int i = 1; i <= 3; ++i)
    measurements.emplace_back(okvis::Time(i), okvis::ImuSensorReadings());
  buffer.push_back(measurements);
  EXPECT_TRUE(buffer.find(okvis::Time(5), okvis::Time(6), true).empty());
  EXPECT_TRUE(buffer.find(okvis::Time(2), okvis::Time(1), true).empty());
  EXPECT_EQ(buffer.find(okvis::Time(1), okvis::Time(3), true).size(), 3u);
}

TEST(CalibrationSmoother, UncomputedCovarianceIsUnavailable) {
  swift_vio::SlidingWindowSmoother smoother{okvis::EstimatorOptions()};
  Eigen::VectorXd uncertainty;
  ASSERT_TRUE(smoother.getStateStd(&uncertainty));
  EXPECT_EQ(uncertainty.size(), 15);
  EXPECT_TRUE(uncertainty.array().isNaN().all());
}

TEST(CalibrationSmoother, RollingShutterFactorTemporalVelocityAndBiasJacobians) {
  using Geometry = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
  using Error = okvis::ceres::RsReprojectionErrorAidp<Geometry>;
  auto geometry = std::static_pointer_cast<Geometry>(Geometry::createTestObject());
  Eigen::VectorXd intrinsics;
  geometry->getIntrinsics(intrinsics);
  auto imu = std::make_shared<okvis::ImuMeasurementDeque>();
  auto parameters = std::make_shared<okvis::ImuParameters>();
  parameters->g = 0;
  for (int i=-40; i<=40; ++i) {
    okvis::ImuMeasurement m;
    m.timeStamp = okvis::Time(10.0) + okvis::Duration(i*0.005);
    m.measurement.gyroscopes.setZero();
    m.measurement.accelerometers.setZero();
    imu->push_back(m);
  }
  Error error(Eigen::Vector2d(320,100), Eigen::Matrix2d::Identity(), geometry,
               imu, parameters, okvis::Time(10.0), okvis::Time(10.0));
  double pose[] = {0,0,0,0,0,0,1};
  double host[] = {0,0,0,0,0,0,1};
  double extrinsic[] = {0,0,0,0,0,0,1};
  double point[] = {0.1,0.05,1,0.2};
  double velocity[] = {1,0.2,0};
  double biases[] = {0,0,0,0,0,0};
  double tr = 0.0144;
  for (double td : {-0.06,0.0,0.06}) {
    const double* blocks[] = {pose,point,host,extrinsic,extrinsic,intrinsics.data(),
      &tr,&td,velocity,biases,parameters->gyroCorrectionMatrix().data(),
      parameters->gyroGSensitivity().data(),parameters->accelCorrectionMatrix().data()};
    Eigen::Vector2d residual;
    Eigen::Matrix<double,2,6,Eigen::RowMajor> jacobian;
    Eigen::Matrix<double,2,3,Eigen::RowMajor> velocityJacobian;
    Eigen::Vector2d tdJacobian,trJacobian;
    double* jacobians[13] = {};
    jacobians[Error::Biases] = jacobian.data();
    jacobians[Error::Speed] = velocityJacobian.data();
    jacobians[Error::CameraTd] = tdJacobian.data();
    jacobians[Error::ReadoutTime] = trJacobian.data();
    ASSERT_TRUE(error.Evaluate(blocks,residual.data(),jacobians));
    for (int k=0; k<5; ++k) {
      double* scalar = k<3 ? &velocity[k] : (k==3 ? &td : &tr);
      const double original = *scalar;
      constexpr double epsilon = 1e-5;
      Eigen::Vector2d plus,minus;
      *scalar=original+epsilon;
      ASSERT_TRUE(error.Evaluate(blocks,plus.data(),nullptr));
      *scalar=original-epsilon;
      ASSERT_TRUE(error.Evaluate(blocks,minus.data(),nullptr));
      *scalar=original;
      Eigen::Vector2d numeric=(plus-minus)/(2*epsilon);
      Eigen::Vector2d analytic=k<3 ? Eigen::Vector2d(velocityJacobian.col(k)) : (k==3 ? tdJacobian : trJacobian);
      EXPECT_LT((numeric-analytic).norm(),0.03) << "td=" << td << " parameter=" << k;
    }
    for (int k=3; k<6; ++k) {
      constexpr double epsilon = 1e-4;
      Eigen::Vector2d plus,minus;
      biases[k] = epsilon;
      ASSERT_TRUE(error.Evaluate(blocks,plus.data(),nullptr));
      biases[k] = -epsilon;
      ASSERT_TRUE(error.Evaluate(blocks,minus.data(),nullptr));
      biases[k] = 0;
      Eigen::Vector2d numeric = (plus-minus)/(2*epsilon);
      EXPECT_LT((numeric-jacobian.col(k)).norm(),1e-5) << "td=" << td << " bias=" << k;
    }
  }
  double unsupportedDelay = 1;
  const double* outside[] = {pose,point,host,extrinsic,extrinsic,intrinsics.data(),
    &tr,&unsupportedDelay,velocity,biases,parameters->gyroCorrectionMatrix().data(),
    parameters->gyroGSensitivity().data(),parameters->accelCorrectionMatrix().data()};
  Eigen::Vector2d residual;
  EXPECT_FALSE(error.Evaluate(outside,residual.data(),nullptr));
  unsupportedDelay = 0;
  point[2] = 0;  // an invalid visual observation must not abort the whole solve
  ASSERT_TRUE(error.Evaluate(outside,residual.data(),nullptr));
  EXPECT_TRUE(residual.allFinite());
  EXPECT_GT(residual.norm(),100);
  Eigen::Matrix<double,2,6,Eigen::RowMajor> invalidJacobian;
  invalidJacobian.setConstant(std::numeric_limits<double>::quiet_NaN());
  double* invalidJacobians[13] = {};
  invalidJacobians[Error::Biases] = invalidJacobian.data();
  ASSERT_TRUE(error.Evaluate(outside,residual.data(),invalidJacobians));
  EXPECT_TRUE(invalidJacobian.isZero());
}

class EpochTestFilter : public swift_vio::SlidingWindowFilter {
 public:
  EpochTestFilter() : SlidingWindowFilter(okvis::EstimatorOptions()) {}
  using swift_vio::EstimatorBase::computeStateTimestamp;
  void setEstimatedDelay(double delay) { cameraRig_.setImageDelay(0, delay); }
};

TEST(CalibrationTiming, DelayUpdatesCannotReverseNavigationStateEpochs) {
  using Geometry = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
  auto geometry = std::static_pointer_cast<Geometry>(Geometry::createTestObject());
  geometry->setImageDelay(0.06);
  swift_vio::CameraRig rig;
  rig.addCamera(std::make_shared<okvis::kinematics::Transformation>(), geometry, "FIXED", "FIXED");
  EpochTestFilter filter;
  filter.addCameraSystem(rig);
  auto first = std::make_shared<swift_vio::MultiFrame>(1, okvis::Time(10.0), 1);
  auto second = std::make_shared<swift_vio::MultiFrame>(1, okvis::Time(10.033), 2);
  first->setTimestamp(0, okvis::Time(10.0));
  second->setTimestamp(0, okvis::Time(10.033));
  auto epoch = filter.computeStateTimestamp(first);
  filter.setEstimatedDelay(-0.02);  // larger change than one image interval
  EXPECT_NEAR((filter.computeStateTimestamp(second) - epoch).toSec(), 0.033, 1e-9);
  EXPECT_NEAR((filter.computeStateTimestamp(second) - second->timestamp(0)).toSec(), 0.06, 1e-9);
}

okvis::ImuMeasurementDeque rampMeasurements() {
  okvis::ImuMeasurementDeque measurements;
  for (int i = 0; i < 3; ++i) {
    okvis::ImuMeasurement measurement;
    measurement.timeStamp = okvis::Time(1 + i, 0);
    measurement.measurement.gyroscopes.setZero();
    measurement.measurement.accelerometers = Eigen::Vector3d(i, 0, 0);
    measurements.push_back(measurement);
  }
  return measurements;
}

TEST(CalibrationIntegration, PreintegrationClipsBothEndsOfOneSampleInterval) {
  auto measurements = rampMeasurements();
  okvis::ImuParameters parameters;
  parameters.g = 0;
  swift_vio::Imu_BG_BA_MG_TS_MA model;
  Eigen::Matrix<double, 6, 1> biases = Eigen::Matrix<double, 6, 1>::Zero();
  model.updateParameters(biases.data());
  for (bool forward : {true, false}) {
    okvis::kinematics::Transformation pose;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    okvis::ImuMeasurement reading;
    swift_vio::poseAndVelocityAtObservation(measurements, model, parameters,
        okvis::Time(forward ? 1.2 : 1.8), okvis::Duration(forward ? 0.6 : -0.6),
        &pose, &velocity, &reading, false);
    EXPECT_NEAR(velocity.x(), forward ? 0.3 : -0.3, 1e-12);  // integral of a(t)=t-1
    EXPECT_NEAR(velocity.y(), 0, 1e-12);
  }
}

TEST(CalibrationIntegration, GenericForwardAndBackwardClipOneSampleInterval) {
  auto measurements = rampMeasurements();
  Eigen::Vector3d gravity = Eigen::Vector3d::Zero();
  Eigen::Matrix<double, 6, 1> biases = Eigen::Matrix<double, 6, 1>::Zero();
  for (bool forward : {true, false}) {
    std::pair<Eigen::Vector3d, Eigen::Quaterniond> pose{
        Eigen::Vector3d::Zero(), Eigen::Quaterniond::Identity()};
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    if (forward) {
      swift_vio::ode::predictStates(measurements, gravity, pose, velocity, biases,
          okvis::Time(1.2), okvis::Time(1.8));
    } else {
      swift_vio::ode::predictStatesBackward(measurements, gravity, pose, velocity,
          biases, okvis::Time(1.8), okvis::Time(1.2));
    }
    EXPECT_NEAR(velocity.x(), forward ? 0.3 : -0.3, 1e-12);
  }
}

TEST(CalibrationIntegration, RungeKuttaIntegratesLinearlyChangingAcceleration) {
  swift_vio::Imu_BG_BA model;
  Eigen::Matrix<double, 6, 1> biases = Eigen::Matrix<double, 6, 1>::Zero();
  model.updateParameters(biases.data());
  Eigen::Vector3d position = Eigen::Vector3d::Zero();
  Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
  Eigen::Quaterniond rotation = Eigen::Quaterniond::Identity();
  Eigen::Vector3d zero = Eigen::Vector3d::Zero();
  Eigen::Vector3d endAcceleration(1, 0, 0);
  swift_vio::ode::integrateOneStep_RungeKutta(zero, zero, zero, endAcceleration,
      0, 0, 0, 0, 0, 0.1, position, rotation, velocity, model);
  EXPECT_NEAR(velocity.x(), 0.05, 1e-12);
  EXPECT_NEAR(position.x(), 0.01 / 6.0, 1e-12);
}

TEST(CalibrationIntegration, RungeKuttaClipsBothEndpointsForwardAndBackward) {
  auto measurements = rampMeasurements();
  okvis::ImuParameters parameters;
  parameters.g = 0;
  swift_vio::Imu_BG_BA model;
  Eigen::Matrix<double, 6, 1> biases = Eigen::Matrix<double, 6, 1>::Zero();
  model.updateParameters(biases.data());
  for (bool forward : {true, false}) {
    okvis::kinematics::Transformation pose;
    Eigen::Vector3d velocity = Eigen::Vector3d::Zero();
    if (forward) {
      swift_vio::ImuOdometry::propagation_RungeKutta(measurements, parameters,
          pose, velocity, model, okvis::Time(1.2), okvis::Time(1.8));
    } else {
      swift_vio::ImuOdometry::propagationBackward_RungeKutta(measurements, parameters,
          pose, velocity, model, okvis::Time(1.8), okvis::Time(1.2));
    }
    EXPECT_NEAR(velocity.x(), forward ? 0.3 : -0.3, 1e-12);
    EXPECT_NEAR(pose.r().x(), forward ? 0.072 : 0.108, 1e-12);
  }
}

TEST(CalibrationIntegration, ExactSamplesApplyTheSameBiasCorrectionAsInterpolation) {
  auto measurements = rampMeasurements();
  for (auto& m : measurements) {
    m.measurement.gyroscopes = Eigen::Vector3d(1, 2, 3);
    m.measurement.accelerometers = Eigen::Vector3d(4, 5, 6);
  }
  Eigen::Matrix<double, 6, 1> biases;
  biases << 0.1, 0.2, 0.3, 0.4, 0.5, 0.6;
  swift_vio::Imu_BG_BA_MG_TS_MA model;
  model.updateParameters(biases.data());
  for (double epoch : {1.0, 1.00001, 1.5, 2.0, 3.0}) {
    okvis::ImuMeasurement corrected;
    ASSERT_TRUE(swift_vio::ImuOdometry::interpolateInertialData(
        measurements, model, okvis::Time(epoch), corrected));
    EXPECT_LT((corrected.measurement.gyroscopes - Eigen::Vector3d(0.9, 1.8, 2.7)).norm(), 1e-12);
    EXPECT_LT((corrected.measurement.accelerometers - Eigen::Vector3d(3.6, 4.5, 5.4)).norm(), 1e-12);
  }
}

TEST(CalibrationCovariance, RetainsMeasurementNoiseAtHighDynamicRange) {
  for (bool scaled : {false, true}) {
    Eigen::MatrixXd covariance = Eigen::MatrixXd::Identity(3, 3);
    covariance(1, 1) = 1e20;
    std::unique_ptr<swift_vio::DefaultEkfUpdater> updater;
    if (scaled) updater.reset(new swift_vio::PreconditionedEkfUpdater(covariance, 1, 2));
    else updater.reset(new swift_vio::DefaultEkfUpdater(covariance, 1, 2));
    Eigen::MatrixXd H(1, 2);
    H << 1, 0;
    Eigen::VectorXd residual = Eigen::VectorXd::Zero(1);
    Eigen::MatrixXd noise = Eigen::MatrixXd::Constant(1, 1, 2);
    updater->computeCorrection(H, residual, noise);
    updater->updateCovariance(&covariance);
    EXPECT_NEAR(covariance(1, 1), 2, 1e-12);
    EXPECT_NEAR(covariance(0, 0), 1, 1e-12);
    EXPECT_NEAR(covariance(2, 2), 1, 1e-12);
    EXPECT_GT(Eigen::SelfAdjointEigenSolver<Eigen::MatrixXd>(covariance).eigenvalues().minCoeff(), 0);
  }
}

TEST(CalibrationProjection, InvalidRationalProjectionDoesNotReadMissingJacobians) {
  EXPECT_EXIT(([] {
    using Geometry = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion8>;
    auto geometry = std::static_pointer_cast<Geometry>(Geometry::createTestObject());
    Eigen::Vector2d pixel;
    Eigen::Matrix<double, 2, 3> pointJacobian;
    Eigen::Matrix2Xd intrinsicJacobian;
    Eigen::Vector3d point(4, 0, 1);  // outside this distortion model's supported radius
    auto status = geometry->project(point, &pixel, &pointJacobian, &intrinsicJacobian);
    if (status != okvis::cameras::CameraBase::ProjectionStatus::Invalid) std::_Exit(1);
    Eigen::VectorXd intrinsics;
    geometry->getIntrinsics(intrinsics);
    status = geometry->projectWithExternalParameters(point, intrinsics, &pixel, &pointJacobian, &intrinsicJacobian);
    std::_Exit(status == okvis::cameras::CameraBase::ProjectionStatus::Invalid ? 0 : 2);
  }()), ::testing::ExitedWithCode(0), "");
}

TEST(CalibrationJacobians, TimeAndReadoutDerivativesIncludeZeroDelayAndUnixEpoch) {
  using Geometry = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
  using Error = okvis::ceres::RsReprojectionError<Geometry>;
  auto geometry = std::static_pointer_cast<Geometry>(Geometry::createTestObject());
  Eigen::VectorXd intrinsics;
  geometry->getIntrinsics(intrinsics);
  for (double epoch : {10.0, 1700000000.0}) {
    auto measurements = std::make_shared<okvis::ImuMeasurementDeque>();
    for (int i = -50; i <= 50; ++i) {
      okvis::ImuMeasurement m;
      m.timeStamp = okvis::Time(epoch) + okvis::Duration(i * 0.005);
      m.measurement.gyroscopes = Eigen::Vector3d(0.1, -0.2, 0.3);
      m.measurement.accelerometers.setZero();
      measurements->push_back(m);
    }
    Error error(geometry, Eigen::Vector2d(320, 100), Eigen::Matrix2d::Identity(),
        measurements, nullptr, okvis::Time(epoch), okvis::Time(epoch), 0);
    double pose[] = {0, 0, 0, 0, 0, 0, 1};
    double extrinsic[] = {0.05, -0.03, 0.02, 0, 0, 0, 1};
    double point[] = {0.5, -0.2, 4, 1};
    double speedBias[] = {1, 0.2, -0.1, 0, 0, 0, 0, 0, 0};
    double gravity[] = {0, 0, -1};
    for (double td : {-0.06, -0.0005, 0.0, 0.0005, 0.06}) {
      for (double tr : {0.0, 0.0144}) {
        const double* parameters[] = {pose, point, extrinsic, intrinsics.data(),
                                      &tr, &td, speedBias, gravity};
        Eigen::Vector2d residual, analyticTd, analyticTr, automaticTd, automaticTr;
        double* analytic[] = {nullptr, nullptr, nullptr, nullptr,
                               analyticTr.data(), analyticTd.data(), nullptr, nullptr};
        double* automatic[] = {nullptr, nullptr, nullptr, nullptr,
                                automaticTr.data(), automaticTd.data(), nullptr, nullptr};
        ASSERT_TRUE(error.EvaluateWithMinimalJacobiansAnalytic(parameters, residual.data(), analytic, nullptr));
        ASSERT_TRUE(error.EvaluateWithMinimalJacobiansAutoDiff(parameters, residual.data(), automatic, nullptr));
        for (int block : {int(Error::CameraTd), int(Error::ReadoutTime)}) {
          double* parameter = block == Error::CameraTd ? &td : &tr;
          double original = *parameter;
          constexpr double step = 1e-5;
          Eigen::Vector2d plus, minus;
          *parameter = original + step;
          error.Evaluate(parameters, plus.data(), nullptr);
          *parameter = original - step;
          error.Evaluate(parameters, minus.data(), nullptr);
          *parameter = original;
          Eigen::Vector2d numeric = (plus - minus) / (2 * step);
          EXPECT_LT((numeric - (block == Error::CameraTd ? analyticTd : analyticTr)).norm(), 0.03)
              << "epoch=" << epoch << " td=" << td << " tr=" << tr;
          EXPECT_LT((numeric - (block == Error::CameraTd ? automaticTd : automaticTr)).norm(), 0.03)
              << "epoch=" << epoch << " td=" << td << " tr=" << tr;
        }
      }
    }
  }
}

TEST(CalibrationJacobians, PoseExtrinsicAndVelocityAgreeWithFiniteDifferences) {
  using Geometry = okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion>;
  using Error = okvis::ceres::RsReprojectionError<Geometry>;
  auto geometry = std::static_pointer_cast<Geometry>(Geometry::createTestObject());
  Eigen::VectorXd intrinsics;
  geometry->getIntrinsics(intrinsics);
  auto measurements = std::make_shared<okvis::ImuMeasurementDeque>();
  for (int i = -50; i <= 50; ++i) {
    okvis::ImuMeasurement m;
    m.timeStamp = okvis::Time(1700000000, 0) + okvis::Duration(i * 0.005);
    m.measurement.gyroscopes.setZero();
    m.measurement.accelerometers.setZero();
    measurements->push_back(m);
  }
  Error error(geometry, Eigen::Vector2d(320, 100), Eigen::Matrix2d::Identity(),
      measurements, nullptr, okvis::Time(1700000000, 0), okvis::Time(1700000000, 0), 0);
  for (double td : {-0.06, 0.0, 0.06}) {
    okvis::kinematics::Transformation pose(Eigen::Vector3d(0.1, -0.1, 0.2),
        Eigen::Quaterniond(Eigen::AngleAxisd(0.1, Eigen::Vector3d::UnitY())));
    okvis::kinematics::Transformation extrinsic(Eigen::Vector3d(0.05, -0.03, 0.02),
        Eigen::Quaterniond(Eigen::AngleAxisd(-0.2, Eigen::Vector3d::UnitZ())));
    double point[] = {0.5, -0.2, 4, 1};
    double speedBias[] = {1, 0.2, -0.1, 0, 0, 0, 0, 0, 0};
    double gravity[] = {0, 0, -1};
    double tr = 0.0144;
    const double* parameters[] = {pose.parameterPtr(), point, extrinsic.parameterPtr(),
                                  intrinsics.data(), &tr, &td, speedBias, gravity};
    Eigen::Vector2d residual;
    Eigen::Matrix<double, 2, 7, Eigen::RowMajor> poseJac, extrinsicJac;
    Eigen::Matrix<double, 2, 6, Eigen::RowMajor> poseMin, extrinsicMin;
    Eigen::Matrix<double, 2, 9, Eigen::RowMajor> speedJac;
    double* jac[] = {poseJac.data(), nullptr, extrinsicJac.data(), nullptr,
                     nullptr, nullptr, speedJac.data(), nullptr};
    double* minimal[] = {poseMin.data(), nullptr, extrinsicMin.data(), nullptr,
                         nullptr, nullptr, nullptr, nullptr};
    ASSERT_TRUE(error.EvaluateWithMinimalJacobiansAnalytic(parameters, residual.data(), jac, minimal));
    constexpr double step = 1e-5;
    for (int block : {0, 2, 6}) {
      int dim = block == 6 ? 3 : 6;
      for (int j = 0; j < dim; ++j) {
        Eigen::Vector2d plus, minus;
        if (block == 6) {
          speedBias[j] += step;
          error.Evaluate(parameters, plus.data(), nullptr);
          speedBias[j] -= 2*step;
          error.Evaluate(parameters, minus.data(), nullptr);
          speedBias[j] += step;
        } else {
          auto* transform = block == 0 ? &pose : &extrinsic;
          auto original = *transform;
          Eigen::Matrix<double, 6, 1> delta = Eigen::Matrix<double, 6, 1>::Zero();
          delta[j] = step;
          swift_vio::PoseLocalParameterizationSimplified::oplus(original.parameterPtr(), delta.data(), transform->parameterMutablePtr());
          error.Evaluate(parameters, plus.data(), nullptr);
          delta[j] = -step;
          swift_vio::PoseLocalParameterizationSimplified::oplus(original.parameterPtr(), delta.data(), transform->parameterMutablePtr());
          error.Evaluate(parameters, minus.data(), nullptr);
          *transform = original;
        }
        Eigen::Vector2d numeric = (plus - minus) / (2*step);
        Eigen::Vector2d analytic = block == 0 ? poseMin.col(j).eval() :
            block == 2 ? extrinsicMin.col(j).eval() : speedJac.col(j).eval();
        EXPECT_LT((numeric - analytic).norm(), 1e-5) << "block=" << block << " column=" << j << " td=" << td;
      }
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  ::testing::InitGoogleTest(&argc, argv);
  return RUN_ALL_TESTS();
}
