#include "simul/PointLandmarkSimulationRS.hpp"

#include <glog/logging.h>

namespace simul {
okvis::cameras::CameraBase::ProjectionStatus PointLandmarkSimulationRS::projectLandmark(
    std::shared_ptr<const simul::CircularSinusoidalTrajectory> simulatedTrajectory,
    const Eigen::Vector4d& hpW,
    const okvis::kinematics::Transformation& T_SCi,
    std::shared_ptr<const okvis::cameras::CameraBase> cameraGeometry,
    okvis::Time centralRowTime, Eigen::Vector2d* projection) {
  double dt = 1e6; // f(t) / f'(t)
  double relativeFeatureTime = 0; // feature epoch relative to central row, i.e., frame timestamp.
  const double tol = 1e-5;
  int numIter = 0;
  const int maxIter = 5;

  double tr = cameraGeometry->readoutTime();
  double height = cameraGeometry->imageHeight();
  okvis::cameras::CameraBase::ProjectionStatus status;
  while (numIter < maxIter && std::fabs(dt) > tol) {
      okvis::Time featureTime = centralRowTime + okvis::Duration(relativeFeatureTime);
      okvis::kinematics::Transformation T_WBt =
          simulatedTrajectory->computeGlobalPose(featureTime);
      Eigen::Vector4d point_C = T_SCi.inverse() *
                                T_WBt.inverse() * hpW;
      Eigen::Matrix<double, 2, 4> pointJacobian;
      status = cameraGeometry->projectHomogeneous(
          point_C, projection, &pointJacobian);
      if (status != okvis::cameras::CameraBase::ProjectionStatus::Successful) {
          break;
      }
      double f_of_t = (*projection)[1] - (relativeFeatureTime / tr + 0.5) * height;

      // compute Jacobians required by Newton Raphson method.
      Eigen::AlignedVector<okvis::kinematics::Transformation> transformList{T_SCi, T_WBt};
      std::vector<int> exponentList{-1, -1};
      swift_vio::MultipleTransformPointJacobian mtpj(transformList, exponentList, hpW);
      mtpj.computeJacobians();
      Eigen::Matrix<double, 4, 6> dpC_dT_WB = mtpj.dp_dT(0);
      okvis::kinematics::Transformation T_identity;
      Eigen::Vector3d v_WB = simulatedTrajectory->computeGlobalLinearVelocity(featureTime);
      Eigen::Vector3d omega_W =  simulatedTrajectory->computeGlobalAngularRate(featureTime);
      Eigen::Vector3d omega_B;
      omega_B.noalias() = T_WBt.C().transpose() * omega_W;
      swift_vio::TransformMultiplyJacobian tmj(T_WBt, T_identity, v_WB, omega_B);
      Eigen::Matrix<double, 6, 1> dT_WB_dt;
      dT_WB_dt.head<3>() = tmj.dp_dt();
      dT_WB_dt.tail<3>() = tmj.dtheta_dt();

      double fprime_of_t = pointJacobian.row(1) * dpC_dT_WB * dT_WB_dt - height / tr;
      dt = f_of_t / fprime_of_t;
//            LOG(INFO) << "Rs projection iter " << numIter << " dt " << dt;
      relativeFeatureTime -= dt;
      ++numIter;
  }
  return status;
}

}  // namespace simul
