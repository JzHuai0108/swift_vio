#include <Eigen/Dense>

#include <gtsam/navigation/CombinedImuFactor.h>
#include <gtsam/navigation/ImuBias.h>
#include <gtsam/geometry/Rot3.h>
#include <iostream>
#include <cassert>

#include <gtest/gtest.h>
#include <fstream>

#include <okvis/timing/Timer.hpp>

#include "swift_vio/imu/ImuModels.hpp"
#include "swift_vio/imu/ImuOdometry.h"
#include "swift_vio/imu/CovPropConfig.hpp"

#include "vio/Sample.h"
#include "vio/eigen_utils.h"

// ---------- build JincBias from del* blocks ----------
static inline Eigen::Matrix<double,9,6> BuildJincBias_ManifoldPreint(
    const Eigen::Matrix3d& delRdelBg,
    const Eigen::Matrix3d& delPdelBa,
    const Eigen::Matrix3d& delPdelBg,
    const Eigen::Matrix3d& delVdelBa,
    const Eigen::Matrix3d& delVdelBg) {
  Eigen::Matrix<double,9,6> J = Eigen::Matrix<double,9,6>::Zero();
  J.block<3,3>(0,3) = delRdelBg;
  J.block<3,3>(3,0) = delPdelBa;
  J.block<3,3>(3,3) = delPdelBg;
  J.block<3,3>(6,0) = delVdelBa;
  J.block<3,3>(6,3) = delVdelBg;
  return J;
}

struct Maps9 {
  Eigen::Matrix<double,15,15> F;
  Eigen::Matrix<double,15,9>  G;
  Eigen::Matrix<double,15,15> Phi;
};

static inline Maps9 BuildMaps9(
    const Eigen::Matrix3d& Rws,
    const Eigen::Vector3d& Delta_v, // start frame
    double dt,
    const Eigen::Matrix<double,9,6>& JincBias_ba_bg) {

  Maps9 m;
  m.F.setZero();
  m.G.setZero();

  // F
  m.F.block<3,3>(0,0) = Eigen::Matrix3d::Identity();
  m.F.block<3,3>(0,6) = dt * Eigen::Matrix3d::Identity();
  m.F.block<3,3>(3,3) = Eigen::Matrix3d::Identity();
  m.F.block<3,3>(6,6) = Eigen::Matrix3d::Identity();
  m.F.block<3,3>(6,3) = -Rws * okvis::kinematics::crossMx(Delta_v);
  m.F.block<3,3>(9,9)   = Eigen::Matrix3d::Identity();
  m.F.block<3,3>(12,12) = Eigen::Matrix3d::Identity();

  // G (inc9=[theta,p,v])
  m.G.block<3,3>(3,0) = Eigen::Matrix3d::Identity();
  m.G.block<3,3>(0,3) = Rws;
  m.G.block<3,3>(6,6) = Rws;

  // Phi = F + G * Jinc_xs
  // reorder JincBias columns [ba bg] -> [bg ba] to match okvis [bg ba]
  Eigen::Matrix<double,9,6> JincBias_bg_ba;
  JincBias_bg_ba.block<9,3>(0,0) = JincBias_ba_bg.block<9,3>(0,3);
  JincBias_bg_ba.block<9,3>(0,3) = JincBias_ba_bg.block<9,3>(0,0);

  Eigen::Matrix<double,9,15> Jinc_xs = Eigen::Matrix<double,9,15>::Zero();
  Jinc_xs.block<9,6>(0,9) = JincBias_bg_ba;

  m.Phi = m.F + m.G * Jinc_xs;
  return m;
}

static inline Eigen::Matrix<double,15,15> PropCov9(
    const Maps9& m,
    const Eigen::Matrix<double,15,15>& Sigma_s,
    const Eigen::Matrix<double,9,9>& Sigma_inc9,
    const Eigen::Matrix<double,6,6>& Qb_cont, // IMPORTANT: should match okvis bias order [bg ba]
    double dt) {

  Eigen::Matrix<double,15,15> Sigma =
      m.F * Sigma_s * m.F.transpose()
    + m.G * Sigma_inc9 * m.G.transpose();

  Eigen::Matrix<double,15,6> Gb = Eigen::Matrix<double,15,6>::Zero();
  Gb.block<6,6>(9,0) = Eigen::Matrix<double,6,6>::Identity();
  Sigma += Gb * (Qb_cont * dt) * Gb.transpose();
  return Sigma;
}

int main() {
  std::cout << "\n=== TEST: PropagationByPreintegration ===\n";
  int seed = 0;
  CovPropConfig<swift_vio::Imu_BG_BA> cpc(false, true, seed);
  okvis::kinematics::Transformation T_WS =
      okvis::kinematics::Transformation(cpc.get_p_WS_W0(), cpc.get_q_WS0());
  Eigen::Vector3d speed = cpc.get_v_WS0();
  Eigen::Matrix<double, 6, 1> bias = cpc.get_bias0();
  okvis::timing::Timer timer("RK4", false);
  Eigen::Matrix<double, 15, 15> covRK4, jacobianRK4;
  covRK4.setZero();
  jacobianRK4.setIdentity();

  swift_vio::Imu_BG_BA imuModel;
  imuModel.updateParameters(bias.data(), cpc.getImuExtraParamPtr());
  int numUsedImuMeasurements = swift_vio::ImuOdometry::propagation_RungeKutta(
      cpc.get_imu_measurements(), cpc.get_imu_params(), T_WS, speed,
      imuModel, cpc.get_meas_begin_time(), cpc.get_meas_end_time(), &covRK4, &jacobianRK4);
  double timeElapsed = timer.stop();

  // ---- initial mean state ----
  gtsam::Rot3 Rws = gtsam::Rot3::Expmap(Eigen::Vector3d(0.2, -0.1, 0.05));
  Eigen::Vector3d pws(1.0, 2.0, 0.5);
  Eigen::Vector3d vws(0.5, -0.3, 0.2);

  // ---- start covariance in OKVIS order [p,theta,v,bg,ba] ----
  Eigen::Matrix<double,15,15> Sigma_s = Eigen::Matrix<double,15,15>::Identity() * 1e-6;

  // ---- GTSAM params for *combined* preintegration ----
  auto pimParams = gtsam::PreintegrationCombinedParams::MakeSharedU(9.81);

  // Measurement noise covariances (units: (rad/s)^2 and (m/s^2)^2)
  const double sigma_g = 1e-2;   // gyro noise std [rad/s]/sqrt(Hz) (placeholder)
  const double sigma_a = 1e-1;   // accel noise std [m/s^2]/sqrt(Hz) (placeholder)
  pimParams->gyroscopeCovariance     = (sigma_g * sigma_g) * gtsam::I_3x3;
  pimParams->accelerometerCovariance = (sigma_a * sigma_a) * gtsam::I_3x3;

  // Integration error covariance (discretization/modeling)
  pimParams->integrationCovariance   = 1e-8 * gtsam::I_3x3;

  // Bias random walk covariances (units: (rad/s)^2 and (m/s^2)^2 per second)
  // These drive the *bias evolution* in the combined factor.
  const double sigma_bg = 1e-5;  // gyro bias RW std (placeholder)
  const double sigma_ba = 1e-4;  // accel bias RW std (placeholder)
  pimParams->biasOmegaCovariance = (sigma_bg * sigma_bg) * gtsam::I_3x3;
  pimParams->biasAccCovariance   = (sigma_ba * sigma_ba) * gtsam::I_3x3;

  // Initial bias (ConstantBias takes (accBias, gyroBias))
  gtsam::imuBias::ConstantBias bias_gtsam(
      gtsam::Vector3(0,0,0),  // accel bias
      gtsam::Vector3(0,0,0)   // gyro bias
  );

  // Construct combined preintegrator
  gtsam::PreintegratedCombinedMeasurements pim(pimParams, bias_gtsam);

  // ---- integrate IMU ----
  double dt = 0.01;
  int N = 100;
  for (int k = 0; k < N; ++k) {
    gtsam::Vector3 omega(0.01, -0.02, 0.015);
    gtsam::Vector3 acc(0.2, 0.1, -9.7);
    pim.integrateMeasurement(acc, omega, dt);
  }

  // ---- mean propagation via gtsam NavState predict (using increment) ----
  gtsam::NavState s0(Rws, vws, pws);
  gtsam::NavState s1 = pim.predict(s0, bias_gtsam);

  // ---- pull increments from manifold preint ----
  Eigen::Matrix3d dR = pim.deltaRij().matrix();
  Eigen::Vector3d dP = pim.deltaPij();
  Eigen::Vector3d dV = pim.deltaVij();
  double DT = pim.deltaTij();

  // ---- sanity: mean reconstruction check ----
  Eigen::Vector3d g(0,0,-9.81);
  Eigen::Vector3d p_recon = pws + vws * DT + 0.5 * g * DT * DT + Rws.matrix() * dP;
  Eigen::Vector3d v_recon = vws + g * DT + Rws.matrix() * dV;

  ::check_p_near(p_recon, s1.position(), 1e-6);
  ::check_v_near(v_recon, s1.velocity(), 1e-6);
  std::cout << "✔ Mean mapping OK" << std::endl;

  // ---- build bias Jacobian from del* blocks ----
  Eigen::Matrix<double,9,6> JincBias_ba_bg = BuildJincBias_ManifoldPreint(
      pim.delRdelBiasOmega(),
      pim.delPdelBiasAcc(),
      pim.delPdelBiasOmega(),
      pim.delVdelBiasAcc(),
      pim.delVdelBiasOmega());
  // ---- get 9x9 increment covariance ----
  // NOTE: ManifoldPreintegration usually provides a 9x9 covariance for [theta,p,v].
  Eigen::Matrix<double,9,9> Sigma_inc9 = pim.preintMeasCov();
  // ---- build maps and propagate covariance ----
  Maps9 maps = BuildMaps9(Rws.matrix(), dV, DT, JincBias_ba_bg);

  // Bias RW covariance (continuous). OKVIS bias order is [bg ba] in our state.
  // If you know your values from config, use them here.
  Eigen::Matrix<double,6,6> Qb_okvis = Eigen::Matrix<double,6,6>::Zero();
  Qb_okvis.block<3,3>(0,0) = 1e-6 * Eigen::Matrix3d::Identity(); // bg RW
  Qb_okvis.block<3,3>(3,3) = 1e-6 * Eigen::Matrix3d::Identity(); // ba RW

  Eigen::Matrix<double,15,15> Sigma_e_preint =
      PropCov9(maps, Sigma_s, Sigma_inc9, Qb_okvis, DT);

  assert(Sigma_e_preint.allFinite());
  std::cout << "✔ Preint-based covariance finite" << std::endl;

  // Then compare:
  //  - Phi_rk4 vs maps.Phi (or vs maps.F + maps.G*Jinc_xs)
  //  - Sigma_e_rk4 vs Sigma_e_preint

  std::cout << "\n=== PASSED (until RK4 comparisons are wired) ===\n";
  return 0;
}
