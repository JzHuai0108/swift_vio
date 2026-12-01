#include "swift_vio/EkfUpdater.h"

#include <Eigen/Cholesky>
#include <Eigen/QR>

#include <gflags/gflags.h>
#include <glog/logging.h>

#include <vio/eigen_utils.h>

#include <swift_vio/imu/odeHybrid.hpp>

DEFINE_double(max_inc_tol, 10,
              "the tolerance of the lpNorm of an EKF state update");

namespace swift_vio {
PreconditionedEkfUpdater::PreconditionedEkfUpdater(const Eigen::MatrixXd &cov,
                                                   int obsVarStartIndex,
                                                   int variableDim)
    : DefaultEkfUpdater(cov, obsVarStartIndex, variableDim) {}

PreconditionedEkfUpdater::~PreconditionedEkfUpdater() {}

Eigen::Matrix<double, Eigen::Dynamic, 1>
PreconditionedEkfUpdater::computeCorrection(
    const Eigen::MatrixXd &T_H,
    const Eigen::Matrix<double, Eigen::Dynamic, 1> &r_q,
    const Eigen::MatrixXd &R_q,
    const Eigen::Matrix<double, Eigen::Dynamic, 1> *totalCorrection) {
  Eigen::MatrixXd Py = T_H *
                           covRef_.block(observationVariableStartIndex_,
                                          observationVariableStartIndex_,
                                          variableDim_, variableDim_) *
                           T_H.transpose() +
                       R_q;

  typedef Eigen::Matrix<double, Eigen::Dynamic, 1> VecX;
  VecX SVec =
      (Py.diagonal().cwiseAbs() + VecX::Constant(Py.cols(), 1)).cwiseSqrt();
  VecX SVecI = SVec.cwiseInverse();

  PyScaled_ = SVecI.asDiagonal() * Py * SVecI.asDiagonal();
  HScaled_ = SVecI.asDiagonal() * T_H;
  RScaled_ = SVecI.asDiagonal() * R_q * SVecI.asDiagonal();
  VecX rqScaled = SVecI.asDiagonal() * r_q;

  Eigen::LLT<Eigen::MatrixXd> llt_py(PyScaled_);
  if (llt_py.info() != Eigen::Success) {
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr_decomp(PyScaled_);
    std::cout << "PyScaled diagonal\n"
              << PyScaled_.diagonal().transpose() << "\n";
    std::cout << "PyScaled " << PyScaled_.rows() << "x" << PyScaled_.cols()
              << " condition number "
              << vio::getConditionNumberOfMatrix(PyScaled_) << " and rank "
              << qr_decomp.rank() << std::endl;
    OKVIS_ASSERT_TRUE(Exception, false, "LLT failed for PyScaled!");
  }

  //  Eigen::MatrixXd PyScaledInv(PyScaled_.rows(), PyScaled_.cols());
  //  PyScaledInv.setIdentity();
  //  llt_py.solveInPlace(PyScaledInv);
  //  Eigen::MatrixXd KScaled =
  //      (covRef_.block(0, observationVariableStartIndex_, covDim_,
  //                         variableDim_) *
  //       T_H.transpose()) *
  //      SVecI.asDiagonal() * PyScaledInv;

  // There is not much difference between the above and the below approach
  Eigen::MatrixXd KScaled_transpose =
      llt_py.solve(SVecI.asDiagonal() *
                   (T_H * covRef_
                              .block(0, observationVariableStartIndex_,
                                     covDim_, variableDim_)
                              .transpose()));
  KScaled_ = KScaled_transpose.transpose();

  // State correction
  Eigen::Matrix<double, Eigen::Dynamic, 1> deltaX;
  if (totalCorrection == nullptr) {
    deltaX = KScaled_ * rqScaled;
  } else {
    deltaX = KScaled_ * (rqScaled - SVecI.asDiagonal() * T_H *
                                        totalCorrection->segment(
                                            observationVariableStartIndex_,
                                            variableDim_)) + (*totalCorrection);
  }
  if (!deltaX.allFinite()) {
    std::cout << "allfinite? KScaled " << KScaled_.allFinite() << " rqScaled "
              << rqScaled.allFinite() << " SVec1 " << SVecI.allFinite()
              << " T_H " << T_H.allFinite() << " cov_ref block a "
              << covRef_
                     .block(0, observationVariableStartIndex_, covDim_,
                            variableDim_)
                     .allFinite()
              << " block b "
              << covRef_.block(observationVariableStartIndex_,
                                observationVariableStartIndex_,
                                variableDim_, variableDim_).allFinite()
              << " R_q " << R_q.allFinite() << std::endl;
    OKVIS_ASSERT_TRUE(Exception, false, "nan in kalman filter");
  }

  double incNorm = deltaX.head(std::min(15, covDim_)).lpNorm<Eigen::Infinity>();
  if (incNorm > FLAGS_max_inc_tol) {
    VLOG(0) << "Correction in norm " << incNorm << " is greater than "
                 << FLAGS_max_inc_tol << ".\nPyScaled of condition number: "
                 << vio::getConditionNumberOfMatrix(PyScaled_)
                 << "\ndeltaX: " << deltaX.transpose();
  }
  return deltaX;
}

void PreconditionedEkfUpdater::updateCovariance(
    Eigen::MatrixXd *cov_ptr) const {
  DefaultEkfUpdater::updateCovariance(cov_ptr);
}

DefaultEkfUpdater::DefaultEkfUpdater(const Eigen::MatrixXd &cov,
                                     int obsVarStartIndex, int variableDim)
    : covRef_(cov),
      covDim_(covRef_.rows()),
      observationVariableStartIndex_(obsVarStartIndex),
      variableDim_(variableDim) {
  if (!covRef_.allFinite()) {
    std::cout << "Input cov not finite\n";
  }
}

DefaultEkfUpdater::~DefaultEkfUpdater() {}

Eigen::Matrix<double, Eigen::Dynamic, 1> DefaultEkfUpdater::computeCorrection(
    const Eigen::MatrixXd &T_H,
    const Eigen::Matrix<double, Eigen::Dynamic, 1> &r_q,
    const Eigen::MatrixXd &R_q,
    const Eigen::Matrix<double, Eigen::Dynamic, 1> *totalCorrection) {
  HScaled_ = T_H;
  RScaled_ = R_q;
  PyScaled_ = T_H *
                  covRef_.block(observationVariableStartIndex_,
                                 observationVariableStartIndex_,
                                 variableDim_, variableDim_) *
                  T_H.transpose() +
              R_q;

  const Eigen::Matrix<double, Eigen::Dynamic, 1>& rqScaled = r_q;

  Eigen::LLT<Eigen::MatrixXd> llt_py(PyScaled_);
  if (llt_py.info() != Eigen::Success) {
    Eigen::ColPivHouseholderQR<Eigen::MatrixXd> qr_decomp(PyScaled_);
    std::cout << "PyScaled diagonal\n"
              << PyScaled_.diagonal().transpose() << "\n";
    std::cout << "PyScaled " << PyScaled_.rows() << "x" << PyScaled_.cols()
              << " condition number "
              << vio::getConditionNumberOfMatrix(PyScaled_) << " and rank "
              << qr_decomp.rank() << std::endl;
    OKVIS_ASSERT_TRUE(Exception, false, "LLT failed for PyScaled!");
  }
  Eigen::MatrixXd KScaled_transpose =
      llt_py.solve((T_H * covRef_
                              .block(0, observationVariableStartIndex_,
                                     covDim_, variableDim_)
                              .transpose()));
  KScaled_ = KScaled_transpose.transpose();

  // State correction
  Eigen::Matrix<double, Eigen::Dynamic, 1> deltaX;
  if (totalCorrection == nullptr) {
    deltaX = KScaled_ * rqScaled;
  } else {
    deltaX =
        KScaled_ * (rqScaled - T_H * totalCorrection->segment(
                                         observationVariableStartIndex_,
                                         variableDim_)) + (*totalCorrection);
  }
  if (!deltaX.allFinite()) {
    std::cout << "allfinite? KScaled " << KScaled_.allFinite() << " rqScaled "
              << rqScaled.allFinite() << " T_H " << T_H.allFinite()
              << " cov_ref block a "
              << covRef_
                     .block(0, observationVariableStartIndex_, covDim_,
                            variableDim_)
                     .allFinite()
              << " block b "
              << covRef_
                     .block(observationVariableStartIndex_,
                            observationVariableStartIndex_, variableDim_,
                            variableDim_)
                     .allFinite()
              << " R_q " << R_q.allFinite() << std::endl;
    OKVIS_ASSERT_TRUE(Exception, false, "nan in kalman filter");
  }

  double incNorm = deltaX.head(std::min(15, covDim_)).lpNorm<Eigen::Infinity>();
  if (incNorm > FLAGS_max_inc_tol) {
    VLOG(0) << "Correction in norm " << incNorm << " is greater than "
                 << FLAGS_max_inc_tol << ".\nPyScaled of condition number: "
                 << vio::getConditionNumberOfMatrix(PyScaled_)
                 << "\ndeltaX: " << deltaX.transpose();
  }
  return deltaX;
}

void DefaultEkfUpdater::updateCovariance(
    Eigen::MatrixXd *cov_ptr) const {
  // Joseph form avoids subtracting two nearly equal, large covariances.
  // Taking absolute diagonal entries cannot repair an indefinite matrix.
  Eigen::MatrixXd A = Eigen::MatrixXd::Identity(covDim_, covDim_);
  A.middleCols(observationVariableStartIndex_, variableDim_) -= KScaled_ * HScaled_;
  Eigen::MatrixXd posterior = A * (*cov_ptr) * A.transpose() +
                             KScaled_ * RScaled_ * KScaled_.transpose();
  *cov_ptr = (0.5 * (posterior + posterior.transpose())).eval();
  OKVIS_ASSERT_TRUE(Exception, cov_ptr->allFinite(), "Non-finite posterior covariance");
}
}  // namespace swift_vio
