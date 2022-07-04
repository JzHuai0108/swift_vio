/**
 *@file  MSCKF.hpp
 *@brief Header of VIO with multi-state constraints.
 *@obsolete, use SlidingWindowFilter instead.
 */

#ifndef INCLUDE_SWIFT_VIO_MSCKF_HPP_
#define INCLUDE_SWIFT_VIO_MSCKF_HPP_

#include <array>
#include <memory>
#include <mutex>

#include <ceres/ceres.h>
#include <okvis/kinematics/Transformation.hpp>

#include <swift_vio/HybridFilter.hpp>
#include <okvis/FrameTypedefs.hpp>
#include <okvis/Measurements.hpp>
#include <okvis/MultiFrame.hpp>
#include <okvis/Variables.hpp>
#include <okvis/assert_macros.hpp>
#include <okvis/ceres/CeresIterationCallback.hpp>
#include <okvis/ceres/Map.hpp>
#include <okvis/ceres/MarginalizationError.hpp>
#include <okvis/ceres/ReprojectionError.hpp>
#include <okvis/ceres/SpeedAndBiasParameterBlock.hpp>

namespace swift_vio {
/**
 * @obsolete Use SlidingWindowFilter instead.
 * @brief The MSCKF with the first estimate Jacobian technique.
 * It does not include landmarks in the state vector but supports iterative EKF.
 */
class MSCKF : public HybridFilter {
 public:
  OKVIS_DEFINE_EXCEPTION(Exception, std::runtime_error)
  EIGEN_MAKE_ALIGNED_OPERATOR_NEW

  /**
   * @brief The default constructor.
   */
  MSCKF();

  /**
   * @brief Constructor if a ceres map is already available.
   * @param mapPtr Shared pointer to ceres map.
   */
  MSCKF(std::shared_ptr<okvis::ceres::Map> mapPtr);

  virtual ~MSCKF();

  void optimize(size_t numIter, size_t numThreads = 1,
                bool verbose = false) final;

  FeatureJacobianStatus
  featureJacobian(const okvis::MapPoint &mp, swift_vio::PointLandmark *pointLandmark,
                  swift_vio::PointSharedData *pointSharedData,
                  Eigen::MatrixXd &H_oi,
                  Eigen::Matrix<double, Eigen::Dynamic, 1> &r_oi,
                  Eigen::MatrixXd &R_oi,
                  Eigen::Matrix<double, Eigen::Dynamic, 3> *pH_fi = nullptr,
                  std::vector<uint64_t> *involved_frame_ids = nullptr) const override;

  FeatureJacobianStatus featureJacobianGeneric(
      const okvis::MapPoint &mp, swift_vio::PointLandmark *pointLandmark,
      swift_vio::PointSharedData *pointSharedData,
      Eigen::MatrixXd &H_oi,
      Eigen::Matrix<double, Eigen::Dynamic, 1> &r_oi, Eigen::MatrixXd &R_oi,
      Eigen::Matrix<double, Eigen::Dynamic, 3> *pH_fi = nullptr,
      std::vector<uint64_t> *involved_frame_ids = nullptr) const;

  int computeStackedJacobianAndResidual(
      Eigen::MatrixXd *T_H, Eigen::Matrix<double, Eigen::Dynamic, 1> *r_q,
      Eigen::MatrixXd *R_q) final;

  bool tryToInitialize(std::shared_ptr<const okvis::MultiFrame> multiFrame,
                       bool translated) final;

};
}  // namespace swift_vio

#endif  // INCLUDE_SWIFT_VIO_MSCKF_HPP_
