#ifndef INCLUDE_SWIFT_VIO_FILTER_HELPER_HPP_
#define INCLUDE_SWIFT_VIO_FILTER_HELPER_HPP_

#include <Eigen/Core>
#include <Eigen/StdVector>
#include <vector>

#include <okvis/ceres/Map.hpp>

#include <swift_vio/CameraRig.hpp>
#include <swift_vio/ceres/PoseParameterBlock.hpp>
#include <swift_vio/imu/ImuRig.hpp>
#include <swift_vio/States.h>

namespace swift_vio {
class FilterHelper {
public:
  /**
   * @brief stackJacobianAndResidual fill every entry of H_o, r_o, and R_o by
   * components in vH_o, vr_o, vR_o.
   * @param vH_o
   * @param vr_o
   * @param vR_o
   * @param H_o allocated in advance.
   * @param r_o allocated in advance.
   * @param R_o allocated and initialized to zero in advance.
   */
  static void stackJacobianAndResidual(
      const std::vector<Eigen::MatrixXd,
                        Eigen::aligned_allocator<Eigen::MatrixXd>> &vH_o,
      const std::vector<Eigen::Matrix<double, -1, 1>,
                        Eigen::aligned_allocator<Eigen::Matrix<double, -1, 1>>>
          &vr_o,
      const std::vector<Eigen::MatrixXd,
                        Eigen::aligned_allocator<Eigen::MatrixXd>> &vR_o,
      Eigen::MatrixXd *H_o, Eigen::Matrix<double, -1, 1> *r_o,
      Eigen::MatrixXd *R_o);
  static void shrinkResidual(const Eigen::MatrixXd &H_o,
                             const Eigen::MatrixXd &r_o,
                             const Eigen::MatrixXd &R_o, Eigen::MatrixXd *T_H,
                             Eigen::Matrix<double, Eigen::Dynamic, 1> *r_q,
                             Eigen::MatrixXd *R_q);
  static int pruneSquareMatrix(int rm_state_start, int rm_state_end,
                               Eigen::MatrixXd *state_cov);

  static bool gatingTest(const Eigen::MatrixXd &H, const Eigen::VectorXd &r,
                         const Eigen::MatrixXd &R, const Eigen::MatrixXd &cov,
                         bool useMahalanobis);

  static Eigen::MatrixXd leftNullspaceWithRankCheck(const Eigen::MatrixXd &A,
                                                    int columnRankHint);

  static bool multiplyLeftNullspaceWithGivens(
      Eigen::MatrixXd *Hf, Eigen::MatrixXd *Hx,
      Eigen::Matrix<double, Eigen::Dynamic, 1> *residual, Eigen::MatrixXd *R,
      int columnRankHint);

  static void addCovForClonedNavState(Eigen::MatrixXd *covariance, size_t insertionIndex);

  static void initializeClonedNavStateCov(StateMap *stateMap, Eigen::MatrixXd *covariance, size_t clonedStateStartIdx, size_t gravityIdx);

  static void saveCovariance(const Eigen::MatrixXd &cov, const std::string &outputdir);

  static void initializeNavStateCov(const InitialNavState &initialNavState,
                                    const okvis::ImuParameters &gParams,
                                    Eigen::MatrixXd *covariance, size_t gWStartIndex);

  static void initializeImuStateCov(
      const std::vector<std::shared_ptr<okvis::ImuParameters>> &imuParametersVec,
      const ImuRig &imuRig,
      Eigen::MatrixXd *covariance, States *currentState, size_t imuParamStartIdx);

  static void initializeCameraStateCov(
      const okvis::CameraNoiseParametersVec &cameraNoiseParametersVec,
      const CameraRig &cameraRig, Eigen::MatrixXd *covariance,
      States *currentState, size_t camParamStartIdx);

  static void updateImuStates(const States &currentState,
                              const Eigen::VectorXd &deltaX,
                              const ImuRig &imuRig,
                              std::shared_ptr<okvis::ceres::Map> mapPtr);

  static void updateCameraSensorStates(
      const States &currentState, const Eigen::VectorXd &deltaX,
      const CameraRig &cameraRig, std::shared_ptr<okvis::ceres::Map> mapPtr);

  // we may identify redundant states by their relative poses to the current pose.
  template <typename StateMapT>
  static void findRedundantNavStates(
      const StateMapT &statesMap,
      std::vector<uint64_t>* toRemoveStateIds,
      size_t numImuFrames, size_t minCulledFrames) {
    int closeFrames(0), oldFrames(0);
    uint64_t latestKeyframeId = 0;
    toRemoveStateIds->clear();
    toRemoveStateIds->reserve(minCulledFrames);
    auto rit = statesMap.rbegin();
    for (size_t j = 0; j < numImuFrames; ++j) {
      if (rit->second.isKeyframe && latestKeyframeId == 0) {
        latestKeyframeId = rit->first;
      }
      ++rit;
    }
    for (; rit != statesMap.rend(); ++rit) {
      if (toRemoveStateIds->size() >= minCulledFrames) {
        break;
      }
      if (!rit->second.isKeyframe) {
        toRemoveStateIds->push_back(rit->first);
        ++closeFrames;
      } else {
        if (latestKeyframeId == 0) {
          latestKeyframeId = rit->first;
        }
      }
    }
    if (toRemoveStateIds->size() < minCulledFrames) {
      for (auto it = statesMap.begin(); it != --statesMap.end(); ++it) {
        if (it->first == latestKeyframeId) {
          break;
        }
        if (it->second.isKeyframe) {
          toRemoveStateIds->push_back(it->first);
          ++oldFrames;
        }
        if (toRemoveStateIds->size() >= minCulledFrames)
          break;
      }
    }
    sort(toRemoveStateIds->begin(), toRemoveStateIds->end());
  }

  template <typename StateMapT>
  static void
  findRedundantNavStates(const StateMapT &statesMap,
                         std::shared_ptr<const okvis::ceres::Map> mapPtr,
                         std::vector<uint64_t> *toRemoveStateIds,
                         size_t numImuFrames, size_t minCulledFrames) {
    toRemoveStateIds->clear();
    toRemoveStateIds->reserve(minCulledFrames);
    auto rit = statesMap.rbegin();
    for (size_t j = 0; j < numImuFrames; ++j) {
      ++rit;
    }
    for (; rit != statesMap.rend(); ++rit) {
      if (toRemoveStateIds->size() >= minCulledFrames) {
        break;
      }
      if (!rit->second.isKeyframe) {
        toRemoveStateIds->push_back(rit->first);
      }
    }
    if (toRemoveStateIds->size() < minCulledFrames) {
      // pick up the keyframes most distant to the current frame.
      okvis::kinematics::Transformation T_WBc =
          std::static_pointer_cast<const PoseParameterBlock>(
              mapPtr->parameterBlockPtr(statesMap.rbegin()->first))
              ->estimate();
      std::vector<std::pair<uint64_t, double>> keyframeIdToDistances;
      keyframeIdToDistances.reserve(4);
      auto rend = statesMap.end();
      for (size_t j = 0; j < numImuFrames; ++j) {
        --rend;
      }
      for (auto it = statesMap.begin(); it != rend; ++it) {
        if (it->second.isKeyframe) {
          okvis::kinematics::Transformation T_WBk =
              std::static_pointer_cast<const PoseParameterBlock>(
                  mapPtr->parameterBlockPtr(it->first))
                  ->estimate();
          double dist = (T_WBc.r() - T_WBk.r()).norm();
          keyframeIdToDistances.emplace_back(it->first, dist);
        }
      }
      std::sort(keyframeIdToDistances.begin(), keyframeIdToDistances.end(),
                [](const std::pair<uint64_t, double> &a,
                   const std::pair<uint64_t, double> &b) -> bool {
                  return a.second > b.second;
                });
      for (auto it = keyframeIdToDistances.begin();
           it != --keyframeIdToDistances.end(); ++it) {
        toRemoveStateIds->push_back(it->first);
        if (toRemoveStateIds->size() >= minCulledFrames) {
          break;
        }
      }
    }
    sort(toRemoveStateIds->begin(), toRemoveStateIds->end());
  }

  /**
   * Chi-square thresholds based on the DOF of state (chi2(0.95,DOF))
   * degrees from 0, 1, 2, ...
   */
  static const double chi2_95percentile[];
};
}  // namespace swift_vio
#endif // INCLUDE_SWIFT_VIO_FILTER_HELPER_HPP_
