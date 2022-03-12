#ifndef SLIDINGWINDOWFILTER_H
#define SLIDINGWINDOWFILTER_H

#include <okvis/Parameters.hpp>
#include <swift_vio/EstimatorBase.h>
#include <swift_vio/PointLandmark.hpp>
#include <swift_vio/PointSharedData.hpp>
#include <swift_vio/memory.h>

namespace swift_vio {
class SlidingWindowFilter : public EstimatorBase
{
public:
  SlidingWindowFilter(const okvis::EstimatorOptions &options);

  /**
   * @brief triangulateMapPoint initialize a landmark with proper
   * parameterization. If not PAP, then it does not support rays which arise
   * from static mode, pure rotation, or points at infinity. Assume the same
   * camera model for all observations, and rolling shutter effect is not
   * accounted for in triangulation.
   * This function will determine the anchor frames if applicable.
   * @param mp
   * @param obsInPixel
   * @param frameIds, id of frames observing this feature in the ascending order
   *    because the MapPoint.observations is an ordinary ordered map
   * @param pointLandmark, stores [X,Y,Z,1] in the global frame,
   *  or [X,Y,Z,1] in the anchor frame,
   *  or [cos\theta, sin\theta, n_x, n_y, n_z] depending on anchorSeqId.
   * @param vSigmai, the diagonal elements of the observation noise matrix, in
   *    pixels, size 2Nx1
   * @param pointDataPtr[in/out] shared data of the map point for computing
   * poses and velocity at observation.
   * The anchor frames will be set depending on the landmarkModelId_.
   * If 0, none anchor.
   * else if 1, last frame (of orderedCulledFrameIds if not null) observing the map point
   * else if 2, last frame (of orderedCulledFrameIds if not null) is main anchor,
   * first frame is associate anchor.
   * @param orderedCulledFrameIds[in/out] Ordered Ids of frames to be used for
   * update, e.g., in marginalization. Some frame Ids may be erased in this
   * function due to bad back projection.
   * @return true if triangulation successful
   */
  swift_vio::TriangulationStatus triangulateMapPoint(
      const MapPoint &mp,
      Eigen::AlignedVector<Eigen::Vector2d> &obsInPixel,
      PointLandmark& pointLandmark,
      std::vector<double> &vSigmai,
      swift_vio::PointSharedData* pointDataPtr,
      std::vector<uint64_t>* orderedCulledFrameIds,
      bool checkDisparity = false) const;


  /**
   * @brief measurementJacobian compute Jacobians for a reprojection residual error.
   * @warning Both poseId and anchorId should be older than the latest frame Id.
   * @param homogeneousPoint, if landmarkModel is AIDP,
   * \f$[\alpha, \beta, 1, \rho] = [X, Y, Z, 1]^C_a / Z^C_a\f$,
   * if landmarkModel is HPP, \f$[X,Y,Z,1]^W\f$.
   * \f $[\alpha, \beta, 1]^T = \rho p_{C{t(i, a)}} \f$ or
   * \f $[\alpha, \beta, 1]^T = \rho p_{C{t(a)}} \f$
   * \f $t(a) \f$ is the epoch of the anchor state/frame.
   * \f $t(i, a) \f$ is the observation epoch of feature i in anchor frame a.
   * @param obs image observation in pixels.
   * @param observationIndex index of the observation inside the point's shared data.
   * @param pointDataPtr shared data of the point.
   * @param J_x Jacobians of the image observation relative to the gravity direction,
   * camera parameters, and cloned states. It ought to be allocated in advance.
   * @param J_pfi Jacobian of the image observation relative to landmark parameters, e.g., [\alpha, \beta, \rho].
   * @param residual
   * @return true if Jacobians are computed successfully.
   */
  bool measurementJacobian(
      const PointLandmark& homogeneousPoint,
      const Eigen::Vector2d& obs, size_t observationIndex,
      std::shared_ptr<const swift_vio::PointSharedData> pointDataPtr,
      Eigen::Matrix<double, 2, Eigen::Dynamic>* J_x,
      Eigen::Matrix<double, 2, 3>* J_pfi, Eigen::Vector2d* residual) const;

  /**
   * @brief test measurementJacobian with auto diff on a ceres solver cost function.
   * @param pointLandmark
   * @param obs
   * @param observationIndex
   * @param pointDataPtr
   * @param J_x
   * @param J_pfi
   * @param residual
   * @return
   */
  swift_vio::MeasurementJacobianStatus measurementJacobianAutoDiff(
      const PointLandmark& pointLandmark, const Eigen::Vector2d &obs,
      size_t observationIndex,
      std::shared_ptr<const swift_vio::PointSharedData> pointDataPtr,
      Eigen::Matrix<double, -1, Eigen::Dynamic> *J_x,
      Eigen::Matrix<double, -1, 3> *J_pfi, Eigen::VectorXd *residual) const;

  /**
   * @brief minimalDimOfAllCameraParams
   * @warning call this no earlier than first call of addStates().
   * @return
   */
  inline size_t minimalDimOfAllCameraParams() const {
    size_t totalCamDim = statesMap_.rbegin()
                             ->second.sensors.at(SensorStates::Camera)
                             .back()
                             .at(CameraSensorStates::TR)
                             .startIndexInCov +
                         1;
    size_t totalImuDim = statesMap_.rbegin()
                             ->second.sensors.at(SensorStates::Camera)
                             .at(0u)
                             .at(CameraSensorStates::T_XCi)
                             .startIndexInCov;
    return totalCamDim - totalImuDim;
  }

  // error state: \delta p, \alpha for q, \delta v
  // state: \pi_{B_i}(=[p_{B_i}^G, q_{B_i}^G, v_{B_i}^G])
  static const int kClonedStateMinimalDimen = 9;

protected:
  okvis::EstimatorOptions estimatorOptions_;
};
}  // namespace swift_vio

#endif // SLIDINGWINDOWFILTER_H
