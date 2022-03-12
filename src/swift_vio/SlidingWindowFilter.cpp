#include "swift_vio/SlidingWindowFilter.h"

namespace swift_vio {
SlidingWindowFilter::SlidingWindowFilter(const okvis::EstimatorOptions &options) :
  EstimatorBase(), estimatorOptions_(options) {

}

TriangulationStatus SlidingWindowFilter::triangulateMapPoint(
    const MapPoint &mp,
    Eigen::AlignedVector<Eigen::Vector2d> &obsInPixel,
    PointLandmark& pointLandmark,
    std::vector<double> &vSigmai,
    swift_vio::PointSharedData* pointDataPtr,
    std::vector<uint64_t>* orderedCulledFrameIds,
        bool checkDisparity) const {
    TriangulationStatus status;
    return status;
}

bool SlidingWindowFilter::measurementJacobian(
    const PointLandmark& homogeneousPoint,
    const Eigen::Vector2d& obs, size_t observationIndex,
    std::shared_ptr<const swift_vio::PointSharedData> pointDataPtr,
    Eigen::Matrix<double, 2, Eigen::Dynamic>* J_x,
        Eigen::Matrix<double, 2, 3>* J_pfi, Eigen::Vector2d* residual) const {
    return false;
}

MeasurementJacobianStatus SlidingWindowFilter::measurementJacobianAutoDiff(
    const PointLandmark& pointLandmark, const Eigen::Vector2d &obs,
    size_t observationIndex,
    std::shared_ptr<const swift_vio::PointSharedData> pointDataPtr,
    Eigen::Matrix<double, -1, Eigen::Dynamic> *J_x,
        Eigen::Matrix<double, -1, 3> *J_pfi, Eigen::VectorXd *residual) const {
  MeasurementJacobianStatus status;
  return status;
}
}  // namespace swift_vio
