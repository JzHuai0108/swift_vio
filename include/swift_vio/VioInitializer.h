#ifndef VIOINITIALIZER_H
#define VIOINITIALIZER_H

#include <swift_vio/EstimatorBase.h>

namespace swift_vio {
class VioInitializer : public EstimatorBase
{
public:
  VioInitializer(const okvis::EstimatorOptions &options);

  void setPointLandmarkOptions(const swift_vio::PointLandmarkOptions& plOptions) final;

  void estimate(std::shared_ptr<const VisualMatcherOutput> featureMatches) final;

  /**
   * @brief add to the state vector landmarks from the database
   * @param databaseLandmarks
   */
  void addLandmarkStateVariables(const Eigen::AlignedMap<uint64_t, PointAndVariance> &databaseLandmarks) final;

  bool applyMarginalizationStrategy(MapPointVector &removedPoints) final;

private:
  void correctPoseByCameraMotion(
      const RelativePoseMapType &relPoseToPriorFrames,
      okvis::kinematics::Transformation *T_WS, Eigen::Vector3d */*v_WS*/) const;

  okvis::EstimatorOptions estimatorOptions_;

  std::shared_ptr<okvis::ceres::LocalParamizationAdditionalInterfaces> landmarkParamizationPtr_;
  std::shared_ptr< ::ceres::LossFunction> cauchyLossFunctionPtr_; ///< Cauchy loss.
  std::shared_ptr< ::ceres::LossFunction> huberLossFunctionPtr_; ///< Huber loss.

  uint64_t numNFrames_;
};

}  // namespace swift_vio
#endif // VIOINITIALIZER_H
