#ifndef VISUALMAP_H
#define VISUALMAP_H

#include <okvis/ceres/Map.hpp>
#include "swift_vio/States.h"
#include "swift_vio/imu/ImuRig.hpp"
#include "swift_vio/CameraRig.hpp"
#include "swift_vio/MapPoint.h"
#include "swift_vio/memory.h"
#include "DBoW2/DBoW2.h"

namespace swift_vio {
class VisualSubmap {
    std::unordered_map<uint64_t, const okvis::MultiFramePtr> multiFramePtrMap; ///< All keyframes
    PointMap landmarksMap_; ///< All landmarks and observations in keyframes
    Eigen::AlignedVector<okvis::kinematics::Transformation> T_WS_list;
    std::unordered_map<uint64_t, std::vector<std::vector<uint64_t>>> nframeToLandmarkIds;
};

class VisualMap
{
public:
  VisualMap();

  void getSubmap(okvis::kinematics::Transformation queryPose, VisualSubmap *submap);

  void addKeyframeAndLandmarks();

  std::unordered_map<uint64_t, DBoW2::BowVector> featureVectorMap_; ///< Feature vectors for keyframes

  std::map<uint64_t, const okvis::MultiFramePtr> multiFramePtrMap_; ///< All keyframes

  PointMap landmarksMap_; ///< All landmarks and observations in keyframes

  StateMap stateMap_; ///< States corresponding to keyframes

  std::unordered_map<uint64_t, std::vector<std::vector<uint64_t>>> nframeToLandmarkIds;

  std::shared_ptr<okvis::ceres::Map> mapPtr_; ///< For generality, we keep state variables in okvis::Map.

  swift_vio::CameraRig cameraRig_;

  swift_vio::ImuRig imuRig_;
};

}  // namespace swift_vio

#endif // VISUALMAP_H
