#ifndef SLIDINGWINDOWSMOOTHER_H
#define SLIDINGWINDOWSMOOTHER_H

#include <okvis/Parameters.hpp>
#include <swift_vio/EstimatorBase.h>

namespace swift_vio {
class SlidingWindowSmoother : public EstimatorBase
{
public:
  SlidingWindowSmoother(const okvis::EstimatorOptions &options);

//  bool addStates(okvis::MultiFramePtr, const okvis::ImuMeasurementDeque &, bool) final;

  void estimate(std::shared_ptr<const VisualMatcherOutput> featureMatches) final;

  bool applyMarginalizationStrategy(MapPointVector &) final;
};
}  // namespace swift_vio
#endif // SLIDINGWINDOWSMOOTHER_H
