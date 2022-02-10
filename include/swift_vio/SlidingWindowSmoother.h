#ifndef SLIDINGWINDOWSMOOTHER_H
#define SLIDINGWINDOWSMOOTHER_H

#include <okvis/Parameters.hpp>
#include <swift_vio/EstimatorBase.h>

namespace swift_vio {
class SlidingWindowSmoother : public EstimatorBase
{
public:
  SlidingWindowSmoother(const okvis::Optimization &options);
};
}  // namespace swift_vio
#endif // SLIDINGWINDOWSMOOTHER_H
