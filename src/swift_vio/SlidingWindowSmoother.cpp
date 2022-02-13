#include "swift_vio/SlidingWindowSmoother.h"

namespace swift_vio {
SlidingWindowSmoother::SlidingWindowSmoother(const okvis::EstimatorOptions &options) {

}

void SlidingWindowSmoother::estimate(std::shared_ptr<const VisualMatcherOutput> featureMatches) {
  int maxIterations = estimatorOptions_.max_iterations;
  int numThreads = estimatorOptions_.numThreads;
  bool verbose = estimatorOptions_.verbose;
}

bool SlidingWindowSmoother::applyMarginalizationStrategy(MapPointVector &removedLandmarks) {

}
}  // namespace swift_vio
