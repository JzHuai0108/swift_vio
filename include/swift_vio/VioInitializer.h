#ifndef VIOINITIALIZER_H
#define VIOINITIALIZER_H

#include <swift_vio/EstimatorBase.h>

namespace swift_vio {
class VioInitializer : public EstimatorBase
{
public:
  VioInitializer();

  void estimate(std::shared_ptr<const VisualMatcherOutput> featureMatches) override;

  uint64_t numNFrames_;

};

}  // namespace swift_vio
#endif // VIOINITIALIZER_H
