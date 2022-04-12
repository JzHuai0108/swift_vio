#include <swift_vio/MultiFrame.hpp>

namespace swift_vio {
std::shared_ptr<MultiFrame>
adaptMultiFramePtr(std::shared_ptr<const okvis::MultiFrame> mf) {
  std::shared_ptr<MultiFrame> mfptr(
      new MultiFrame(mf->numFrames(), mf->timestamp(), mf->id()));
  for (size_t i = 0; i < mf->numFrames(); ++i) {
    mfptr->setTimestamp(i, mf->timestamp(i));
    mfptr->resetKeypoints(i, mf->getKeypoints(i));
    mfptr->resetDescriptors(i, mf->getDescriptors(i));  // shallow copy
    mfptr->setImage(i, mf->image(i));  // shallow copy
  }
  return mfptr;
}

} // namespace swift_vio
