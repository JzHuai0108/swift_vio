
/**
 * @file KeyframeDescriptorMatchingAlgorithm.cpp
 * @brief Source file for the KeyframeDescriptorMatchingAlgorithm class.
 * @author Stefan Leutenegger
 * @author Andreas Forster
 */

#include <feature_tracker/KeyframeDescriptorMatchingAlgorithm.hpp>
#include <okvis/ceres/ReprojectionError.hpp>
#include <okvis/IdProvider.hpp>
#include <okvis/cameras/CameraBase.hpp>
#include <okvis/MultiFrame.hpp>

// cameras and distortions
#include <okvis/cameras/PinholeCamera.hpp>
#include <okvis/cameras/EquidistantDistortion.hpp>
#include <okvis/cameras/RadialTangentialDistortion.hpp>
#include <okvis/cameras/RadialTangentialDistortion8.hpp>
#include <okvis/cameras/FovDistortion.hpp>

#include <opencv2/features2d/features2d.hpp> // for cv::KeyPoint

namespace swift_vio {

// Constructor.
template<class CAMERA_GEOMETRY_T>
KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::KeyframeDescriptorMatchingAlgorithm(
    okvis::EstimatorBase& estimator, int matchingType,
    const BinaryDescriptorDistanceCallback &callback,
    float distanceThreshold,
    bool usePoseUncertainty) {
  matchingType_ = matchingType;
  distanceCallback_ = callback;
  distanceThreshold_ = distanceThreshold;
  estimator_ = &estimator;
  usePoseUncertainty_ = usePoseUncertainty;
}

template<class CAMERA_GEOMETRY_T>
KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::~KeyframeDescriptorMatchingAlgorithm() {

}

// Set which frames to match.
template<class CAMERA_GEOMETRY_T>
void KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::setFrames(
    uint64_t mfIdA, uint64_t mfIdB, size_t camIdA, size_t camIdB) {

  OKVIS_ASSERT_TRUE(Exception, !(mfIdA == mfIdB && camIdA == camIdB),
                    "trying to match identical frames.");

  // remember indices
  mfIdA_ = mfIdA;
  mfIdB_ = mfIdB;
  camIdA_ = camIdA;
  camIdB_ = camIdB;
  // frames and related information
  frameA_ = estimator_->multiFrame(mfIdA_);
  frameB_ = estimator_->multiFrame(mfIdB_);

  // focal length
  fA_ = frameA_->geometryAs<CAMERA_GEOMETRY_T>(camIdA_)->focalLengthU();
  fB_ = frameB_->geometryAs<CAMERA_GEOMETRY_T>(camIdB_)->focalLengthU();

  // calculate the relative transformations and uncertainties
  // TODO donno, if and what we need here - I'll see
  estimator_->getCameraSensorExtrinsics(mfIdA_, camIdA, T_SaCa_);
  estimator_->getCameraSensorExtrinsics(mfIdB_, camIdB, T_SbCb_);
  estimator_->get_T_WS(mfIdA_, T_WSa_);
  estimator_->get_T_WS(mfIdB_, T_WSb_);
  T_SaW_ = T_WSa_.inverse();
  T_SbW_ = T_WSb_.inverse();
  T_WCa_ = T_WSa_ * T_SaCa_;
  T_WCb_ = T_WSb_ * T_SbCb_;
  T_CaW_ = T_WCa_.inverse();
  T_CbW_ = T_WCb_.inverse();
  T_CaCb_ = T_WCa_.inverse() * T_WCb_;
  T_CbCa_ = T_CaCb_.inverse();

  validRelativeUncertainty_ = false;
}

// Set the matching type.
template<class CAMERA_GEOMETRY_T>
void KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::setMatchingType(
    int matchingType) {
  matchingType_ = matchingType;
}

// This will be called exactly once for each call to DenseMatcher::match().
template<class CAMERA_GEOMETRY_T>
void KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::doSetup() {

  // setup stereo triangulator
  // first, let's get the relative uncertainty.
  okvis::kinematics::Transformation T_CaCb;
  Eigen::Matrix<double, 6, 6> UOplus = Eigen::Matrix<double, 6, 6>::Zero();
  if (usePoseUncertainty_) {
    OKVIS_THROW(Exception, "No pose uncertainty use currently supported");
  } else {
    UOplus.setIdentity();
    UOplus.bottomRightCorner<3, 3>() *= 1e-8;
    uint64_t currentId = estimator_->currentFrameId();
    if (estimator_->isInImuWindow(currentId) && (mfIdA_ != mfIdB_)) {
      okvis::SpeedAndBias speedAndBias;
      estimator_->getSpeedAndBias(currentId, 0, speedAndBias);
      double scale = std::max(1.0, speedAndBias.head<3>().norm());
      UOplus.topLeftCorner<3, 3>() *= (scale * scale) * 1.0e-2;
    } else {
      UOplus.topLeftCorner<3, 3>() *= 4e-8;
    }
  }

  // now set the frames and uncertainty
  probabilisticStereoTriangulator_.resetFrames(frameA_, frameB_, camIdA_,
                                               camIdB_, T_CaCb_, UOplus);

  // reset the match counter
  numMatches_ = 0;
  numUncertainMatches_ = 0;

  const size_t numA = frameA_->numKeypoints(camIdA_);
  skipA_.clear();
  skipA_.resize(numA, false);
  raySigmasA_.resize(numA);


  const size_t numB = frameB_->numKeypoints(camIdB_);
  skipB_.clear();
  skipB_.reserve(numB);
  raySigmasB_.resize(numB);

  for (size_t k = 0; k < numB; ++k) {
    double keypointBStdDev;
    frameB_->getKeypointSize(camIdB_, k, keypointBStdDev);
    keypointBStdDev = 0.8 * keypointBStdDev / 12.0;
    raySigmasB_[k] = sqrt(sqrt(2)) * keypointBStdDev / fB_;

    if (frameB_->landmarkId(camIdB_, k) == 0) {
      skipB_.push_back(false);
      continue;
    }
    if (estimator_->isLandmarkAdded(frameB_->landmarkId(camIdB_, k))) {
      skipB_.push_back(true);  // jhuai: skip already matched 2d keypoints in the newest frame frameB.
    } else {
      skipB_.push_back(false);
    }
  }
}

// What is the size of list A?
template<class CAMERA_GEOMETRY_T>
size_t KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::sizeA() const {
  return frameA_->numKeypoints(camIdA_);
}
// What is the size of list B?
template<class CAMERA_GEOMETRY_T>
size_t KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::sizeB() const {
  return frameB_->numKeypoints(camIdB_);
}

// Set the distance threshold for which matches exceeding it will not be returned as matches.
template<class CAMERA_GEOMETRY_T>
void KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::setDistanceThreshold(
    float distanceThreshold) {
  distanceThreshold_ = distanceThreshold;
}

// Get the distance threshold for which matches exceeding it will not be returned as matches.
template<class CAMERA_GEOMETRY_T>
float KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::distanceThreshold() const {
  return distanceThreshold_;
}

// Geometric verification of a match.
template<class CAMERA_GEOMETRY_T>
bool KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::verifyMatch(
    size_t /*indexA*/, size_t /*indexB*/) const {
  return true; // jhuai: Verification by triangulation may exterminate matches in standstill.
}

// A function that tells you how many times setMatching() will be called.
template<class CAMERA_GEOMETRY_T>
void KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::reserveMatches(
    size_t /*numMatches*/) {
  //_triangulatedPoints.clear();
}

// Get the number of matches.
template<class CAMERA_GEOMETRY_T>
size_t KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::numMatches() {
  return numMatches_;
}

// Get the number of uncertain matches.
template<class CAMERA_GEOMETRY_T>
size_t KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::numUncertainMatches() {
  return numUncertainMatches_;
}

// At the end of the matching step, this function is called once
// for each pair of matches discovered.
template<class CAMERA_GEOMETRY_T>
void KeyframeDescriptorMatchingAlgorithm<CAMERA_GEOMETRY_T>::setBestMatch(
    size_t indexA, size_t indexB, double /*distance*/) {

  // assign correspondences
  uint64_t lmIdA = frameA_->landmarkId(camIdA_, indexA);
  uint64_t lmIdB = frameB_->landmarkId(camIdB_, indexB);

  // check that not both are set
  if (lmIdA != 0 && lmIdB != 0) {
    return;
  }

  // check and adapt landmark status
  bool insertA = lmIdA == 0;
  bool insertB = lmIdB == 0;
  bool insertHomogeneousPointParameterBlock = false;
  uint64_t lmId = 0;  // 0 just to avoid warning
  if (insertA && insertB) {
    // ok, we need to assign a new Id...
    lmId = okvis::IdProvider::instance().newId();
    frameA_->setLandmarkId(camIdA_, indexA, lmId);
    frameB_->setLandmarkId(camIdB_, indexB, lmId);
    lmIdA = lmId;
    lmIdB = lmId;
    // and add it to the graph
    insertHomogeneousPointParameterBlock = true;
  } else {
    if (!insertA) {
      lmId = lmIdA;
      if (!estimator_->isLandmarkAdded(lmId)) {
        // add landmark and observation to the graph
        insertHomogeneousPointParameterBlock = true;
        insertA = true;
      }
    }
    if (!insertB) {
      lmId = lmIdB;
      if (!estimator_->isLandmarkAdded(lmId)) {
        // add landmark and observation to the graph
        insertHomogeneousPointParameterBlock = true;
        insertB = true;
      }
    }
  }
  // add landmark to graph if necessary
  if (insertHomogeneousPointParameterBlock) {
    estimator_->addLandmark(lmId, Eigen::Vector4d(0, 0, 0, 1));
    OKVIS_ASSERT_TRUE(Exception, estimator_->isLandmarkAdded(lmId),
                      lmId<<" not added, bug");
    estimator_->setLandmarkInitialized(lmId, false);
  }

  // in image A
  auto landmarkRef = estimator_->getLandmarkUnsafe(lmId);
  bool observedEarlierA = landmarkRef.hasObservationInImage(mfIdA_, camIdA_);
  if (insertA && !observedEarlierA) {  // ensure no double observations...
    frameA_->setLandmarkId(camIdA_, indexA, lmId);
    lmIdA = lmId;
    // initialize in graph
    OKVIS_ASSERT_TRUE(Exception, estimator_->isLandmarkAdded(lmId),
                      "landmark id=" << lmId<<" not added");
    estimator_->addObservation<camera_geometry_t>(lmId, mfIdA_, camIdA_,
                                                  indexA);
  }

  // in image B
  bool observedEarlierB = landmarkRef.hasObservationInImage(mfIdB_, camIdB_);
  if (insertB && !observedEarlierB) {  // ensure no double observations...
    frameB_->setLandmarkId(camIdB_, indexB, lmId);
    lmIdB = lmId;
    // initialize in graph
    OKVIS_ASSERT_TRUE(Exception, estimator_->isLandmarkAdded(lmId),
                      "landmark " << lmId << " not added");
    estimator_->addObservation<camera_geometry_t>(lmId, mfIdB_, camIdB_,
                                                  indexB);
  }

  numMatches_++;
}

template class KeyframeDescriptorMatchingAlgorithm<
    okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion> > ;

template class KeyframeDescriptorMatchingAlgorithm<
    okvis::cameras::PinholeCamera<okvis::cameras::EquidistantDistortion> > ;

template class KeyframeDescriptorMatchingAlgorithm<
    okvis::cameras::PinholeCamera<okvis::cameras::RadialTangentialDistortion8> > ;

template class KeyframeDescriptorMatchingAlgorithm<
    okvis::cameras::PinholeCamera<okvis::cameras::FovDistortion> > ;

template class KeyframeDescriptorMatchingAlgorithm<okvis::cameras::EUCM>;
}  // namespace swift_vio
