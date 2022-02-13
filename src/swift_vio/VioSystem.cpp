
/**
 * @file VioSystem.cpp
 * @brief Source file for the VioSystem class.
 */

#include <swift_vio/VioSystem.hpp>
#include <map>

#include <Eigen/Core>
#include <glog/logging.h>

#include <okvis/assert_macros.hpp>
#include <okvis/ceres/ImuError.hpp>
#include <loop_closure/KeyframeForLoopDetection.hpp>

#include <swift_vio/checkSensorRig.hpp>
#include <swift_vio/imu/BoundedImuDeque.hpp>

namespace swift_vio {

static const int max_camera_input_queue_size = 10;

// overlap of imu data before and after two consecutive frames [seconds].
// The frontend waits until frame time + camera i's delay +
// temporal_imu_data_overlap for a frame by camera i.

// When inertial data for a feature in the most recent frame are requested, the
// feature's observation time may exceed the latest available IMU data, so
// temporal_imu_data_overlap should be greater than half of the frame readout time,
// assuming a frame is stamped with its central row time.
static const okvis::Duration temporal_imu_data_overlap(0.02);

VioSystem::VioSystem(okvis::VioParameters& parameters,
                             std::shared_ptr<EstimatorBase> estimator,
                             std::shared_ptr<CameraFrontendBase> frontend,
                             std::shared_ptr<swift_vio::LoopClosureMethod> loopClosureMethod)
    : speedAndBiases_propagated_(okvis::SpeedAndBias::Zero()),
      imu_params_(parameters.imu),
      repropagationNeeded_(false),
      frameSynchronizer_(FrameSynchronizer(parameters)),
      lastAddedImageTimestamp_(okvis::Time(0, 0)),
      optimizationDone_(true),
      initializer_(new VioInitializer()),
      estimator_(estimator),
      frontend_(frontend),
      loopClosureModule_(loopClosureMethod),
      parameters_(parameters),
      viewerNamePrefix_("Feature matches for camera"),
      maxImuInputQueueSize_(
          2 * max_camera_input_queue_size * parameters.imu.rate
              / parameters.sensors_information.cameraRate) {
  configureBackend(parameters);
  setBlocking(false);
  init();
}

// Initialises settings and calls startThreads().
void VioSystem::init() {
  assert(parameters_.nCameraSystem.numCameras() > 0);
  numCameras_ = parameters_.nCameraSystem.numCameras();
  numCameraPairs_ = 1;

  lastOptimizedCameraSystem_ = CameraRig::deepCopyPtr(parameters_.nCameraSystem);
  lastOptimizedStateTimestamp_ = okvis::Time(0.0) + EstimatorBase::half_window_;;  // s.t. last_timestamp_ - overlap >= 0 (since okvis::time(-0.02) returns big number)
  lastAddedStateTimestamp_ = okvis::Time(0.0) + EstimatorBase::half_window_;  // s.t. last_timestamp_ - overlap >= 0 (since okvis::time(-0.02) returns big number)

  estimator_->addImu(parameters_.imu);
  estimator_->addCameraSystem(parameters_.nCameraSystem);
  for (size_t i = 0; i < numCameras_; ++i) {
    // parameters_.camera_extrinsics is never set (default 0's)...
    // do they ever change?
    estimator_->addCameraParameterStds(parameters_.camera_extrinsics);
    cameraMeasurementsReceived_.emplace_back(
          std::shared_ptr<okvis::threadsafe::ThreadSafeQueue<std::shared_ptr<okvis::CameraMeasurement> > >
          (new okvis::threadsafe::ThreadSafeQueue<std::shared_ptr<okvis::CameraMeasurement> >()));
  }
  
  // set up windows so things don't crash on Mac OS
  if(parameters_.visualization.displayImages){
    for (size_t im = 0; im < parameters_.nCameraSystem.numCameras(); im++) {
      std::stringstream windowname;
      windowname << viewerNamePrefix_ << " " << im;
  	  cv::namedWindow(windowname.str());
    }
  }
  startThreads();
}

// Start all threads.
void VioSystem::startThreads() {

  // consumer threads
  for (size_t i = 0; i < numCameras_; ++i) {
    frameConsumerThreads_.emplace_back(&VioSystem::frameConsumerLoop, this, i);
  }
  for (size_t i = 0; i < numCameraPairs_; ++i) {
    keypointConsumerThreads_.emplace_back(&VioSystem::matchingLoop, this);
  }
  imuConsumerThread_ = std::thread(&VioSystem::imuConsumerLoop, this);
  positionConsumerThread_ = std::thread(&VioSystem::positionConsumerLoop,
                                        this);
  gpsConsumerThread_ = std::thread(&VioSystem::gpsConsumerLoop, this);
  magnetometerConsumerThread_ = std::thread(
      &VioSystem::magnetometerConsumerLoop, this);
  differentialConsumerThread_ = std::thread(
      &VioSystem::differentialConsumerLoop, this);

  // algorithm threads
  visualizationThread_ = std::thread(&VioSystem::visualizationLoop, this);
  optimizationThread_ = std::thread(&VioSystem::optimizationLoop, this);
  publisherThread_ = std::thread(&VioSystem::publisherLoop, this);
  loopClosureModule_.startThreads();
}

// Destructor. This calls Shutdown() for all threadsafe queues and joins all threads.
VioSystem::~VioSystem() {
  loopClosureModule_.shutdown();
  loopFrames_.Shutdown();

  for (size_t i = 0; i < numCameras_; ++i) {
    cameraMeasurementsReceived_.at(i)->Shutdown();
  }
  keypointMeasurements_.Shutdown();
  matchedFrames_.Shutdown();
  imuMeasurementsReceived_.Shutdown();
  optimizationResults_.Shutdown();
  visualizationData_.Shutdown();
  imuFrameSynchronizer_.shutdown();
  positionMeasurementsReceived_.Shutdown();

  // consumer threads
  for (size_t i = 0; i < numCameras_; ++i) {
    frameConsumerThreads_.at(i).join();
  }
  for (size_t i = 0; i < numCameraPairs_; ++i) {
    keypointConsumerThreads_.at(i).join();
  }
  imuConsumerThread_.join();
  positionConsumerThread_.join();
  gpsConsumerThread_.join();
  magnetometerConsumerThread_.join();
  differentialConsumerThread_.join();
  visualizationThread_.join();
  optimizationThread_.join();
  publisherThread_.join();

#ifndef DEACTIVATE_TIMERS
  LOG(INFO) << okvis::timing::Timing::print();
#endif
}

// Add a new image.
bool VioSystem::addImage(const okvis::Time & stamp, size_t cameraIndex,
                             const cv::Mat & image,
                             const std::vector<cv::KeyPoint> * keypoints,
                             bool* /*asKeyframe*/) {
  assert(cameraIndex<numCameras_);

  if (lastAddedImageTimestamp_ > stamp
      && fabs((lastAddedImageTimestamp_ - stamp).toSec())
          > parameters_.sensors_information.frameTimestampTolerance) {
    LOG(ERROR)
        << "Received image from the past. Dropping the image.";
    return false;
  }
  lastAddedImageTimestamp_ = stamp;

  std::shared_ptr<okvis::CameraMeasurement> frame = std::make_shared<
      okvis::CameraMeasurement>();
  frame->measurement.image = image;
  frame->timeStamp = stamp;
  frame->sensorId = cameraIndex;

  if (keypoints != nullptr) {
    frame->measurement.deliversKeypoints = true;
    frame->measurement.keypoints = *keypoints;
  } else {
    frame->measurement.deliversKeypoints = false;
  }

  if (blocking_) {
    cameraMeasurementsReceived_[cameraIndex]->PushBlockingIfFull(frame, 1);
    return true;
  } else {
    cameraMeasurementsReceived_[cameraIndex]->PushNonBlockingDroppingIfFull(
        frame, max_camera_input_queue_size);
    size_t measSize = cameraMeasurementsReceived_[cameraIndex]->Size();
    if (measSize * 2 > max_camera_input_queue_size) {
      LOG(WARNING) << "Exceptional camera meas size " << measSize;
    }
    return measSize == 1;
  }
}

// Add an abstracted image observation.
bool VioSystem::addKeypoints(
    const okvis::Time & /*stamp*/, size_t /*cameraIndex*/,
    const std::vector<cv::KeyPoint> & /*keypoints*/,
    const std::vector<uint64_t> & /*landmarkIds*/,
    const cv::Mat & /*descriptors*/,
    bool* /*asKeyframe*/) {
  OKVIS_THROW(
      Exception,
      "VioSystem::addKeypoints() not implemented anymore since changes to _keypointMeasurements queue.");
  return false;
}

// Add an IMU measurement.
bool VioSystem::addImuMeasurement(const okvis::Time & stamp,
                                      const Eigen::Vector3d & alpha,
                                      const Eigen::Vector3d & omega) {

  okvis::ImuMeasurement imu_measurement;
  imu_measurement.measurement.accelerometers = alpha;
  imu_measurement.measurement.gyroscopes = omega;
  imu_measurement.timeStamp = stamp;

  if (blocking_) {
    imuMeasurementsReceived_.PushBlockingIfFull(imu_measurement, 1);
    return true;
  } else {
    imuMeasurementsReceived_.PushNonBlockingDroppingIfFull(
        imu_measurement, maxImuInputQueueSize_);
    return imuMeasurementsReceived_.Size() == 1;
  }
}

// Add a position measurement.
void VioSystem::addPositionMeasurement(const okvis::Time & stamp,
                                           const Eigen::Vector3d & position,
                                           const Eigen::Vector3d & positionOffset,
                                           const Eigen::Matrix3d & positionCovariance) {
  okvis::PositionMeasurement position_measurement;
  position_measurement.measurement.position = position;
  position_measurement.measurement.positionOffset = positionOffset;
  position_measurement.measurement.positionCovariance = positionCovariance;
  position_measurement.timeStamp = stamp;

  if (blocking_) {
    positionMeasurementsReceived_.PushBlockingIfFull(position_measurement, 1);
    return;
  } else {
    positionMeasurementsReceived_.PushNonBlockingDroppingIfFull(
        position_measurement, maxPositionInputQueueSize_);
    return;
  }
}

// Add a GPS measurement.
void VioSystem::addGpsMeasurement(const okvis::Time &, double, double,
                                      double, const Eigen::Vector3d &,
                                      const Eigen::Matrix3d &) {
  OKVIS_THROW(Exception, "GPS measurements not supported")
}

// Add a magnetometer measurement.
void VioSystem::addMagnetometerMeasurement(const okvis::Time &,
                                               const Eigen::Vector3d &, double) {
  OKVIS_THROW(Exception, "Magnetometer measurements not supported")
}

// Add a static pressure measurement.
void VioSystem::addBarometerMeasurement(const okvis::Time &, double, double) {

  OKVIS_THROW(Exception, "Barometer measurements not supported")
}

// Add a differential pressure measurement.
void VioSystem::addDifferentialPressureMeasurement(const okvis::Time &,
                                                       double, double) {

  OKVIS_THROW(Exception, "Differential pressure measurements not supported")
}

// Set the blocking variable that indicates whether the addMeasurement() functions
// should return immediately (blocking=false), or only when the processing is complete.
void VioSystem::setBlocking(bool blocking) {
  blocking_ = blocking;
//  loopClosureModule_.setBlocking(blocking);
  // disable time limit for optimization
  if(blocking_) {
    std::lock_guard<std::mutex> lock(estimator_mutex_);
    estimator_->setOptimizationTimeLimit(-1.0,parameters_.optimization.max_iterations);
  }
}

// Loop to process frames from camera with index cameraIndex
void VioSystem::frameConsumerLoop(size_t cameraIndex) {
  okvis::TimerSwitchable beforeDetectTimer("1.1 frameLoopBeforeDetect"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable waitForFrameSynchronizerMutexTimer("1.1.1 waitForFrameSynchronizerMutex"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable addNewFrameToSynchronizerTimer("1.1.2 addNewFrameToSynchronizer"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable waitForStateVariablesMutexTimer("1.1.3 waitForStateVariablesMutex"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable propagationTimer("1.1.4 propagationTimer"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable detectTimer("1.2 detectAndDescribe"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable afterDetectTimer("1.3 afterDetect"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable waitForFrameSynchronizerMutexTimer2("1.3.1 waitForFrameSynchronizerMutex2"+std::to_string(cameraIndex),true);
  okvis::TimerSwitchable waitForMatchingThreadTimer("1.4 waitForMatchingThread"+std::to_string(cameraIndex),true);

  FrameDescriptionTimerRefs timerRefs(beforeDetectTimer, waitForFrameSynchronizerMutexTimer,
                                   addNewFrameToSynchronizerTimer, waitForStateVariablesMutexTimer, propagationTimer,
                                   detectTimer, afterDetectTimer, waitForFrameSynchronizerMutexTimer2, waitForMatchingThreadTimer);

  for (;;) {
   bool terminate = extractVisualFeatures(cameraIndex, timerRefs);
   if (terminate) {
       return;
   }
  }
}

bool VioSystem::extractVisualFeatures(size_t cameraIndex, FrameDescriptionTimerRefs &timerRefs) {
// frontend->detectAndDescribe(frame)
// multiframe = syncer.addNewFrame(frame, keypoints, descriptors);
// if you will, lock latestState_mutex and copy the camera time delays.
// bool done = syncer.detectionCompletedForAllCameras(multiframe->id);
// if (done) {
//   push to the matching queue.
// }

  std::shared_ptr<okvis::CameraMeasurement> frame;
  std::shared_ptr<MultiFrame> multiFrame;
// get data and check for termination request
  if (cameraMeasurementsReceived_[cameraIndex]->PopBlocking(&frame) == false) {
    return true;
  }
  timerRefs.beforeDetectTimer.start();
  { // lock the frame synchronizer
    timerRefs.waitForFrameSynchronizerMutexTimer.start();
    std::lock_guard<std::mutex> lock(frameSynchronizer_mutex_);
    timerRefs.waitForFrameSynchronizerMutexTimer.stop();
    // add new frame to frame synchronizer and get the MultiFrame containing it
    timerRefs.addNewFrameToSynchronizerTimer.start();
    multiFrame = frameSynchronizer_.addNewFrame(frame);
    timerRefs.addNewFrameToSynchronizerTimer.stop();
  } // unlock frameSynchronizer only now as we can be sure that not two states
    // are added for the same timestamp
  okvis::kinematics::Transformation T_WS;
  okvis::Time lastTimestamp;
  okvis::SpeedAndBias speedAndBiases;
  okvis::Duration lastImageDelay;
  // copy last state variables
  {
    timerRefs.waitForStateVariablesMutexTimer.start();
    std::lock_guard<std::mutex> lock(lastState_mutex_);
    timerRefs.waitForStateVariablesMutexTimer.stop();
    T_WS = lastOptimized_T_WS_;
    speedAndBiases.head<3>() = lastOptimizedSpeed_;
    speedAndBiases.segment<3>(3) = lastOptimizedImuRig_->at(0u).getGyroBias();
    speedAndBiases.tail<3>() = lastOptimizedImuRig_->at(0u).getAccelBias();
    lastTimestamp = lastOptimizedStateTimestamp_;
    lastImageDelay.fromSec(
        lastOptimizedCameraSystem_->cameraGeometry(cameraIndex)->imageDelay());
  }

  // get imu messages for predicting the new frame's pose which is used to align
  // its feature descriptors. The IMU propagation starts from time of the last
  // optimized state per the IMU clock, and ends at the predicted time of the
  // new frame per the IMU clock.
  okvis::Time predictedFrameTime =
      multiFrame->timestamp(cameraIndex) + lastImageDelay;
  okvis::Time imuDataEndTime = predictedFrameTime + temporal_imu_data_overlap;
  okvis::Time imuDataBeginTime = lastTimestamp - EstimatorBase::half_window_;

  OKVIS_ASSERT_TRUE_DBG(Exception, imuDataBeginTime < imuDataEndTime,
                        "imu data end time is smaller than begin time.");

  // wait until all relevant imu messages have arrived and check for termination
  // request
  if (imuFrameSynchronizer_.waitForUpToDateImuData(
          okvis::Time(imuDataEndTime)) == false) {
    return true;
  }
  OKVIS_ASSERT_TRUE_DBG(
      Exception, imuDataEndTime < imuMeasurements_.back().timeStamp,
      "Waiting for up to date imu data seems to have failed!");

  okvis::ImuMeasurementDeque imuData =
      swift_vio::getImuMeasurements(imuDataBeginTime, imuDataEndTime,
                                    imuMeasurements_, &imuMeasurements_mutex_);

  // if imu_data is empty, either end_time > begin_time or
  // no measurements in timeframe, should not happen, as we waited for
  // measurements
  if (imuData.size() == 0) {
    timerRefs.beforeDetectTimer.stop();
    return false;
  }

  if (imuData.front().timeStamp > frame->timeStamp) {
    LOG(WARNING) << "Frame is newer than oldest IMU measurement. Dropping it.";
    timerRefs.beforeDetectTimer.stop();
    return false;
  }

  // get T_WC(camIndx) for detectAndDescribe()
  if (frontend_->numNFrames() == 0) {
    // first frame ever
    bool success = swift_vio::initPoseFromImu(imuData, T_WS);
    {
      std::lock_guard<std::mutex> lock(lastState_mutex_);
      lastOptimized_T_WS_ = T_WS;
      lastOptimizedSpeed_ = parameters_.initialState.v_WS;
      lastOptimizedImuRig_->at(0).setGyroBias(imu_params_.g0);
      lastOptimizedImuRig_->at(0).setAccelBias(imu_params_.a0);
      lastOptimizedStateTimestamp_ =
          multiFrame->timestamp() +
          okvis::Duration(lastOptimizedCameraSystem_
                              ->cameraGeometry(EstimatorBase::kMainCameraIndex)
                              ->imageDelay());
    }
    OKVIS_ASSERT_TRUE_DBG(
        Exception, success,
        "pose could not be initialized from imu measurements.");
    if (!success) {
      timerRefs.beforeDetectTimer.stop();
      return false;
    }
  } else {
    // get old T_WS
    timerRefs.propagationTimer.start();
    okvis::ceres::ImuError::propagation(imuData, parameters_.imu, T_WS,
                                        speedAndBiases, lastTimestamp,
                                        predictedFrameTime);
    timerRefs.propagationTimer.stop();
  }
  okvis::kinematics::Transformation T_WC =
      T_WS * (*parameters_.nCameraSystem.T_SC(frame->sensorId));
  timerRefs.beforeDetectTimer.stop();

  timerRefs.detectTimer.start();
  //    frontend_->detectAndDescribe(frame->sensorId, multiFrame, T_WC,
  //    nullptr);
  timerRefs.detectTimer.stop();

  timerRefs.afterDetectTimer.start();

  bool push = false;
  { // we now tell frame synchronizer that detectAndDescribe is done for MF with
    // our timestamp
    timerRefs.waitForFrameSynchronizerMutexTimer2.start();
    std::lock_guard<std::mutex> lock(frameSynchronizer_mutex_);
    timerRefs.waitForFrameSynchronizerMutexTimer2.stop();
    frameSynchronizer_.detectionEndedForMultiFrame(multiFrame->id());

    if (frameSynchronizer_.detectionCompletedForAllCameras(multiFrame->id())) {
      //        LOG(INFO) << "detection completed for multiframe with id "<<
      //        multi_frame->id();
      push = true;
    }
  } // unlocking frame synchronizer
  timerRefs.afterDetectTimer.stop();
  if (push) {
    // use queue size 1 to propagate a congestion to the
    // _cameraMeasurementsReceived queue and check for termination request

    timerRefs.waitForMatchingThreadTimer.start();
    if (keypointMeasurements_.PushBlockingIfFull(multiFrame, 1) == false) {
      timerRefs.waitForMatchingThreadTimer.stop();
      return true;
    }
    timerRefs.waitForMatchingThreadTimer.stop();
  }
  return false;
}

// Loop that matches frames with existing frames.
void VioSystem::matchingLoop() {
  okvis::TimerSwitchable prepareToAddStateTimer("2.1 prepareToAddState",true);
  okvis::TimerSwitchable waitForOptimizationTimer("2.2 waitForOptimization",true);
  okvis::TimerSwitchable addStateTimer("2.3 addState",true);
  okvis::TimerSwitchable matchingTimer("2.4 matching",true);

  VisualMatchingTimerRefs timerRefs(prepareToAddStateTimer, waitForOptimizationTimer, addStateTimer, matchingTimer);

  for (;;) {
    bool terminate = matchVisualFeatures(timerRefs);
    if (terminate) {
      return;
    }
  }
}

bool VioSystem::matchVisualFeatures(VisualMatchingTimerRefs &timerRefs) {
    // estimator.getCameraTemporalParams();
    // waitForImuData();
    // estimator.getStateVectorForMatching();
    // predictMotionVariables();
    // CameraDataForEstimator = featureAssociation(estimator.NCameraSystem);
    // CameraDataForEstimator {timeLimit, keyframe id, featureMatches, opticFlow, relativePoses}

  // get new frame
  std::shared_ptr<const MultiFrame> frame;

  // get data and check for termination request
  if (keypointMeasurements_.PopBlocking(&frame) == false)
    return true;

  timerRefs.prepareToAddStateTimer.start();
  // get latest received IMU data which will be used by the estimator to predict poses at image features.
  // To ensure the estimator receive all IMU data, the IMU data need to start from
  // lastAddedStateTimestamp with an overlap.
  // To ensure pose for image features can be predicted, the IMU data should end at the latest frame time.
  // After all, relevant IMU data should have been available because of the wait in frameConsumerLoop.
  okvis::Duration lastMainCameraDelay;
  okvis::Time latestFrameTime(0);
  {
    std::lock_guard<std::mutex> lock(lastState_mutex_);
    lastMainCameraDelay.fromSec(lastOptimizedCameraSystem_->cameraGeometry(EstimatorBase::kMainCameraIndex)->imageDelay());

    for (size_t i = 0u; i < lastOptimizedCameraSystem_->numCameras(); ++i) {
      latestFrameTime = std::max(
          latestFrameTime,
          frame->timestamp(i) +
              okvis::Duration(lastOptimizedCameraSystem_->cameraGeometry(i)
                                  ->imageDelay()));
    }
    // Use the optimized camera system for the upcoming feature association.
//      frame->currentNFrame->setCameraSystem(*lastOptimizedCameraSystem_);
  }
  okvis::Time imuDataEndTime = latestFrameTime + temporal_imu_data_overlap;
  okvis::Time imuDataBeginTime = lastAddedStateTimestamp_ - EstimatorBase::half_window_;
  if (imuDataBeginTime.toSec() == 0.0) {  // first state not yet added
    imuDataBeginTime = minusSafe(frame->timestamp(), EstimatorBase::half_window_);
  }
  // at maximum Duration(.) sec of data is allowed
  if (imuDataEndTime - imuDataBeginTime > okvis::Duration(8)) {
    LOG(WARNING) << "Warn: Too long interval between two frames "
                 << lastAddedStateTimestamp_.toSec() << " and "
                 << frame->timestamp().toSec();
  }
  OKVIS_ASSERT_TRUE_DBG(Exception, imuDataBeginTime < imuDataEndTime,
                        "imu data end time is smaller than begin time."
                            << "current frametimestamp " << frame->timestamp()
                            << " (id: " << frame->id() << "last timestamp "
                            << lastAddedStateTimestamp_);

  // wait until all relevant imu messages have arrived and check for termination request
  if (imuFrameSynchronizer_.waitForUpToDateImuData(
      okvis::Time(imuDataEndTime)) == false)
    return true;
  OKVIS_ASSERT_TRUE_DBG(Exception,
      imuDataEndTime < imuMeasurements_.back().timeStamp,
      "Waiting for up to date imu data seems to have failed!");

  okvis::ImuMeasurementDeque imuData = swift_vio::getImuMeasurements(
      imuDataBeginTime, imuDataEndTime, imuMeasurements_, &imuMeasurements_mutex_);

  timerRefs.prepareToAddStateTimer.stop();
  // if imu_data is empty, either end_time > begin_time or
  // no measurements in timeframe, should not happen, as we waited for measurements
  if (imuData.size() == 0)
    return false;

  // make sure that optimization of last frame is over.
  // If we didn't actually 'pop' the _matchedFrames queue until after optimization this would not be necessary?
  // jhuai: Anyway, we have to wait and lock estimator_mutex.
  {
    timerRefs.waitForOptimizationTimer.start();
    std::unique_lock<std::mutex> l(estimator_mutex_);
    while (!optimizationDone_)
      optimizationNotification_.wait(l);
    timerRefs.waitForOptimizationTimer.stop();
    timerRefs.addStateTimer.start();
    okvis::Time t0Matching = okvis::Time::now();
//      bool asKeyframe = false;
//      if (estimator_->addStates(frame, imuData, asKeyframe)) {
//        // We are strict with the timestamps, though lastAddedStateTimestamp does not need to be so precise.
//        lastAddedStateTimestamp_ = frame->timestamp(EstimatorBase::kMainCameraIndex) + lastMainCameraDelay;
//        addStateTimer.stop();
//      } else {
//        LOG(ERROR) << "Failed to add state! will drop multiframe.";
//        addStateTimer.stop();
//        return false;
//      }

//      // -- matching keypoints, initialising landmarks etc.
//      matchingTimer.start();
//      frontend_->dataAssociation(*estimator_, parameters_, frame, &asKeyframe);

//      matchingTimer.stop();
//      if (asKeyframe)
//        estimator_->setKeyframe(frame->id(), asKeyframe);
    if(!blocking_) {
      double timeLimit = parameters_.optimization.timeLimitForMatchingAndOptimization
                         -(okvis::Time::now()-t0Matching).toSec();
      estimator_->setOptimizationTimeLimit(std::max<double>(0.0, timeLimit),
                                          parameters_.optimization.min_iterations);
    }
    optimizationDone_ = false;
  }  // unlock estimator_mutex_
  std::shared_ptr<VisualMatcherOutput> matcherOutput(new VisualMatcherOutput);
  matcherOutput->currentNFrame.reset(new MultiFrame(*frame));  // Shallow copy the frame to threadsafely use its keypoints and avoid copying the images and descriptors.

  // use queue size 1 to propagate a congestion to the _matchedFrames queue
  if (matchedFrames_.PushBlockingIfFull(matcherOutput, 1) == false)
    return true;
  return false;
}

// Loop to process IMU measurements.
void VioSystem::imuConsumerLoop() {
  okvis::ImuMeasurement data;
  okvis::TimerSwitchable processImuTimer("0 processImuMeasurements",true);
  for (;;) {
    // get data and check for termination request
    if (imuMeasurementsReceived_.PopBlocking(&data) == false)
      return;
    processImuTimer.start();
    okvis::Time start;
    const okvis::Time* end;  // do not need to copy end timestamp
    {
      std::lock_guard<std::mutex> imuLock(imuMeasurements_mutex_);
      OKVIS_ASSERT_TRUE(Exception,
                        imuMeasurements_.empty()
                        || imuMeasurements_.back().timeStamp < data.timeStamp,
                        "IMU measurement from the past received");

      if (parameters_.publishing.publishImuPropagatedState) {
        if (!repropagationNeeded_ && imuMeasurements_.size() > 0) {
          start = imuMeasurements_.back().timeStamp;
        } else {
          start = okvis::Time(0, 0);
        }
        end = &data.timeStamp;
      }
      imuMeasurements_.push_back(data);
    }  // unlock _imuMeasurements_mutex

    if (parameters_.publishing.publishImuPropagatedState && repropagationNeeded_) {
      std::lock_guard<std::mutex> lastStateLock(lastState_mutex_);
      start = lastOptimizedStateTimestamp_;
      T_WS_propagated_ = lastOptimized_T_WS_;
      speedAndBiases_propagated_.head<3>() = lastOptimizedSpeed_;
      speedAndBiases_propagated_.segment<3>(3) =
          lastOptimizedImuRig_->at(0).getGyroBias();
      speedAndBiases_propagated_.tail<3>() =
          lastOptimizedImuRig_->at(0).getAccelBias();
      repropagationNeeded_ = false;
    } // unlock lastState_mutex_

    // notify other threads that imu data with timeStamp is here.
    imuFrameSynchronizer_.gotImuData(data.timeStamp);

    if (parameters_.publishing.publishImuPropagatedState) {
      Eigen::Matrix<double, 15, 15> covariance;
      Eigen::Matrix<double, 15, 15> jacobian;

      if (imuMeasurements_.size() < 2) {
        LOG(WARNING) << "- Skipping propagation as only one IMU measurement "
                        "has been given to frontend."
                     << " Normal when starting up.";
      } else {
        okvis::ceres::ImuError::propagation(
            imuMeasurements_, imu_params_, T_WS_propagated_,
            speedAndBiases_propagated_, start, *end, &covariance, &jacobian);
      }

      OptimizationResults result;
      result.stamp = *end;
      result.T_WS = T_WS_propagated_;
      result.speedAndBiases = speedAndBiases_propagated_;
      result.omega_S = imuMeasurements_.back().measurement.gyroscopes
          - speedAndBiases_propagated_.segment<3>(3);
      for (size_t i = 0; i < parameters_.nCameraSystem.numCameras(); ++i) {
        result.vector_of_T_SCi.push_back(
            okvis::kinematics::Transformation(
                *parameters_.nCameraSystem.T_SC(i)));
      }
      result.onlyPublishLandmarks = false;
      optimizationResults_.PushNonBlockingDroppingIfFull(result,1);
    }
    processImuTimer.stop();
  }
}

// Loop to process position measurements.
void VioSystem::positionConsumerLoop() {
  okvis::PositionMeasurement data;
  for (;;) {
    // get data and check for termination request
    if (positionMeasurementsReceived_.PopBlocking(&data) == false)
      return;
    // collect
    {
      std::lock_guard<std::mutex> positionLock(positionMeasurements_mutex_);
      positionMeasurements_.push_back(data);
    }
  }
}

// Loop to process GPS measurements.
void VioSystem::gpsConsumerLoop() {
}

// Loop to process magnetometer measurements.
void VioSystem::magnetometerConsumerLoop() {
}

// Loop to process differential pressure measurements.
void VioSystem::differentialConsumerLoop() {
}

// Loop that visualizes completed frames.
void VioSystem::visualizationLoop() {
  VioVisualizer visualizer_(parameters_, viewerNamePrefix_);
  for (;;) {
    VioVisualizer::VisualizationData::Ptr new_data;
    if (visualizationData_.PopBlocking(&new_data) == false)
      return;
    //visualizer_.showDebugImages(new_data);
    const bool drawMatches = true;
    std::vector<cv::Mat> out_images(parameters_.nCameraSystem.numCameras());
    if (drawMatches) {
      for (size_t i = 0; i < parameters_.nCameraSystem.numCameras(); ++i) {
        out_images[i] = visualizer_.drawMatches(new_data, i);
      }
    } else {
      for (size_t i = 0; i < parameters_.nCameraSystem.numCameras(); ++i) {
        out_images[i] = visualizer_.drawColoredKeypoints(new_data, i);
      }
    }
    displayImages_.PushNonBlockingDroppingIfFull(out_images,1);
  }
}

// trigger display (needed because OSX won't allow threaded display)
void VioSystem::display() {
  std::vector<cv::Mat> out_images;
  if (displayImages_.Size() == 0)
	return;
  if (displayImages_.PopBlocking(&out_images) == false)
    return;
  // draw
  for (size_t im = 0; im < parameters_.nCameraSystem.numCameras(); im++) {
    std::stringstream windowname;
    windowname << viewerNamePrefix_ << " " << im;
    cv::imshow(windowname.str(), out_images[im]);
  }
  cv::waitKey(1);
}

// Loop that performs the optimization and marginalisation.
void VioSystem::optimizationLoop() {
  okvis::TimerSwitchable optimizationTimer("3.1 optimization",true);
  okvis::TimerSwitchable marginalizationTimer("3.2 marginalization",true);
  okvis::TimerSwitchable afterOptimizationTimer("3.3 afterOptimization",true);

  EstimationTimerRefs timerRefs(optimizationTimer, marginalizationTimer, afterOptimizationTimer);

  for (;;) {
    bool terminate = estimate(timerRefs);
    if (terminate) {
      return;
    }
  }
}

bool VioSystem::estimate(EstimationTimerRefs &timerRefs) {

    // bool initialized = estimator::initialized?
    // if not initialized
    // estimator.addStateVariables();
    // grab IMU data
    // estimator.addImuData();
    // grab camera data
    // estimator.addCameraObservations(CameraData);
    // grab Gps data
    // estimator.addGpsData();
    // estimator.optimize();
    // estimator.getVisualizationData();
    // estimator.getStateVector();
    // else // not initialized
    // estimator.addStateVariables();
    // grab IMU data
    // estimator.addImuData();
    // grab camera data
    // estimator.addCameraObservations();
    // grab Gps data
    // estimator.addGpsData();
    // estimator.optimize();
    // estimator.marginalize();
    // estimator.getVisualizationData();
    // estimator.getStateVector();


  std::shared_ptr<VisualMatcherOutput> matchedFrame;
  VioVisualizer::VisualizationData::Ptr visualizationDataPtr;
  okvis::Time deleteImuMeasurementsUntil(0, 0);

  if (matchedFrames_.PopBlocking(&matchedFrame) == false)
    return true;
  OptimizationResults result;
  std::shared_ptr<swift_vio::LoopQueryKeyframeMessage> queryKeyframe;
  {
    std::lock_guard<std::mutex> l(estimator_mutex_);

    bool runNonlinearEstimation;
//      bool runNonlinearEstimation = estimator_->tryToInitialize(matchedFrame, frontend_->isInitialized());
    // get timestamp of last frame in IMU window. Need to do this before marginalization as it will be removed there (if not keyframe)
    deleteImuMeasurementsUntil = estimator_->oldestFrameTimestamp() - EstimatorBase::half_window_;

    if (runNonlinearEstimation) {
      timerRefs.optimizationTimer.start();
      estimator_->optimize();
      timerRefs.optimizationTimer.stop();

      timerRefs.marginalizationTimer.start();
      estimator_->applyMarginalizationStrategy(result.transferredLandmarks);
      timerRefs.marginalizationTimer.stop();
    }
    timerRefs.afterOptimizationTimer.start();
    swift_vio::deleteImuMeasurements(deleteImuMeasurementsUntil,
                          imuMeasurements_, &imuMeasurements_mutex_);

    // saving optimized state and saving it in OptimizationResults struct
    okvis::kinematics::Transformation latest_T_WS;
    okvis::SpeedAndBias latestSpeedAndBias;
    uint64_t latestNFrameId = matchedFrame->currentNFrame->id();
    estimator_->get_T_WS(latestNFrameId, latest_T_WS);
    Eigen::Vector3d latest_v_WS;
    estimator_->getSpeed(latestNFrameId, latest_v_WS);
    okvis::Time latestStateTime = estimator_->currentFrameTimestamp();

    {
      std::lock_guard<std::mutex> lock(lastState_mutex_);
      lastOptimized_T_WS_ = latest_T_WS;
      lastOptimizedSpeed_ = latest_v_WS;
      estimator_->getEstimatedImuRig(lastOptimizedImuRig_);
      estimator_->getEstimatedCameraSystem(lastOptimizedCameraSystem_);
      lastOptimizedStateTimestamp_ = latestStateTime;
    }
    {
      // if we publish the state after each IMU propagation we do not need to publish it here.
      if (!parameters_.publishing.publishImuPropagatedState) {
        result.T_WS = latest_T_WS;
        result.speedAndBiases = latestSpeedAndBias;
        result.stamp = latestStateTime;
        result.onlyPublishLandmarks = false;
      } else {
        result.onlyPublishLandmarks = true;
      }
      estimator_->getLandmarks(result.landmarksVector);
      dumpCalibrationParameters(latestNFrameId, &result);
//        estimator_->getLoopQueryKeyframeMessage(matchedFrame, &queryKeyframe);

      repropagationNeeded_ = true;
    }

    if (parameters_.visualization.displayImages) {
      // fill in information that requires access to estimator.
      visualizationDataPtr = VioVisualizer::VisualizationData::Ptr(
          new VioVisualizer::VisualizationData());
      visualizationDataPtr->observations.resize(matchedFrame->currentNFrame->numKeypoints());
      MapPoint landmark;
      okvis::ObservationVector::iterator it = visualizationDataPtr
          ->observations.begin();
      for (size_t camIndex = 0; camIndex < matchedFrame->currentNFrame->numFrames();
          ++camIndex) {
        std::vector<uint64_t> landmarkIds;
        estimator_->frameLandmarkIds(matchedFrame->currentNFrame->id(), camIndex, &landmarkIds);
        for (size_t k = 0; k < matchedFrame->currentNFrame->numKeypoints(camIndex); ++k) {
          OKVIS_ASSERT_TRUE_DBG(Exception,it != visualizationDataPtr->observations.end(),"Observation-vector not big enough");
          it->keypointIdx = k;
          matchedFrame->currentNFrame->getKeypoint(camIndex, k, it->keypointMeasurement);
          matchedFrame->currentNFrame->getKeypointSize(camIndex, k, it->keypointSize);
          it->cameraIdx = camIndex;
          it->frameId = matchedFrame->currentNFrame->id();
          it->landmarkId = landmarkIds[k];
          if (estimator_->isLandmarkAdded(it->landmarkId)) {
            estimator_->getLandmark(it->landmarkId, landmark);
            it->landmark_W = landmark.pointHomog;
            it->numObservations = static_cast<int>(landmark.observations.size());
            if (estimator_->isLandmarkInitialized(it->landmarkId))
              it->isInitialized = true;
            else
              it->isInitialized = false;
          } else {
            it->landmark_W = Eigen::Vector4d(0, 0, 0, 0);  // set to infinity to tell visualizer that landmark is not added
          }
          ++it;
        }
      }
      visualizationDataPtr->keyFrames = matchedFrame->closestKeyframe;
      estimator_->get_T_WS(matchedFrame->closestKeyframe->id(), visualizationDataPtr->T_WS_keyFrame);
    }
    timerRefs.afterOptimizationTimer.stop();
    optimizationDone_ = true;
  }  // unlock mutex
  optimizationNotification_.notify_all();

  optimizationResults_.Push(result);
  loopClosureModule_.push(queryKeyframe);
  // adding further elements to visualization data that do not access estimator
  if (parameters_.visualization.displayImages) {
    visualizationDataPtr->currentFrames = matchedFrame->currentNFrame;
    visualizationData_.PushNonBlockingDroppingIfFull(visualizationDataPtr, 1);
  }
  return false;
}

void VioSystem::dumpCalibrationParameters(uint64_t latestNFrameId, OptimizationResults* result) const {
  result->nframeId = latestNFrameId;
  result->isKeyframe = estimator_->isKeyframe(latestNFrameId);

  result->vector_of_T_SCi.clear();
  result->variableCameraParams_.resize(parameters_.nCameraSystem.numCameras());
  for (size_t i = 0u; i < parameters_.nCameraSystem.numCameras(); ++i) {
    okvis::kinematics::Transformation T_SC;
    estimator_->getCameraSensorExtrinsics(i, T_SC);
    result->vector_of_T_SCi.emplace_back(T_SC);

    Eigen::VectorXd optimizedExtrinsicCoeffs;
    estimator_->getVariableCameraExtrinsics(i, &optimizedExtrinsicCoeffs);

    Eigen::VectorXd optimizedIntrinsics;
    estimator_->getVariableCameraIntrinsics(i, &optimizedIntrinsics);

    result->variableCameraParams_.at(i).resize(
        optimizedExtrinsicCoeffs.size() + optimizedIntrinsics.size(), 1);
    result->variableCameraParams_.at(i).head(optimizedExtrinsicCoeffs.size()) =
        optimizedExtrinsicCoeffs;
    result->variableCameraParams_.at(i).tail(optimizedIntrinsics.size()) =
        optimizedIntrinsics;
  }

  estimator_->getImuAugmentedStatesEstimate(0u, &result->imuExtraParams_);
  estimator_->getStateStd(&result->stateStd_);
}

// Loop that publishes the newest state and landmarks.
void VioSystem::publisherLoop() {
  for (;;) {
    // get the result data
    OptimizationResults result;
    if (optimizationResults_.PopBlocking(&result) == false)
      return;

    // call all user callbacks
    if (stateCallback_ && !result.onlyPublishLandmarks)
      stateCallback_(result.stamp, result.T_WS);
    if (fullStateCallback_ && !result.onlyPublishLandmarks)
      fullStateCallback_(result.stamp, result.T_WS, result.speedAndBiases,
                         result.omega_S, result.nframeId);
    if (fullStateCallbackWithExtrinsics_ && !result.onlyPublishLandmarks)
      fullStateCallbackWithExtrinsics_(result.stamp, result.T_WS,
                                       result.speedAndBiases, result.omega_S,
                                       result.nframeId,
                                       result.vector_of_T_SCi);
    if (fullStateCallbackWithAllCalibration_) {
      fullStateCallbackWithAllCalibration_(
          result.stamp, result.nframeId, result.T_WS, result.speedAndBiases, result.omega_S,
          result.imuExtraParams_, result.variableCameraParams_, result.stateStd_, result.vector_of_T_SCi);
    }
    if (landmarksCallback_ && !result.landmarksVector.empty())
      landmarksCallback_(result.stamp, result.landmarksVector,
                         result.transferredLandmarks);  //TODO(gohlp): why two maps?
  }
}

void VioSystem::saveStatistics(const std::string &filename) {
  std::ofstream stream(filename, std::ios_base::app);
  if (!stream.is_open()) {
    LOG(WARNING) << "VioSystem failed to open:" << filename << ".";
    return;
  }
  std::lock_guard<std::mutex> lock(estimator_mutex_);
  estimator_->printTrackLengthHistogram(stream);
  if (stream.is_open())
    stream.close();
}

void VioSystem::configureBackend(okvis::VioParameters& parameters) {
  swift_vio::doesExtrinsicModelFitImuModel(parameters.nCameraSystem.extrinsicOptRep(0u),
                                parameters.imu.model_type);
  swift_vio::doesExtrinsicModelFitOkvisBackend(parameters.nCameraSystem,
                                    parameters.optimization.algorithm);

  estimator_->setInitialNavState(parameters.initialState);
  estimator_->setEstimatorOptions(parameters.optimization);
  estimator_->setPointLandmarkOptions(parameters.pointLandmarkOptions);
  estimator_->setPoseGraphOptions(parameters.poseGraphOptions);

  loopClosureModule_.setOutputLoopFrameCallback(
      std::bind(&VioSystem::addLoopFrameAndMatches,
                this, std::placeholders::_1));
}

bool VioSystem::popLoopFrameAndMatchesList(
    std::vector<std::shared_ptr<swift_vio::LoopFrameAndMatches>>*
        loopFrameAndMatchesList) {
  std::shared_ptr<swift_vio::LoopFrameAndMatches> loopFrameAndMatches;
  bool foundLoop = loopFrames_.PopNonBlocking(&loopFrameAndMatches);
  while (foundLoop) {
    loopFrameAndMatchesList->push_back(loopFrameAndMatches);
    foundLoop = loopFrames_.PopNonBlocking(&loopFrameAndMatches);
  }
  return loopFrameAndMatchesList->size() > 0u;
}

bool VioSystem::addLoopFrameAndMatches(std::shared_ptr<swift_vio::LoopFrameAndMatches> loopFrame) {
  if (blocking_) {
    loopFrames_.PushBlockingIfFull(loopFrame, 2); // 2 because loop closure is not critical.
    return true;
  } else {
    loopFrames_.PushNonBlockingDroppingIfFull(
        loopFrame, maxImuInputQueueSize_);
    return loopFrames_.Size() == 1;
  }
}

void VioSystem::appendPgoStateCallback(const StateCallback& pgoStateCallback) {
  loopClosureModule_.appendStateCallback(pgoStateCallback);
}

bool VioSystem::serialProcessCameraFrame() {
  // extractFeatures();
  // matchFeatures();
  // optimize();
  // publish();
  return false;
}

}  // namespace swift_vio
