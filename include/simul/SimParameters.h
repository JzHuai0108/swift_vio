#ifndef SIMPARAMETERS_H
#define SIMPARAMETERS_H

#include <gtsam/VioBackEndParams.h>

#include <simul/curves.h>
#include <simul/CameraSystemCreator.hpp>
#include <simul/LandmarkGrid.h>

namespace simul {
struct SimImuParameters {
  std::string trajLabel;
  SimulatedTrajectoryType trajectoryId;
  bool addImuNoise;                ///< add noise to IMU readings?

  //  Mmultiply the accelerometer and gyro noise root PSD by this reduction
  //  factor in generating noise. As a result, the std for noises used in
  //  covariance propagation is slightly larger than the std used in sampling
  //  noises.
  double sim_ga_noise_factor;

  //  Multiply the accelerometer and gyro BIAS noise root PSD by this
  //  reduction factor in generating noise.
  double sim_ga_bias_noise_factor;

  SimImuParameters(std::string _trajLabel = "WavyCircle",
                   bool _addImuNoise = true,
                   double _sim_ga_noise_factor = 1.0,
                   double _sim_ga_bias_noise_factor = 1.0)
      : trajLabel(_trajLabel),
        trajectoryId(simul::trajectoryLabelToId.find(trajLabel)->second),
        addImuNoise(_addImuNoise),
        sim_ga_noise_factor(_sim_ga_noise_factor),
        sim_ga_bias_noise_factor(_sim_ga_bias_noise_factor) {}

  std::string toString() const {
    std::stringstream ss;
    ss << "Trajectory " << trajLabel << ", addImuNoise " << addImuNoise
       << ".\nsim_ga_noise_factor " << sim_ga_noise_factor
       << ", sim_ga_bias_noise_factor " << sim_ga_bias_noise_factor << ".\n";
    return ss.str();
  }
};

struct SimVisionParameters {
  bool addImageNoise;   ///< add noise to image measurements in pixels?
  bool useImageObservs; ///< use image observations in an estimator?

  simul::SimCameraModelType cameraModelId;  // use the same camera model for all cameras.
  simul::CameraOrientation cameraOrientationId;  // use the same orientation for all cameras.
  std::string distortionType;  // use the same distortion model for all cameras.
  std::string projIntrinsicRepName;  // use the same projection model for all cameras.
  std::vector<std::string> extrinsicRepNames;  // use different extrinsic model for cameras.

  double timeOffset;
  double readoutTime;

  LandmarkGridType gridType;
  double landmarkRadius; // radius of the cylinder on whose surface the
                         // landmarks are distributed.
  bool useTrueLandmarkPosition;

  SimVisionParameters(
      bool _addImageNoise = true, bool _useImageObservs = true,
      simul::SimCameraModelType _cameraModelId =
          simul::SimCameraModelType::EUROC,
      simul::CameraOrientation _cameraOrientationId =
          simul::CameraOrientation::Forward,
      std::string _distortionType = "RadialTangentialDistortion",
      std::string _projIntrinsicRepName = "FIXED",
      const std::vector<std::string>& _extrinsicRepNames = {"FIXED"},
      double _timeOffset = 0.0, double _readoutTime = 0.0,
      LandmarkGridType _gridType = LandmarkGridType::FourWalls,
      double _landmarkRadius = 5, bool _useTrueLandmarkPosition = false)
      : addImageNoise(_addImageNoise), useImageObservs(_useImageObservs),
        cameraModelId(_cameraModelId),
        cameraOrientationId(_cameraOrientationId),
        distortionType(_distortionType), projIntrinsicRepName(_projIntrinsicRepName),
        extrinsicRepNames(_extrinsicRepNames),
        timeOffset(_timeOffset),
        readoutTime(_readoutTime),
        gridType(_gridType), landmarkRadius(_landmarkRadius),
        useTrueLandmarkPosition(_useTrueLandmarkPosition) {
    for (auto &extrinsicRepName : extrinsicRepNames) {
      std::transform(extrinsicRepName.begin(), extrinsicRepName.end(),
                     extrinsicRepName.begin(),
                     [](unsigned char c) { return std::toupper(c); });
    }
  }

  std::string toString() const {
    std::stringstream ss;
    ss << "addImageNoise " << addImageNoise << ", useImageObservs "
       << useImageObservs << ", numCameras " << extrinsicRepNames.size()
       << ", camera geometry type "  << static_cast<int>(cameraModelId)
       << ", camera orientation type "  << static_cast<int>(cameraOrientationId)
       << ".\ndistortion type " << distortionType << ", projIntrinsicRepName " << projIntrinsicRepName
       << ", extrinsicRepNames [";
    for (const auto& extrinsicRepName : extrinsicRepNames) {
      ss << extrinsicRepName << " ";
    }
    ss << "]\ntimeOffset " << timeOffset << ", readoutTime " << readoutTime
       << ".\nlandmark grid type " << static_cast<int>(gridType)
       << ", landmark radius " << landmarkRadius << ".\n";
    return ss.str();
  }
};

struct TestSetting {
  SimImuParameters imuParams;
  SimVisionParameters visionParams;
  double sigma_initial_speed;
  okvis::ImuNoiseParameters imuNoiseParams;
  okvis::CameraNoiseParameters camNoiseParams;

  std::string estimatorLabel;
  int numRuns;
  std::string simDataPath; // external input in maplab csv format.
  std::string outputdir;
  bool checkTriangulation;
  bool checkMeasurementJacobian;

  TestSetting() {}

  TestSetting(const SimImuParameters &_imuParams,
              const SimVisionParameters &_visionParams,
              const double _sigma_initial_speed,
              const okvis::ImuNoiseParameters &_imuNoiseParams,
              const okvis::CameraNoiseParameters &_camNoiseParams,
              const std::string _estimatorLabel, int _numRuns,
              const std::string _simDataPath = "",
              const std::string _outputdir = "",
              bool _checkTriangulation = false,
              bool _checkMeasurementJacobian = false)
      : imuParams(_imuParams), visionParams(_visionParams),
        sigma_initial_speed(_sigma_initial_speed),
        imuNoiseParams(_imuNoiseParams), camNoiseParams(_camNoiseParams),
        estimatorLabel(_estimatorLabel), numRuns(_numRuns),
        simDataPath(_simDataPath),
        outputdir(_outputdir),
        checkTriangulation(_checkTriangulation),
        checkMeasurementJacobian(_checkMeasurementJacobian) {}

  std::string toString() const {
    std::stringstream ss;
    ss << "Estimator label " << estimatorLabel
       << ", numRuns " << numRuns << ".\n" << imuParams.toString()
       << visionParams.toString()
       << "sigma_initial_speed " << sigma_initial_speed << "\n"
       << imuNoiseParams.toString()
       << camNoiseParams.toString();
    if (!simDataPath.empty()) {
      ss << "External input dir " << simDataPath << ".\n";
    }
    ss << "Output dir " << outputdir << ".\n";
    ss << "Check triangulation? " << checkTriangulation << ", check measurement Jacobian? "
       << checkMeasurementJacobian << ".\n";
    return ss.str();
  }
};

}  // namespace simul

#endif // SIMPARAMETERS_H
