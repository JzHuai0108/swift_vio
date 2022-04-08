
/**
 * @file SimParametersReader.hpp
 * @brief Source file for the SimParametersReader class.
 * @author
 */

#include <glog/logging.h>
#include <simul/SimParametersReader.hpp>

namespace simul {
// The default constructor.
SimParametersReader::SimParametersReader() : VioParametersReader() {}

// The constructor. This calls readConfigFile().
SimParametersReader::SimParametersReader(const std::string& filename) {
  // cannot call base class constructor because it will not use the overloaded
  // getCameraCalibration()
  readConfigFile(filename);
  readSimParameters(filename);
}

void parseSimGlobalParams(cv::FileNode simGlobalParamNode,
                          SimParameters *simParams) {
  if (simGlobalParamNode["trajectory"].isString()) {
    simGlobalParamNode["trajectory"] >> simParams->trajLabel;
    simParams->trajectoryId =
        simul::trajectoryLabelToId.find(simParams->trajLabel)->second;
  }
  if (simGlobalParamNode["sigma_v_WB"].isReal()) {
    simGlobalParamNode["sigma_v_WB"] >> simParams->sigma_initial_speed;
  }
  if (simGlobalParamNode["sigma_v_WB"].isSeq()) {
    simGlobalParamNode["sigma_v_WB"][0] >> simParams->sigma_initial_speed;
  }
  if (simGlobalParamNode["estimatorLabel"].isString()) {
    simGlobalParamNode["estimatorLabel"] >> simParams->estimatorLabel;
  }
  if (simGlobalParamNode["numRuns"].isInt()) {
    simGlobalParamNode["numRuns"] >> simParams->numRuns;
  }
  okvis::parseBoolean(simGlobalParamNode["checkTriangulation"],
                      simParams->checkTriangulation);
  okvis::parseBoolean(simGlobalParamNode["checkMeasurementJacobian"],
                      simParams->checkMeasurementJacobian);
}

void parseSimCameraParams(cv::FileNode simCameraParamNode,
                          SimCameraParameters *simCameraParams) {
  okvis::parseBoolean(simCameraParamNode["addImageNoise"],
                      simCameraParams->addImageNoise);
  okvis::parseBoolean(simCameraParamNode["useImageObservations"],
                      simCameraParams->useImageObservations);
  if (simCameraParamNode["cameraModelId"].isString()) {
    int id = findId(SimCameraModelNames, simCameraParamNode["cameraModelId"]);
    simCameraParams->cameraModelId = static_cast<SimCameraModelType>(id);
  }

  if (simCameraParamNode["cameraOrientationId"].isString()) {
    int id = findId(CameraOrientationNames,
                    simCameraParamNode["cameraOrientationId"]);
    simCameraParams->cameraOrientationId = static_cast<CameraOrientation>(id);
  }

  if (simCameraParamNode["landmarkDistribution"].isString()) {
    int id =
        findId(LandmarkGridNames, simCameraParamNode["landmarkDistribution"]);
    simCameraParams->landmarkDistribution = static_cast<LandmarkGridType>(id);
  }

  if (simCameraParamNode["landmarkCylinderRadius"].isReal()) {
    simCameraParamNode["landmarkCylinderRadius"] >>
        simCameraParams->landmarkCylinderRadius;
  }

  okvis::parseBoolean(simCameraParamNode["useTrueLandmarkPosition"],
                      simCameraParams->useTrueLandmarkPosition);
}

void parseSimImuParams(cv::FileNode simImuParamNode, SimImuParameters *simImuParams) {
  okvis::parseBoolean(simImuParamNode["addImuNoise"], simImuParams->addImuNoise);
}

void SimParametersReader::readSimParameters(const std::string &filename) {
  cv::FileStorage file(filename, cv::FileStorage::READ);
  okvis::parseCameraNoises(file["sim_camera_noise_params"], &simParameters_.camNoiseParams);
  okvis::parseImuParameters(file["sim_imu_noise_params"], &simParameters_.imuNoiseParams);

  parseSimGlobalParams(file["sim_global_params"], &simParameters_);
  parseSimCameraParams(file["sim_camera_params"], &simParameters_.cameraParams);
  parseSimImuParams(file["sim_imu_params"], &simParameters_.imuParams);

}

}  // namespace simul
