#ifndef SIMUL_GFLAGS_HPP
#define SIMUL_GFLAGS_HPP
#include <gflags/gflags.h>

DECLARE_string(sim_data_path);

DECLARE_bool(fix_camera_internal_params);

DECLARE_bool(fix_Imu_intrinsic_params);

DECLARE_bool(noisy_initial_speed);

DECLARE_bool(noisy_initial_sensor_params);

DECLARE_bool(sim_compute_OKVIS_NEES);

DECLARE_int32(num_runs);

DECLARE_double(sim_camera_time_offset_sec);

DECLARE_double(sim_frame_readout_time_sec);

DECLARE_double(sim_sigma_g_c);

DECLARE_double(sim_sigma_a_c);

DECLARE_double(sim_sigma_gw_c);

DECLARE_double(sim_sigma_aw_c);

DECLARE_double(sim_imu_noise_factor);

DECLARE_double(sim_imu_bias_noise_factor);

DECLARE_string(sim_trajectory_label);

DECLARE_int32(sim_landmark_model);

DECLARE_string(sim_distortion_type);

DECLARE_string(sim_imu_yaml);

DECLARE_string(sim_landmark_csv);

DECLARE_string(sim_cam_imu_yaml);

DECLARE_double(sim_duration);

DECLARE_bool(sim_use_Mahalanobis);

DECLARE_int32(min_track_length_for_Slam);

DECLARE_int32(max_hibernation_frames);

DECLARE_int32(max_match_keyframes);

DECLARE_bool(all_keyframe);

DECLARE_double(max_position_Rmse);

#endif // SIMUL_GFLAGS_HPP
