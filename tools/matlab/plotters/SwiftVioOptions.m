function options = SwiftVioOptions(isfilter, numCameras, stdCamIdx, imumodel, calibOnlyImu)
% set variable and standard deviation indices in the swift_vio output.
% isfilter: is the output from a filter or a smoother?
% numCameras: how many cameras are in the setup?
% stdCamIdx: to show which camera (1-based index), as we only support
% drawing uncertainties for one camera.
% projectionIntrinsicDim: dimension of the projection intrinsics.
% imumodel 1 for BG_BA_MG_TS_MA, 0 for BG_BA

% calibOnlyImu: True refers to the case where the camera intrinsic
% parameters, td, and tr are not estimated.
% Note this method assumes full calibration, and does not support reduced
% camera intrinsic models.
if nargin < 5
    calibOnlyImu = 0;
end
if nargin < 4
    imumodel = 0;
end

if nargin < 3
    stdCamIdx = 1;
end
if nargin < 2
    numCameras = 1;
end
projectionIntrinsicDim = 4;
distortionIntrinsicDim = 4;

if isfilter
    if imumodel == 1
        if numCameras == 1
            variableDimList = [3, 4, 3, 3, 3, 9, 9, 6, 3, 4, projectionIntrinsicDim, distortionIntrinsicDim, 2];
            if calibOnlyImu
                variableDimList = [3, 4, 3, 3, 3, 9, 9, 6, 3, 4];
            end
        else
            variableDimList = [3, 4, 3, 3, 3, 9, 9, 6, 3, 4, projectionIntrinsicDim, ...
                distortionIntrinsicDim, 2, 3, 4, projectionIntrinsicDim, distortionIntrinsicDim, 2];
        end
    else
        if numCameras == 1
            variableDimList = [3, 4, 3, 3, 3, 3, 4, projectionIntrinsicDim, distortionIntrinsicDim, 2];
        else
            variableDimList = [3, 4, 3, 3, 3, 3, 4, projectionIntrinsicDim, ...
                distortionIntrinsicDim, 2, 3, 4, projectionIntrinsicDim, distortionIntrinsicDim, 2];
        end
    end
else
    variableDimList = [3, 4, 3, 3, 3];
end

options.avg_since_start = 10;
options.avg_trim_end = 10;
options.trueCamProjectionIntrinsics = [350, 360, 378, 238];
options.trueCamDistortionIntrinsics = zeros(1, distortionIntrinsicDim);
% TUMVI raw sim
options.truep_camera = [0, 0, 0.05];
options.trueq_XC = [0, 0, -0.707107, 0.707107]; % wxyz
% curve sim
options.truep_camera = [0, 0, 0.0];
options.trueq_XC = [0.5, -0.5, 0.5, -0.5]; % wxyz for Forward camera orientation.
options.trueTimeOffset = 0.02;
options.trueReadoutTime = 0.02;

options.xlim = [];
options.camIntrinsicXlim = [];

padding = 2;
options.r = padding + (1:3);
options.q = padding + (4:7);
options.v = padding + (8:10);
options.b_g = padding + (11:13);
options.b_a = padding + (14:16);

options.std_start_index = padding + sum(variableDimList);
options.r_std = options.std_start_index + (1:3);
options.q_std = options.std_start_index + (4:6);
options.v_std = options.std_start_index + (7:9);
options.b_g_std = options.std_start_index + (10:12);
options.b_a_std = options.std_start_index + (13:15);

switch isfilter
    case 1
        if imumodel == 1
            options.T_g = 19:27;
            options.T_g_diag = [19, 23, 27];
            options.T_s = 28:36;
            options.T_s_diag = [28, 32, 36];
            options.T_a = 37:42;
            options.T_a_diag = [37, 39, 42];
            options.p_camera = options.T_a_diag(end) + (1:3);
            options.q_XC = options.T_a_diag(end) + (4:7);
            options.fxy_cxy = options.q_XC(end) + (1:projectionIntrinsicDim);

            std_Tg_start_index = options.std_start_index + 15;
            options.T_g_std = std_Tg_start_index + (1:9);
            options.T_s_std = std_Tg_start_index + (10:18);
            options.T_a_std = std_Tg_start_index + (19:24);
            options.p_camera_std = options.T_a_std(end) + (1:3);
            options.q_XC_std = options.T_a_std(end) + (4:6);
            options.fxy_cxy_std = options.q_XC_std(end) + (1:projectionIntrinsicDim);
            if calibOnlyImu
                options.fxy_cxy = [1];
                options.fxy_cxy_std = [1];
            end
        else
            options.T_g = [];
            options.T_g_diag = [];
            options.T_s = [];
            options.T_s_diag = [];
            options.T_a = [];
            options.T_a_diag = [];
            
            options.T_g_std = [];
            options.T_s_std = [];
            options.T_a_std = [];
            options.p_camera = 18 + (1:3);
            options.q_XC = options.p_camera(end) + (1:4);
            options.fxy_cxy = options.q_XC(end) + (1:projectionIntrinsicDim);

            options.p_camera_std = options.std_start_index + 15 + (1:3);
            options.q_XC_std = options.p_camera_std(end) + (1:3);
            options.fxy_cxy_std = options.q_XC_std(end) + (1:projectionIntrinsicDim);
        end
        % parameters for the first camera.
        options.k1_k2 = options.fxy_cxy(end) + (1:2);
        if distortionIntrinsicDim <= 2
            options.p1_p2 = options.k1_k2(end);
        else
            options.p1_p2 = options.k1_k2(end) + (1:distortionIntrinsicDim - 2);
        end
        options.td = options.p1_p2(end) + 1;
        options.tr = options.td + 1;

        options.k1_k2_std = options.fxy_cxy_std(end) + (1:2);
        if distortionIntrinsicDim > 2
            options.p1_p2_std = options.k1_k2_std(end) + (1:distortionIntrinsicDim-2);
        else
            options.p1_p2_std = options.k1_k2_std(end);
        end
        options.td_std = options.p1_p2_std(end) + 1;
        options.tr_std = options.td_std(end) + 1;
        % parameters for the second camera.
        if stdCamIdx == 2
            options.p_camera = options.tr + (1:3);
            options.q_XC = options.p_camera(end) + (1:4);
            options.fxy_cxy = options.q_XC(end) + (1:projectionIntrinsicDim);
            options.k1_k2 = options.fxy_cxy(end) + (1:2);
            if distortionIntrinsicDim > 2
                options.p1_p2 = options.k1_k2(end) + (1:distortionIntrinsicDim-2);
            else
                options.p1_p2 = options.k1_k2(end);
            end
            options.td = options.p1_p2(end) + 1;
            options.tr = options.td + 1;
            options.p_camera_std = options.tr_std + (1:3);
            options.q_XC_std = options.p_camera_std(end) + (1:3);
            options.fxy_cxy_std = options.q_XC_std(end) + (1:projectionIntrinsicDim);
            options.k1_k2_std = options.fxy_cxy_std(end) + (1:2);
            if distortionIntrinsicDim > 2
                options.p1_p2_std = options.k1_k2_std(end) + (1:distortionIntrinsicDim - 2);
            else
                options.p1_p2_std = options.k1_k2_std(end);
            end
            options.td_std = options.p1_p2_std(end) + 1;
            options.tr_std = options.td_std + 1;
        end
        
    case 0
        options.T_g = [];
        options.T_g_diag = [];
        options.T_s = [];
        options.T_s_diag = [];
        options.T_a = [];
        options.T_a_diag = [];
        
        options.p_camera = [];
        options.fxy_cxy = [];
        options.k1_k2 = [];
        options.p1_p2 = [];
        options.td = [];
        options.tr = [];
        
end
end
