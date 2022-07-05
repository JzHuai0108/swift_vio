function drawOpenVinsResult(resultdir)
est = readmatrix([resultdir, '/state_estimate_0.txt'], 'NumHeaderLines', 1);
std = readmatrix([resultdir, '/state_deviation_0.txt'], 'NumHeaderLines', 1);
data = [est, std];
startstd = size(est, 2);
extrinsicp = 32:34;
extrinsicq = 28:31;
extrinsicpstd = (30:32) + startstd;
extrinsicqstd = (27:29) + startstd;
td = 18;
tdstd = 17 + startstd;

ba = 15:17;
bastd = (14:16) + startstd;
bg = 12:14;
bgstd = (11:13) + startstd;
q = 2:5;
qstd = (2:4) + startstd;

close all;
figure;
drawMeanAndStdBound([data(:, 1), zeros(size(data, 1), 3), data(:, qstd)], 2:4, ...
        5:7, 180 / pi, 0);
title('q');

figure;
drawMeanAndStdBound(data, bg, ...
        bgstd, 180 / pi, 0);
title('bg');

figure;
drawMeanAndStdBound(data, ba, ...
        bastd, 1, 0);
title('ba');

figure;
drawMeanAndStdBound(data, extrinsicp, ...
        extrinsicpstd, 100, 0);
title('extrinsic p');
figure;
drawMeanAndStdBound(data, extrinsicq(1:3), ...
        extrinsicqstd, 180 / pi, 0);
title('extrinsic q');
figure;
drawMeanAndStdBound(data, td, ...
        tdstd, 1000, 0);
title('time offset');

end
