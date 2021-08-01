m = 5;
n = 3;
d = m + n;
a = rand(d, d);
H = a * a';
S = H \ eye(d, d);
M = H(:, 1:m);
N = H(:, m+1:end);

pinvM = (transpose(M) * M) \ transpose(M);
disp(pinvM * M);
disp(-pinvM * N);

% cov(m, n) * cov(n, n)^(-1) only considers the first half of the normal equation.
disp(-H(1:m, 1:m) \ H(1:m, m+1:end));