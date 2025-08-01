%% check_benchmark.m  –  triangulate and compare to ground‑truth
% works with the exporter version you pasted (R_left = I, t_left = 0, etc.)

B  = load('benchmark.mat');
GT = load('ground_truth.mat');

K        = B.K;
R_left   = B.R_left;
t_left   = B.t_left;
R_right  = B.R_right;
t_right  = B.t_right;

P_left   = K * [R_left ,  t_left];   % 3×4
P_right  = K * [R_right, t_right];   % 3×4

imgH     = 1080;                     % for y‑flip

L2d = B.orig2d_l;        % or B.sub2d_l
R2d = B.orig2d_r;
GT3 = GT.orig3d;         % or GT.sub3d

nFaces = size(L2d,1);
rmse   = zeros(nFaces,1);

for f = 1:nFaces
    xl = squeeze(L2d(f,:,:));     % N×2
    xr = squeeze(R2d(f,:,:));

    xl(:,2) = imgH - xl(:,2);     % undo flip
    xr(:,2) = imgH - xr(:,2);

    N   = size(xl,1);
    X3d = zeros(N,3);

    for i = 1:N                 % linear DLT triangulation
        A = [ xl(i,1)*P_left(3,:)  - P_left(1,:);
              xl(i,2)*P_left(3,:)  - P_left(2,:);
              xr(i,1)*P_right(3,:) - P_right(1,:);
              xr(i,2)*P_right(3,:) - P_right(2,:) ];

        [~,~,V] = svd(A,0);
        Xh      = V(:,end);
        X3d(i,:) = (Xh(1:3)/Xh(4)).';
    end

    err     = vecnorm(X3d - squeeze(GT3(f,:,:)), 2, 2);
    rmse(f) = sqrt(mean(err.^2));

    fprintf('Face %d  RMSE = %.3e m   max = %.3e m\n', ...
            f-1, rmse(f), max(err));
end

fprintf('\nOverall mean RMSE = %.3e m\n', mean(rmse));
