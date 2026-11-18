%% =========================================================================
%  ROTATING FIELD SEQUENCE SOLVER — STANDALONE TEST
%
%  Self-contained MATLAB script.  Required toolbox: Optimization (fmincon).
%
%  COST FUNCTION PRIORITIES
%  1. Direction tracking   — field must rotate in the correct plane/direction
%                            (perpendicular error, high weight)
%  2. Within-pair alignment — magnets 1-2 and 3-4 should stay angularly close
%                            to reduce mechanical load (soft, circular penalty)
%  3. Continuity           — phase jumps between consecutive solves penalised
%
%  Magnitude tracking is a soft secondary term to prevent the trivial
%  zero-field solution while not forcing exact amplitude matching.
%
%  PAIR PENALTY BEHAVIOUR
%  Uses  mean_k(1 - cos(alpha_i - alpha_j))  which:
%   • Same-direction pair  → 0 when phi_i = phi_j, increases smoothly
%   • Opposite-direction   → constant = 1 per pair (mean(cos(2θ_k)) = 0 for
%                            M divisible by 4).  No phi bias, just a flat cost.
%  The solver therefore prefers same-direction pairs unless opposite directions
%  meaningfully improve field tracking.
% =========================================================================
clear; close all; clc;

%% =========================================================================
%  PARAMETERS  ← edit here
% =========================================================================

p_T       = [0.0; 0.2; 0.0];    % field target position [m]
rot_axis  = [1.0; 0.0; 0.0];    % desired rotation axis (normalised below)
B_des_mag = 5.0;                 % desired field magnitude [mT]
M         = 16;                  % angular steps per revolution (use multiple of 4)

% ── Cost weights ────────────────────────────────────────────────────────
%  w_dir  : penalises field error perpendicular to B_des (DIRECTION, primary)
%  w_mag  : penalises field error along B_des (MAGNITUDE, soft — prevents B=0)
%  w_pair : penalises within-pair angular spread [mags 1-2 and 3-4]
%  w_cont : penalises phi jumps from previous solve (set per call via opts)
opts.w_dir  = 1.0;    % direction tracking weight
opts.w_mag  = 0.05;   % magnitude tracking weight   (<<w_dir by design)
opts.w_pair = 8.0;    % pair alignment weight        (raise to tighten pairs)

opts.I_max    = 5.0;             % coil current limit [A]
opts.n_starts = 8;               % fmincon restarts per direction combo
opts.w_cont   = 0.0;             % continuity weight (0 = unconstrained first solve)
opts.phi_prev = zeros(6,1);      % [phi_prev(1:5); I0_prev] anchor

%% =========================================================================
%  FIRST SOLVE
% =========================================================================
rot_axis = rot_axis / norm(rot_axis);
[seq, sol, info] = solveRotatingSequence(p_T, rot_axis, B_des_mag, M, opts);

fprintf('\n=== First solve ===\n');
fprintf('  dirs       : [%+d %+d %+d %+d]\n',          sol.dirs);
fprintf('  phi [deg]  : [%.1f %.1f %.1f %.1f %.1f]\n', sol.phi*180/pi);
fprintf('  I0         : %.3f A\n',                       sol.I0);
fprintf('  mean dir err : %.2f deg   max : %.2f deg\n',  ...
    mean(info.dir_errors_deg), max(info.dir_errors_deg));
fprintf('  mean |B|     : %.3f mT  (des %.1f mT)\n',    ...
    mean(vecnorm(seq.B_actual)), B_des_mag);
fprintf('  pair 1-2 RMS : %.1f deg\n', ...
    rms(info.pair_angles_12_deg));
fprintf('  pair 3-4 RMS : %.1f deg\n', ...
    rms(info.pair_angles_34_deg));

plotSequence(seq, sol, info, rot_axis, B_des_mag, M, p_T, opts);

%% =========================================================================
%  RE-SOLVE WITH CONTINUITY  (field point moved 5 mm in x)
% =========================================================================
p_T2           = p_T + [0.005; 0; 0];
opts2          = opts;
opts2.w_cont   = 2.0;
opts2.phi_prev = [sol.phi; sol.I0];

[seq2, sol2, info2] = solveRotatingSequence(p_T2, rot_axis, B_des_mag, M, opts2);

fprintf('\n=== Re-solve with continuity (p_T + [5 mm,0,0]) ===\n');
fprintf('  max phase change : %.1f deg\n', ...
    max(abs(wrapToPi(sol2.phi(1:4) - sol.phi(1:4))))*180/pi);
fprintf('  mean dir err     : %.2f deg\n', mean(info2.dir_errors_deg));
fprintf('  pair 1-2 RMS     : %.1f deg\n', rms(info2.pair_angles_12_deg));
fprintf('  pair 3-4 RMS     : %.1f deg\n', rms(info2.pair_angles_34_deg));

%% =========================================================================
%  SCENARIO TEST:  A → B (new axis) → C
% =========================================================================
segments(1) = struct('name','A', 'p_T',[0;0.2;0],       'rot_axis',[0;0;1]);
segments(2) = struct('name','B', 'p_T',[0.1;0.2;0],     'rot_axis',[1;0;0]);
segments(3) = struct('name','C', 'p_T',[0.1;0.2;0.05],  'rot_axis',[1;0;0]);

phi_prev = zeros(6,1);
results  = cell(1,3);

for s = 1:3
    o          = opts;
    o.w_cont   = (s > 1) * 2.0;
    o.phi_prev = phi_prev;
    ax = segments(s).rot_axis / norm(segments(s).rot_axis);

    fprintf('\n--- Segment %s  p_T=[%.2f %.2f %.2f]  axis=[%.0f %.0f %.0f] ---\n', ...
        segments(s).name, segments(s).p_T, ax);

    [sqc, slc, ifc] = solveRotatingSequence(segments(s).p_T, ax, B_des_mag, M, o);

    fprintf('  dirs        : [%+d %+d %+d %+d]\n',   slc.dirs);
    fprintf('  mean dir err: %.2f deg\n',              mean(ifc.dir_errors_deg));
    fprintf('  pair 1-2 RMS: %.1f deg   pair 3-4 RMS: %.1f deg\n', ...
        rms(ifc.pair_angles_12_deg), rms(ifc.pair_angles_34_deg));
    if s > 1
        dphi = abs(wrapToPi(slc.phi - phi_prev(1:5)));
        fprintf('  max phase jump from prev: %.1f deg\n', max(dphi)*180/pi);
    end

    phi_prev   = [slc.phi; slc.I0];
    results{s} = struct('seq',sqc, 'sol',slc, 'info',ifc, 'seg',segments(s));
end

plotScenario(results, B_des_mag, M);


%% =========================================================================
%  MAIN SOLVER
% =========================================================================
function [seq, sol, info] = solveRotatingSequence(p_T, rot_axis, B_des_mag, M, opts)

    w_dir    = getopt(opts, 'w_dir',    1.0);
    w_mag    = getopt(opts, 'w_mag',    0.05);
    w_pair   = getopt(opts, 'w_pair',   8.0);
    I_max    = getopt(opts, 'I_max',    5.0);
    n_starts = getopt(opts, 'n_starts', 8);
    w_cont   = getopt(opts, 'w_cont',   0.0);
    phi_prev = getopt(opts, 'phi_prev', zeros(6,1));

    % Gram-Schmidt rotation-plane basis
    ref = [1;0;0];
    e1  = ref - dot(ref, rot_axis)*rot_axis;
    if norm(e1) < 1e-6
        ref = [0;1;0];
        e1  = ref - dot(ref, rot_axis)*rot_axis;
    end
    e1 = e1 / norm(e1);
    e2 = cross(rot_axis, e1);   % already unit (e1 ⊥ rot_axis, both unit)

    theta_steps = 2*pi*(0:M-1)/M;          % 1×M
    B_des     = B_des_mag * (e1*cos(theta_steps) + e2*sin(theta_steps));  % 3×M
    B_des_hat = B_des / B_des_mag;          % 3×M unit vectors (each col is unit)

    [Bc, Bs, Bu_coil] = precomputePhasors(p_T);

    lb = [-pi*ones(5,1); -I_max];
    ub = [ pi*ones(5,1);  I_max];

    fopt = optimoptions('fmincon', 'Display','off', 'Algorithm','sqp', ...
        'MaxIterations',600, 'OptimalityTolerance',1e-10, 'StepTolerance',1e-12);

    % Valid combos: all-same (4-0) and balanced (2-2).
    % Exclude asymmetric 1-vs-3 combos (|sum| == 2).
    all16      = 2*rem(floor((0:15)'./2.^(0:3)), 2) - 1;   % 16×4, ±1
    dir_combos = all16(abs(sum(all16,2)) ~= 2, :);           % 8×4

    best_cost  = inf;
    best_x     = zeros(6,1);
    best_dirs  = ones(4,1);
    n_combos   = size(dir_combos,1);
    all_scores = nan(n_combos,1);

    for c = 1:n_combos
        dirs_c = dir_combos(c,:)';
        for s = 1:n_starts
            x0 = randomStart(lb, ub, s, I_max);
            try
                [xk, fk] = fmincon( ...
                    @(x) costFn(x, Bc, Bs, Bu_coil, B_des, B_des_hat, ...
                                theta_steps, dirs_c, M, ...
                                w_dir, w_mag, w_pair, w_cont, phi_prev), ...
                    x0,[],[],[],[],lb,ub,[],fopt);
                if fk < best_cost
                    best_cost = fk;
                    best_x    = xk;
                    best_dirs = dirs_c;
                end
            catch, end
        end
        all_scores(c) = best_cost;
    end

    phi_opt = best_x(1:5);
    I0_opt  = best_x(6);

    % Build replay sequence
    alpha_seq = zeros(4,M);
    I_seq     = zeros(1,M);
    B_actual  = zeros(3,M);
    for k = 1:M
        alpha_rad = best_dirs .* theta_steps(k) + phi_opt(1:4);
        I_k       = I0_opt * cos(theta_steps(k) + phi_opt(5));
        B_k = zeros(3,1);
        for i = 1:4
            B_k = B_k + cos(alpha_rad(i))*Bc(:,i) + sin(alpha_rad(i))*Bs(:,i);
        end
        B_k = B_k + I_k * Bu_coil;
        alpha_seq(:,k) = alpha_rad * 180/pi;
        I_seq(k)       = I_k;
        B_actual(:,k)  = B_k;
    end

    seq.alpha    = alpha_seq;
    seq.I        = I_seq;
    seq.B_actual = B_actual;
    seq.B_des    = B_des;

    sol.phi  = phi_opt;
    sol.I0   = I0_opt;
    sol.dirs = best_dirs;
    sol.cost = best_cost;

    % ── Diagnostics ─────────────────────────────────────────────────────
    % Total field error [mT]
    info.field_errors = vecnorm(B_des - B_actual);

    % Direction error: angle between actual and desired field [deg]
    cos_ang = sum(B_actual .* B_des_hat, 1) ./ max(vecnorm(B_actual), 1e-12);
    info.dir_errors_deg = acos(min(1, max(-1, cos_ang))) * 180/pi;

    % Magnitude error: |B_actual| vs B_des_mag [mT]
    info.mag_errors = vecnorm(B_actual) - B_des_mag;

    % Within-pair angle differences [deg]
    a12 = (best_dirs(1)-best_dirs(2))*theta_steps + (phi_opt(1)-phi_opt(2));
    a34 = (best_dirs(3)-best_dirs(4))*theta_steps + (phi_opt(3)-phi_opt(4));
    info.pair_angles_12_deg = wrapTo180(a12*180/pi);
    info.pair_angles_34_deg = wrapTo180(a34*180/pi);

    % Decomposed cost breakdown
    info.all_scores = all_scores;
end


%% =========================================================================
%  COST FUNCTION  ← edit this to experiment
%
%  x = [phi(1:5); I0]
%
%  FIELD AT STEP k:
%    magnet i : cos(dirs(i)*θ(k)+φ(i))·Bc(:,i) + sin(dirs(i)*θ(k)+φ(i))·Bs(:,i)
%    coil     : I0·cos(θ(k)+φ(5))·Bu_coil
%
%  COST TERMS:
%    J_dir  : sum_k ‖e_perp_k‖²  (error ⊥ to desired direction — primary)
%    J_mag  : sum_k  e_par_k²    (error ∥ to desired direction — soft)
%    J_pair : mean_k(1−cos(α₁−α₂)) + mean_k(1−cos(α₃−α₄))
%             → 0 when pair rotates in-sync; constant 1/pair when opposite dirs
%    J_cont : phase-change penalty from previous solve
% =========================================================================
function J = costFn(x, Bc, Bs, Bu_coil, B_des, B_des_hat, ...
                    theta_steps, dirs, M, w_dir, w_mag, w_pair, w_cont, phi_prev)

    phi = x(1:5);
    I0  = x(6);

    % Superpose fields at all M steps
    B_total = zeros(3, M);
    for i = 1:4
        a       = dirs(i)*theta_steps + phi(i);    % 1×M
        B_total = B_total + cos(a).*Bc(:,i) + sin(a).*Bs(:,i);
    end
    B_total = B_total + I0 * Bu_coil*cos(theta_steps + phi(5));   % 3×M

    % ── Priority 1a: Direction error (⊥ to B_des) ──────────────────────
    e      = B_des - B_total;                        % 3×M
    e_par  = sum(e .* B_des_hat, 1);                 % 1×M  (along desired dir)
    e_perp = e - B_des_hat .* e_par;                 % 3×M  (perpendicular)
    J_dir  = w_dir * sum(sum(e_perp.^2));

    % ── Priority 1b: Magnitude error (∥ to B_des) — very soft ──────────
    J_mag = w_mag * sum(e_par.^2);

    % ── Priority 2: Within-pair angular closeness ───────────────────────
    %  1 − cos(α_i − α_j) averaged over steps:
    %    Same-direction pair  → penalises φᵢ − φⱼ offset (smooth, 0 when equal)
    %    Opposite-direction   → constant ≈ 1 (mean(cos(2θ_k)) = 0 for M÷4 = 0)
    %                           no bias on φ difference — pair is "free"
    a12    = (dirs(1)-dirs(2))*theta_steps + (phi(1)-phi(2));    % 1×M
    a34    = (dirs(3)-dirs(4))*theta_steps + (phi(3)-phi(4));    % 1×M
    J_pair = w_pair * (mean(1 - cos(a12)) + mean(1 - cos(a34)));

    % ── Priority 3: Continuity ──────────────────────────────────────────
    J_cont = 0;
    if w_cont > 0
        dphi   = wrapToPi(phi - phi_prev(1:5));
        dI     = (I0 - phi_prev(6)) / max(abs(phi_prev(6)), 1.0);
        J_cont = w_cont * (sum((dphi/pi).^2) + dI^2);
    end

    J = J_dir + J_mag + J_pair + J_cont;
end


%% =========================================================================
%  GEOMETRY: PHASOR PRECOMPUTATION
% =========================================================================
function [Bc, Bs, Bu_coil] = precomputePhasors(p_T)
%  Bc(:,i) : field [mT] at p_T when magnet i moment points +x
%  Bs(:,i) : field [mT] at p_T when magnet i moment points -y  (CW convention)
%  Bu_coil : field [mT/A] from coil at 1 A (on-axis approx, Z only)

    mu0   = 1.25663706212e-6;
    B_Rem = 1.42;  rm = 0.0745;  h_m = 0.1077;  r_hole = 0.00575;
    V_M   = pi*rm^2*h_m - 6*pi*r_hole^2*h_m;
    m0    = B_Rem*V_M/mu0;

    r_mag = [ 0.337, 0,  0.105;
              0.337, 0, -0.105;
             -0.337, 0,  0.105;
             -0.337, 0, -0.105];

    Bc = zeros(3,4);
    Bs = zeros(3,4);
    for i = 1:4
        D       = dipoleTensor(r_mag(i,:)', p_T, mu0);
        Bc(:,i) = D * [m0;   0;  0];    % moment pointing +x
        Bs(:,i) = D * [0;  -m0;  0];    % moment pointing -y (CW convention)
    end
    Bu_coil = coilField(p_T);
end

function D = dipoleTensor(r_src, p_T, mu0)
    r    = p_T(:) - r_src(:);
    rho  = norm(r);
    rhat = r / rho;
    D    = (mu0/(4*pi)) * (3*(rhat*rhat') - eye(3)) / rho^3 * 1e3;  % → mT
end

function B_unit = coilField(p_T)
%  On-axis circular-loop approx.  Matches Python _coil_field fallback:
%    p_C = p_T + [0,0,0.311]; Bz = mu0·N·R²/(2·(R²+p_C(3)²)^1.5) [T/A]
    mu0 = 1.25663706212e-6;
    R   = 0.15;   N = 100;
    z   = p_T(3) + 0.311;
    Bz  = mu0*N*R^2 / (2*(R^2 + z^2)^1.5) * 1e3;  % [mT/A]
    B_unit = [0; 0; Bz];
end


%% =========================================================================
%  RANDOM STARTS
% =========================================================================
function x0 = randomStart(lb, ub, k, I_max)
    switch k
        case 1, x0 = [0;     0;       0;       0;      0; I_max/2];
        case 2, x0 = [0;     pi/2;    pi;     -pi/2;   0; I_max/2];
        case 3, x0 = [pi/4; -pi/4;  3*pi/4; -3*pi/4;  0; I_max/3];
        case 4, x0 = [pi/2;  pi/2;   pi/2;    pi/2;   0; I_max/2];
        otherwise, x0 = lb + (ub-lb).*rand(6,1);
    end
end


%% =========================================================================
%  VISUALISATION
% =========================================================================
function plotSequence(seq, sol, info, rot_axis, B_des_mag, M, p_T, opts)

    ref = [1;0;0];
    e1  = ref - dot(ref, rot_axis)*rot_axis;
    if norm(e1) < 1e-6, ref=[0;1;0]; e1=ref-dot(ref,rot_axis)*rot_axis; end
    e1  = e1/norm(e1);
    e2  = cross(rot_axis,e1);
    th  = linspace(0,2*pi,200);
    w_pair = getopt(opts,'w_pair',8.0);

    figure('Name','Rotating field sequence','Color','w');
    tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

    % Field trajectory in rotation plane
    nexttile; hold on;
    plot(B_des_mag*cos(th), B_des_mag*sin(th), 'Color',[0.8 0.8 0.8],'LineWidth',0.8);
    plot(e1'*seq.B_des,    e2'*seq.B_des,    'k--','LineWidth',1,'DisplayName','desired');
    plot(e1'*seq.B_actual, e2'*seq.B_actual, 'b-o','LineWidth',1.5,'MarkerSize',5,'DisplayName','achieved');
    axis equal; grid on; legend('FontSize',8);
    title('field in rotation plane'); xlabel('e_1 (mT)'); ylabel('e_2 (mT)');

    % Direction error [deg] per step
    nexttile;
    bar(1:M, info.dir_errors_deg, 'FaceColor',[0.50 0.47 0.87],'EdgeColor','none');
    xlabel('step k'); ylabel('deg');
    title(sprintf('direction error   mean=%.1f°   max=%.1f°', ...
        mean(info.dir_errors_deg), max(info.dir_errors_deg)));
    grid on;

    % Out-of-plane (axial) component
    nexttile;
    bar(1:M, rot_axis'*seq.B_actual, 'FaceColor',[0.85 0.35 0.19],'EdgeColor','none');
    yline(0,'--k'); xlabel('step k'); ylabel('mT');
    title('out-of-plane B (want \approx 0)'); grid on;

    % Magnet angles across steps
    nexttile;
    plot(1:M, seq.alpha(1,:), 1:M, seq.alpha(2,:), ...
         1:M, seq.alpha(3,:), 1:M, seq.alpha(4,:), '-o','MarkerSize',4);
    legend('\theta_1','\theta_2','\theta_3','\theta_4','Location','best','FontSize',8);
    xlabel('step k'); ylabel('deg');
    title(sprintf('magnet angles   dirs=[%+d %+d %+d %+d]', sol.dirs));
    grid on;

    % Within-pair angle differences
    nexttile; hold on;
    bar(1:M, info.pair_angles_12_deg, 0.7, 'FaceColor',[0.20 0.63 0.79],'EdgeColor','none','DisplayName','pair 1-2');
    plot(1:M, info.pair_angles_34_deg, 's-','Color',[0.93 0.69 0.13],'LineWidth',1.5,'MarkerSize',5,'DisplayName','pair 3-4');
    yline(0,'--k','LineWidth',0.8);
    legend('FontSize',8,'Location','best');
    xlabel('step k'); ylabel('deg');
    title(sprintf('within-pair angle diff   RMS_{12}=%.1f°   RMS_{34}=%.1f°', ...
        rms(info.pair_angles_12_deg), rms(info.pair_angles_34_deg)));
    ylim([-190 190]); grid on;

    % Coil current
    nexttile;
    plot(1:M, seq.I, '-o','Color',[0.22 0.54 0.87],'MarkerSize',4);
    yline(0,'--k'); xlabel('step k'); ylabel('A');
    title(sprintf('coil current   I_0=%.2f A', sol.I0)); grid on;

    sgtitle(sprintf('p_T=[%.2f %.2f %.2f]  axis=[%.0f %.0f %.0f]  M=%d  w_{pair}=%.1f  cost=%.3e', ...
            p_T, rot_axis, M, w_pair, sol.cost));
end

function plotScenario(results, B_des_mag, M)
    n_seg  = length(results);
    colors = [0.50 0.47 0.87; 0.11 0.62 0.46; 0.85 0.35 0.19];
    names  = {'Segment A','Segment B (new axis)','Segment C'};
    th     = linspace(0,2*pi,100);

    figure('Name','Scenario test','Color','w');
    tiledlayout(2,3,'TileSpacing','compact','Padding','compact');

    % Row 1: field trajectory per segment
    for s = 1:n_seg
        nexttile;
        res = results{s};
        n   = res.seg.rot_axis / norm(res.seg.rot_axis);
        ref = [1;0;0];
        e1  = ref - dot(ref,n)*n; if norm(e1)<1e-6, ref=[0;1;0]; e1=ref-dot(ref,n)*n; end
        e1  = e1/norm(e1);  e2 = cross(n,e1);
        hold on;
        plot(B_des_mag*cos(th), B_des_mag*sin(th), 'Color',[0.85 0.85 0.85],'LineWidth',0.8);
        plot(e1'*res.seq.B_des,    e2'*res.seq.B_des,    'x','Color',[0.7 0.7 0.7],'MarkerSize',6,'DisplayName','desired');
        plot(e1'*res.seq.B_actual, e2'*res.seq.B_actual, 'o-','Color',colors(s,:),...
             'LineWidth',1.5,'MarkerSize',5,'DisplayName','achieved');
        axis equal; grid on; legend('FontSize',7,'Location','best');
        title(sprintf('%s  p=[%.2f %.2f %.2f]\nμ dir err=%.1f°', ...
              names{s}, res.seg.p_T, mean(res.info.dir_errors_deg)),'FontSize',9);
        xlabel('e_1 (mT)'); ylabel('e_2 (mT)');
    end

    % Row 2 left: direction error per segment
    nexttile; hold on;
    for s = 1:n_seg
        bar((s-1)*M+1:s*M, results{s}.info.dir_errors_deg, ...
            'FaceColor',colors(s,:),'EdgeColor','none');
        xline((s-1)*M+0.5,'--','Color',[0.7 0.7 0.7],'LineWidth',0.8);
    end
    xlabel('step k'); ylabel('deg');
    title('direction error across segments','FontWeight','normal'); grid on;

    % Row 2 middle: within-pair angle RMS per segment
    nexttile;
    rms12 = cellfun(@(r) rms(r.info.pair_angles_12_deg), results);
    rms34 = cellfun(@(r) rms(r.info.pair_angles_34_deg), results);
    b = bar([rms12; rms34]', 'grouped');
    b(1).FaceColor = [0.20 0.63 0.79]; b(1).EdgeColor = 'none';
    b(2).FaceColor = [0.93 0.69 0.13]; b(2).EdgeColor = 'none';
    xticklabels({'A','B','C'});
    ylabel('deg'); grid on;
    legend('pair 1-2','pair 3-4','FontSize',8,'Location','best');
    title('within-pair angle RMS (want: small)','FontWeight','normal');

    % Row 2 right: phase jumps at transitions
    nexttile; hold on;
    for s = 2:n_seg
        dphi = abs(wrapToPi(results{s}.sol.phi - results{s-1}.sol.phi));
        bar(1:5, dphi*180/pi, 'FaceColor',colors(s,:),'EdgeColor','none', ...
            'DisplayName',sprintf('%s\rightarrow%s', names{s-1}(end), names{s}(end)));
    end
    xticklabels({'\phi_1','\phi_2','\phi_3','\phi_4','\phi_5'});
    ylabel('deg'); grid on;
    title('phase jumps at transitions (want: small)','FontWeight','normal');
    legend('FontSize',7,'Location','best');

    sgtitle(sprintf('M=%d  B_{des}=%.1f mT', M, B_des_mag));
end


%% =========================================================================
%  UTILITY
% =========================================================================
function v = getopt(s, f, d)
    if isfield(s,f), v = s.(f); else, v = d; end
end
