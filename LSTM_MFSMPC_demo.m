% =========================================================================
% LSTM-based Actor–Critic Neural Network--MFSMPC numerical test
% -------------------------------------------------------------------------
%   The plant is a simple SISO nonlinear benchmark:
%       y(k+1) = y(k)/(1 + y(k)^2) + u(k) + d(k)
%   where d(k) is an external disturbance.
%
%   The MFSMPC uses a pseudo partial derivative phi(k) (updated online).
%   The control increment has two parts:
%       Δu_sw: robust/SMC-like term from the predictive structure
%       Δu_eq: equivalent term using phi(k), reference, sliding variable s(k),
%              the LSTM disturbance estimate, and the Actor output.
%
% What this file includes:
%   1) Reference trajectory generator (constant reference by default)
%   2) MFSMPC core (pseudo partial derivative and short prediction)
%   3) LSTM (Critic) for disturbance *increment* estimation + Adam updates
%   4) Actor for feedforward compensation + projection-type weight update
%   5) Closed-loop simulation and basic plots
%
% The following parameters can be modified to improve tracking performance
% (such as steady-state error, tracking speed, etc.):
%
% omega greekk M_bound Ki_actor width_a lra
%
% Tested with: MATLAB R2022a+ (local functions at EOF)
% =========================================================================

clear; clc; close all
rng(1);                             % reproducible randomness

% ------------------------------- Simulation -------------------------------
T = 3500;                           % simulation length (steps)
h = 0.01;                           % (unused in this discrete example, reserved)

% -------------------------- Reference Trajectory --------------------------
yd = ones(1, T);                    % constant reference (1). Replace if needed.

% --------------------- Allocate & Initialize Signals ----------------------
y  = zeros(1, T+1);                 % output (note: length T+1 because y(k+1) used)
u  = zeros(1, T);                   % control input
e  = zeros(1, T+1);                 % tracking error
E  = zeros(1, T+1);                 % integral of error
F  = zeros(1, T+1);                 % integral of |e|^alpha (alpha>0)
s  = zeros(1, T+1);                 % sliding variable
phi = zeros(1, T+1);  phi(1) = 0.8; % pseudo partial derivative (PPD), initialized

% (diagnostics)
d_true            = zeros(1, T);    % true disturbance
d_true_increment  = zeros(1, T);    % Δd_true = d(k) - d(k-1)
d_hat_increment   = zeros(1, T);    % LSTM's estimated disturbance increment
RNN               = zeros(1, T);    % Actor's feedforward output
delta_u_sw        = zeros(1, T);    % switching (robust) control increment
delta_u_eq        = zeros(1, T);    % equivalent control increment

% ------------------------------ MFSMPC Params ------------------------------
epsilon = 1e-5;     % small threshold for PPD guarding
omega   = 0.5;      % tuning parameter (gradient-like step)
greekk  = 0.5;      % regularization in denominator
Np = 3; Nu = 1;     % horizon lengths (kept minimal here)
V  = 1;             % switching gain (Δu_sw)
theta_reg = 1;      % regularization for the (A_hat'*A_hat + theta*I) term
M_bound   = 0.5;    % bound for Theta update (re-projection)

% sliding variable coefficients (integral-type)
alpha_exp = 1;      % exponent in |e|^alpha (alpha>0)
b  = 1;             % weight for F integral
k1 = 0.9;           % integral error gain
k2 = 0.2;           % |e|^alpha integral gain
delta_lm  = 0.8;    % RLS-like denominator in Theta update

% Predictor/identifier placeholders
Theta1 = ones(Np, T+1);     % estimated coefficient(s) for prediction (scalar here)
phi_hta = zeros(Np, T+1);   % regressor buffer for PPD (scalar here)

% --------------------------- LSTM (Critic) Setup --------------------------
% Architecture: input = [y(k); u(k-1)] -> hidden (3 units) -> output = Δd_hat(k)
inputSize  = 2;  hiddenSize = 3;  outputSize = 1;

Wf = randn(hiddenSize, inputSize) * sqrt(2/(inputSize+hiddenSize));
Wi = randn(hiddenSize, inputSize) * sqrt(2/(inputSize+hiddenSize));
Wc = randn(hiddenSize, inputSize) * sqrt(2/(inputSize+hiddenSize));
Wo = randn(hiddenSize, inputSize) * sqrt(2/(inputSize+hiddenSize));

Uf = randn(hiddenSize, hiddenSize) * sqrt(2/hiddenSize);
Ui = randn(hiddenSize, hiddenSize) * sqrt(2/hiddenSize);
Uc = randn(hiddenSize, hiddenSize) * sqrt(2/hiddenSize);
Uo = randn(hiddenSize, hiddenSize) * sqrt(2/hiddenSize);

bf = zeros(hiddenSize, 1); bi = zeros(hiddenSize, 1);
bc = zeros(hiddenSize, 1); bo = zeros(hiddenSize, 1);

Wy = randn(outputSize, hiddenSize) * sqrt(2/hiddenSize);
by = zeros(outputSize, 1);

% Adam optimizer state for LSTM parameters
eta = 0.05; beta1 = 0.9; beta2 = 0.999; epsilon_adam = 1e-8;
m = struct('Wf',0,'Wi',0,'Wc',0,'Wo',0,'Uf',0,'Ui',0,'Uc',0,'Uo',0,'Wy',0);
v = struct('Wf',0,'Wi',0,'Wc',0,'Wo',0,'Uf',0,'Ui',0,'Uc',0,'Uo',0,'Wy',0);

% LSTM hidden/cell states
c_prev = zeros(hiddenSize, 1);
h_prev = zeros(hiddenSize, 1);

% ------------------------------ Actor ---------------------------------
% Input to Actor: z = [e(k); s(k)] (2-dimensional)
% Output: a(k) ∈ R (feedforward compensation)
Ki_actor = 0.5;                 % gain for critic signal within tanh(·)
centers = -2:0.5:2;             % grid centers for Actor (tunable)
[Z1, Z2] = meshgrid(centers, centers);
c_a = [Z1(:)'; Z2(:)'];         % 2 × N nodes
Node_a = size(c_a, 2);
width_a = 0.7;                  % width (tunable)
Sa = zeros(Node_a,1);           % basis activations φ_i(z)

Wa = 0.5 * ones(Node_a, 1);     % Actor weights (SISO)
Wa_bound = 5 * ones(Node_a, 1); % projection bound (element-wise bound by norm)
lra = 0.08;                     % Actor learning rate
proj_eps = 1e-8;                % small epsilon in projection

% ------------------------------- Main Loop --------------------------------
% Initialize some early-step variables
y(1:3) = 0;                     % just to be safe for early differences
u(1:2) = 0;

for k = 2:T-1

    % -------------------- Pseudo Partial Derivative ------------------
    if k == 2
        delta_u = 0; delta_y = 0; delta_d_hat_obs = 0;
    else
        delta_u         = u(k-1) - u(k-2);
        delta_y         = y(k)   - y(k-1);
        % "observed" disturbance increment ≈ output increment minus PPD contribution
        delta_d_hat_obs = delta_y - phi(k-1) * delta_u;
    end

    % Update phi(k) (pseudo partial derivative) with a normalized adaptation
    phi(k) = phi(k-1) + omega * delta_u * ...
            (y(k) - delta_d_hat_obs - y(k-1) - phi(k-1)*delta_u) / (greekk + delta_u^2);

    % Guard against small magnitude and sign flip (avoid dividing by ~0 later)
    if abs(phi(k)) <= epsilon || delta_u <= epsilon || sign(phi(k)) ~= sign(phi(1))
        phi(k) = phi(1);
    end

    % --------------------------- Tracking Error ---------------------------
    e(k) = y(k) - yd(k);

    % ----------------------------- LSTM (Critic) --------------------------
    % Forward pass: input x_in = [y(k); u(k-1)]
    x_in = [y(k); u(k-1)];

    ft = sigmoid(Wf * x_in + Uf * h_prev + bf);
    it = sigmoid(Wi * x_in + Ui * h_prev + bi);
    c_hat = tanh(Wc * x_in + Uc * h_prev + bc);

    ct = ft .* c_prev + it .* c_hat;
    ot = sigmoid(Wo * x_in + Uo * h_prev + bo);
    ht = ot .* tanh(ct);

    % LSTM output: estimated disturbance increment (model target is an increment)
    d_hat = Wy * ht + by;  % scalar
    d_hat_increment(k) = d_hat;

    % Training signal: try to fit the "observed" increment (delta_d_hat_obs)
    err_out = delta_d_hat_obs - d_hat;  % residual

    % Output layer gradients
    dWy = err_out * ht';
    dby = err_out;

    % Backprop to LSTM gates
    delta_ht = Wy' * err_out;
    delta_ot = delta_ht .* tanh(ct) .* dsigmoid(ot);
    delta_ct = delta_ht .* ot .* dtanh(ct);
    delta_ft = delta_ct .* c_prev .* dsigmoid(ft);
    delta_it = delta_ct .* c_hat .* dsigmoid(it);
    delta_c_hat = delta_ct .* it .* dtanh(c_hat);

    dWf = delta_ft * x_in'; dWi = delta_it * x_in';
    dWc = delta_c_hat * x_in'; dWo = delta_ot * x_in';
    dUf = delta_ft * h_prev'; dUi = delta_it * h_prev';
    dUc = delta_c_hat * h_prev'; dUo = delta_ot * h_prev';
    dbf = delta_ft; dbi = delta_it; dbc = delta_c_hat; dbo = delta_ot;

    % Adam updates (as implemented here; signs follow this code's conventions)
    fields = {'Wf','Wi','Wc','Wo','Uf','Ui','Uc','Uo','Wy'};
    for idx = 1:length(fields)
        field = fields{idx};
        grad = eval(['d' field]);           
        m.(field) = beta1*m.(field) + (1-beta1)*grad;
        v.(field) = beta2*v.(field) + (1-beta2)*(grad.^2);
        m_hat = m.(field) / (1 - beta1^k);
        v_hat = v.(field) / (1 - beta2^k);
        eval([field ' = ' field ' + eta * m_hat ./ (sqrt(v_hat) + epsilon_adam);']); 
    end
    bf = bf + eta * dbf; bi = bi + eta * dbi; bc = bc + eta * dbc; bo = bo + eta * dbo; by = by + eta * dby;

    % Update LSTM states for next step
    c_prev = ct; h_prev = ht;

    % ------------------------- Short-Horizon Predictor --------------------
    % Here Np = 1, so phi_hta(:,k) reduces to the latest phi(k-1)
    if k < Np+1
        phi_hta(:,k) = zeros(Np,1);
    else
        phi_hta(:,k) = phi(k-1);
    end

    % Simple RLS-like update for Theta1 (scalar here)
    if k ~= 1
        denom = (delta_lm + phi_hta(:,k-1)'*phi_hta(:,k-1));
        Theta1(:,k) = Theta1(:,k-1) + ...
            (phi_hta(:,k-1) * (phi(k) - phi_hta(:,k-1)'*Theta1(:,k-1))) / denom;
    end
    % Optional re-projection (keep within a reasonable magnitude)
    if any(abs(Theta1(:,k)) >= M_bound)
        Theta1(:,k) = Theta1(:,1);
    end

    % Build A_hat (prediction Jacobian-like term); with Np=3,Nu=1 
    A_hat = ones(Np,1) * phi(k);  % = phi(k)

    % ----------------- Sliding Variable and Control Increments ------------
    % Sliding variable s(k) = e + k1*∫e + b*k2*∫|e|^alpha
    E(k) = E(k-1) + e(k);
    F(k) = F(k-1) + sign(e(k)) * abs(e(k))^alpha_exp;
    s(k) = e(k) + k1 * E(k) + b * k2 * F(k);

    % ---- Actor (forward): a(k) = W_a^T * Φ(z), z = [e; s] ----------
    z = [e(k); s(k)];
    for i = 1:Node_a
        diff = z - c_a(:,i);
        Sa(i,1) = exp( - (diff.'*diff) / (width_a^2) );
    end
    RNN(k) = Wa.' * Sa;

    % ---- Switching/robust term (Δu_sw): pseudo-inverse with regularization
    %      Δu_sw = -V * (A_hat'*A_hat + θI)^(-1) * A_hat' * (1_Np * s)
    G = (A_hat'*A_hat + theta_reg*eye(Nu));
    delta_u_sw(k) = - V * (G \ (A_hat' * (ones(Np,1)*s(k))));

    % ---- Equivalent term (Δu_eq): uses phi(k) and compensates both d_hat and a(k)
    %      Δu_eq ≈ phi(k)^(-1) * ( s - y + y_d(k+1) - k1*∫e - b*k2*∫|e|^α - d_hat - a_actor )
    phi_eff = phi(k);  % already guarded
    comp = ( s(k) - y(k) + yd(k+1) - k1*E(k) - b*k2*F(k) - d_hat - RNN(k) );
    delta_u_eq(k) = (1 / phi_eff) * comp;

    % Control input update
    u(k) = u(k-1) + delta_u_eq(k) + delta_u_sw(k);

    % ----------------------- Actor (weight update) --------------------
    % Learning signal inspired by actor–critic idea:
    %   ρ = Φ(z) * tanh( a(k) + Ki * d_hat )
    rho = Sa * tanh( RNN(k) + Ki_actor * d_hat );

    % Projection-type weight update to avoid runaway growth:
    if (norm(Wa) < norm(Wa_bound)) || (abs(norm(Wa) - norm(Wa_bound)) < proj_eps && (Wa.'*rho) > 0)
        dWa = -lra * rho;
    else
        % projection correction term
        dWa = -lra * rho + lra * ((Wa.'*rho)/(norm(Wa)^2 + proj_eps)) * Wa;
    end
    Wa = Wa + dWa;

    % ------------------------------ Plant Step ----------------------------
    % External disturbance (can be modified as needed)
    d_true(k) = 0.5*sin(k/50) + 0.4*cos(k/80);

    if k == 2
        d_true_increment(k) = d_true(k);              % first increment baseline
    else
        d_true_increment(k) = d_true(k) - d_true(k-1);
    end

    % Plant dynamics
    y(k+1) = y(k)/(1 + y(k)^2) + u(k) + d_true(k);
end

% --------------------------------- Plots ----------------------------------
figure('Name','Output Tracking');
plot(1:T, yd, 'LineWidth', 1.2); hold on;
plot(0:T-1, y(1:T), 'LineWidth', 1.2);
grid on; xlabel('k'); ylabel('Output');
legend('y_d', 'y', 'Location', 'Best');
title('Reference Tracking');

figure('Name','Disturbance Increment vs Estimate');
plot(1:T-1, d_hat_increment(1:T-1), 'LineWidth', 1.2); hold on;
plot(1:T-1, d_true_increment(1:T-1), 'LineWidth', 1.2);
grid on; xlabel('k'); ylabel('Increment');
legend('\Delta d\_hat (LSTM)', '\Delta d\_{true}', 'Location', 'Best');
title('LSTM Disturbance Increment Estimation');

figure('Name','Actor Output');
plot(1:T-1, RNN(1:T-1), 'LineWidth', 1.2);
grid on; xlabel('k'); ylabel('a(k)');
title('Actor Feedforward Compensation');

% ============================= Local Functions ============================
function y = sigmoid(x)
    y = 1 ./ (1 + exp(-x)); 
end
function y = dsigmoid(x)
    y = x .* (1 - x);     
end     
function y = dtanh(x)
    y = 1 - tanh(x).^2;    
end
