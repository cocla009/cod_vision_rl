"""
1000 Hz Inertial-Frame Cascade PID + Damiao DM4310 v1.1 (24V, 10:1 QDD) Gimbal Dynamics.

Accurately models:
  - DM4310 v1.1 24V Torque-Speed Envelope (3.0 N*m rated, 7.0 N*m peak, 12.57 rad/s rated, 20.94 rad/s no-load)
  - 10:1 planetary gearbox Coulomb friction, viscous damping, and backlash deadband
  - Slip-ring & bearing yaw coupling torque during ego chassis spinning (0~12 rad/s)
  - Pitch static gravity torque (0.6008 N*m from URDF) + MCU gravity feedforward
  - Option A Pitch hard stops (-10.0 deg to +45.0 deg)
  - C-board IMU (link_1) lever-arm kinematics + gyro/accel noise, bias, and friction-wheel vibration
"""
from __future__ import annotations
import math
import torch
from .math_utils import wrap_angle, euler_yaw_elev_roll_to_rotmat, gravity_in_body


class DM4310GimbalSim:
    TRACE_COLUMNS = ("yaw", "yaw_vel", "tau_yaw", "pitch", "pitch_vel", "yaw_des", "pitch_des")

    def __init__(
        self,
        num_envs: int,
        robot_cfg: dict,
        dr_cfg: dict,
        device: torch.device,
        dt: float = 0.01,
        enable_trace: bool | None = None,
    ) -> None:
        self.N = num_envs
        self.device = device
        self.robot_cfg = robot_cfg
        self.dr_cfg = dr_cfg
        # Control / IMU observation period (used by the optional Real2Sim accel LPF)
        self.imu_dt = float(dt)

        # Nominal parameters from URDF (果冻布丁总装配.urdf)
        self.J_yaw_nom = float(robot_cfg["joints"]["yaw"]["inertia_zz_kgm2"])        # 0.10747
        self.J_pitch_nom = float(robot_cfg["joints"]["pitch"]["inertia_yy_kgm2"])    # 0.015606
        self.pitch_grav_nom = float(robot_cfg["joints"]["pitch"]["static_gravity_torque_at_zero_nm"])  # 0.6008

        lim = robot_cfg["joints"]["pitch"]["limits_std_elev_deg"]
        self.pitch_hard_min = math.radians(float(lim["hard_min_deg"]))  # -10.0 deg
        self.pitch_soft_min = math.radians(float(lim["soft_min_deg"]))  # -9.5 deg
        self.pitch_hard_max = math.radians(float(lim["hard_max_deg"]))  # +45.0 deg
        self.pitch_soft_max = math.radians(float(lim["soft_max_deg"]))  # +40.0 deg

        # DM4310 v1.1 24V specs
        act = robot_cfg["actuator_dm4310"]
        self.tau_peak_nom = float(act["peak_torque_nm"])           # 7.0 N*m
        self.omega_rated = float(act["rated_speed_rads"])          # 12.5664 rad/s
        self.omega_no_load = float(act["no_load_speed_rads"])      # 20.9440 rad/s

        # C-board IMU lever arm relative to pitch pivot (in pich_link frame: +X fwd, +Y left, +Z up)
        imu_pos = robot_cfg["frames_in_pitch_link"]["imu"]["position_m"]
        # Subtract pitch pivot Y offset (barrel is at y=0.035, IMU is at y=0.0351 -> lever arm from yaw/pitch axis)
        self.r_imu_pitch = torch.tensor(
            [imu_pos[0], imu_pos[1] - 0.0350, imu_pos[2]], dtype=torch.float32, device=device
        )  # [-0.0455, +0.0001, +0.0031] m

        # Gimbal inertial states (standard Z-up: +yaw CCW, +elev UP)
        self.yaw = torch.zeros(self.N, device=device)
        self.yaw_vel = torch.zeros(self.N, device=device)
        self.yaw_acc = torch.zeros(self.N, device=device)

        self.pitch = torch.zeros(self.N, device=device)
        self.pitch_vel = torch.zeros(self.N, device=device)
        self.pitch_acc = torch.zeros(self.N, device=device)

        # Last applied actuator torques (for regularization & Critic privileged obs)
        self.tau_yaw = torch.zeros(self.N, device=device)
        self.tau_pitch = torch.zeros(self.N, device=device)

        # Per-env domain randomized parameters (realistic RM DM4310 1 kHz cascade PID stiffness)
        self.J_yaw = torch.full((self.N,), self.J_yaw_nom, device=device)
        self.J_pitch = torch.full((self.N,), self.J_pitch_nom, device=device)
        self.kp_yaw = torch.full((self.N,), 120.0, device=device)
        self.kd_yaw = torch.full((self.N,), 6.6, device=device)
        self.kp_pitch = torch.full((self.N,), 62.0, device=device)
        self.kd_pitch = torch.full((self.N,), 2.0, device=device)
        self.fc_yaw = torch.full((self.N,), 0.10, device=device)
        self.fc_pitch = torch.full((self.N,), 0.05, device=device)
        # Optional asymmetric yaw Coulomb friction (Real2Sim hook).  When the dr_cfg
        # keys are absent both sides alias the legacy symmetric fc_yaw exactly.
        self.fc_yaw_pos = torch.full((self.N,), 0.10, device=device)
        self.fc_yaw_neg = torch.full((self.N,), 0.10, device=device)
        self._has_fc_yaw_pos = "coulomb_friction_yaw_pos_nm" in dr_cfg
        self._has_fc_yaw_neg = "coulomb_friction_yaw_neg_nm" in dr_cfg
        self._asym_yaw_friction = self._has_fc_yaw_pos or self._has_fc_yaw_neg
        self.bv_yaw = torch.full((self.N,), 0.03, device=device)
        self.bv_pitch = torch.full((self.N,), 0.015, device=device)
        self.backlash_yaw = torch.zeros(self.N, device=device)
        self.backlash_pitch = torch.zeros(self.N, device=device)
        self.grav_bias_pitch = torch.zeros(self.N, device=device)
        self.slip_ring_c = torch.full((self.N,), 0.04, device=device)
        self.torque_scale = torch.ones(self.N, device=device)

        # MCU 1 kHz reference velocity feedforward states (eliminates steady-state Kd*omega lag!)
        self.prev_yaw_des = torch.zeros(self.N, device=device)
        self.prev_pitch_des = torch.zeros(self.N, device=device)
        self.yaw_vel_ff = torch.zeros(self.N, device=device)
        self.pitch_vel_ff = torch.zeros(self.N, device=device)

        # Optional Real2Sim v2 MCU cascade velocity-loop clamp & velocity-FF gain.
        # When absent from dr_cfg, legacy unbounded PD + 1.0 FF gain is used bit-exact.
        self._has_yaw_vel_max = "yaw_vel_max_rads" in dr_cfg
        self._has_pitch_vel_max = "pitch_vel_max_rads" in dr_cfg
        self._has_mcu_ff_yaw = "mcu_vel_ff_gain_yaw" in dr_cfg
        self._has_mcu_ff_pitch = "mcu_vel_ff_gain_pitch" in dr_cfg
        self.yaw_vel_max = torch.full((self.N,), 1e6, device=device)
        self.pitch_vel_max = torch.full((self.N,), 1e6, device=device)
        self.mcu_vel_ff_gain_yaw = torch.ones(self.N, device=device)
        self.mcu_vel_ff_gain_pitch = torch.ones(self.N, device=device)

        # IMU noise & bias parameters
        self.gyro_noise_std = torch.full((self.N,), 0.015, device=device)
        self.gyro_bias = torch.zeros((self.N, 3), device=device)
        self.accel_noise_std = torch.full((self.N,), 0.6, device=device)
        self.accel_bias = torch.zeros((self.N, 3), device=device)
        self.enc_noise_std = float(dr_cfg.get("encoder_noise_std_rad", 0.001))

        # Optional 15 Hz first-order accel LPF (default 0.0 = disabled, bit-exact legacy)
        self.accel_lpf_hz = float(dr_cfg.get("accel_lpf_hz", 0.0) or 0.0)
        self.accel_lpf_state = torch.zeros((self.N, 3), device=device)
        self.accel_lpf_has = torch.zeros(self.N, dtype=torch.bool, device=device)

        # Optional 1 kHz env-0 trace hook (default False = zero training overhead)
        if enable_trace is None:
            enable_trace = bool(dr_cfg.get("enable_trace", False))
        self.enable_trace = bool(enable_trace)
        self._trace: list[tuple[float, float, float, float, float, float, float]] = []

        # Backlash memory states (motor shaft angle offset inside deadband)
        self.yaw_backlash_state = torch.zeros(self.N, device=device)
        self.pitch_backlash_state = torch.zeros(self.N, device=device)

    def _rand_range(self, env_ids: torch.Tensor, lo_hi: list[float], dr_scale: float, mid: float | None = None) -> torch.Tensor:
        n = env_ids.numel()
        lo, hi = float(lo_hi[0]), float(lo_hi[1])
        center = 0.5 * (lo + hi) if mid is None else mid
        half = 0.5 * (hi - lo) * dr_scale
        return center + (2.0 * torch.rand(n, device=self.device) - 1.0) * half

    def _sample_side_friction(self, spec, env_ids: torch.Tensor, dr_scale: float) -> torch.Tensor:
        """Sample an optional friction side: scalar = fixed N*m, [lo, hi] = DR range."""
        if isinstance(spec, (list, tuple)):
            return self._rand_range(env_ids, spec, dr_scale)
        return torch.full((env_ids.numel(),), float(spec), device=self.device)

    def pop_trace(self) -> torch.Tensor:
        """Return and clear the recorded env-0 1 kHz trace [T, 7].

        Column order matches ``TRACE_COLUMNS``:
        (yaw, yaw_vel, tau_yaw, pitch, pitch_vel, yaw_des, pitch_des).
        """
        if not self._trace:
            return torch.empty((0, 7), dtype=torch.float32)
        out = torch.tensor(self._trace, dtype=torch.float32)
        self._trace.clear()
        return out

    def reset(
        self,
        env_ids: torch.Tensor,
        init_yaw: torch.Tensor,
        init_pitch: torch.Tensor,
        dr_scale: float = 1.0,
    ) -> None:
        self.yaw[env_ids] = wrap_angle(init_yaw)
        self.pitch[env_ids] = torch.clamp(init_pitch, self.pitch_soft_min, self.pitch_soft_max)
        self.yaw_vel[env_ids] = 0.0
        self.pitch_vel[env_ids] = 0.0
        self.yaw_acc[env_ids] = 0.0
        self.pitch_acc[env_ids] = 0.0
        self.tau_yaw[env_ids] = 0.0
        self.tau_pitch[env_ids] = 0.0
        self.yaw_backlash_state[env_ids] = 0.0
        self.pitch_backlash_state[env_ids] = 0.0
        self.prev_yaw_des[env_ids] = wrap_angle(init_yaw)
        self.prev_pitch_des[env_ids] = torch.clamp(init_pitch, self.pitch_soft_min, self.pitch_soft_max)
        self.yaw_vel_ff[env_ids] = 0.0
        self.pitch_vel_ff[env_ids] = 0.0

        dr = self.dr_cfg
        if dr.get("enabled", True) and dr_scale > 0.0:
            self.J_yaw[env_ids] = self.J_yaw_nom * self._rand_range(env_ids, dr["inertia_scale"], dr_scale, mid=1.0)
            self.J_pitch[env_ids] = self.J_pitch_nom * self._rand_range(env_ids, dr["inertia_scale"], dr_scale, mid=1.0)
            self.kp_yaw[env_ids] = self._rand_range(env_ids, dr["kp_yaw_range"], dr_scale)
            self.kd_yaw[env_ids] = self._rand_range(env_ids, dr["kd_yaw_range"], dr_scale)
            self.kp_pitch[env_ids] = self._rand_range(env_ids, dr["kp_pitch_range"], dr_scale)
            self.kd_pitch[env_ids] = self._rand_range(env_ids, dr["kd_pitch_range"], dr_scale)
            self.fc_yaw[env_ids] = self._rand_range(env_ids, dr["coulomb_friction_yaw_nm"], dr_scale)
            self.fc_pitch[env_ids] = self._rand_range(env_ids, dr["coulomb_friction_pitch_nm"], dr_scale)
            self.bv_yaw[env_ids] = self._rand_range(env_ids, dr["viscous_damping_yaw"], dr_scale)
            self.bv_pitch[env_ids] = self._rand_range(env_ids, dr["viscous_damping_pitch"], dr_scale)
            self.backlash_yaw[env_ids] = self._rand_range(env_ids, dr["backlash_rad"], dr_scale, mid=0.0).abs()
            self.backlash_pitch[env_ids] = self._rand_range(env_ids, dr["backlash_rad"], dr_scale, mid=0.0).abs()
            self.grav_bias_pitch[env_ids] = self._rand_range(env_ids, dr["pitch_gravity_bias_nm"], dr_scale, mid=0.0)
            self.slip_ring_c[env_ids] = self._rand_range(env_ids, dr["slip_ring_coupling_coeff"], dr_scale)
            self.torque_scale[env_ids] = self._rand_range(env_ids, dr["motor_torque_scale"], dr_scale, mid=1.0)

            self.gyro_noise_std[env_ids] = self._rand_range(env_ids, dr["gyro_noise_std_rads"], dr_scale)
            gb_lo, gb_hi = dr["gyro_bias_rads"]
            self.gyro_bias[env_ids] = (2.0 * torch.rand((env_ids.numel(), 3), device=self.device) - 1.0) * (0.5 * (gb_hi - gb_lo) * dr_scale)
            self.accel_noise_std[env_ids] = self._rand_range(env_ids, dr["accel_noise_std_ms2"], dr_scale)
            ab_lo, ab_hi = dr["accel_bias_ms2"]
            self.accel_bias[env_ids] = (2.0 * torch.rand((env_ids.numel(), 3), device=self.device) - 1.0) * (0.5 * (ab_hi - ab_lo) * dr_scale)

        # Optional asymmetric yaw Coulomb friction overrides (applies even with DR disabled).
        # When the keys are absent this is a pure copy of the legacy symmetric fc_yaw and
        # the legacy friction branch is used verbatim (bit-exact).
        self.fc_yaw_pos[env_ids] = self.fc_yaw[env_ids]
        self.fc_yaw_neg[env_ids] = self.fc_yaw[env_ids]
        if self._asym_yaw_friction:
            side_scale = dr_scale if (dr.get("enabled", True) and dr_scale > 0.0) else 0.0
            if self._has_fc_yaw_pos:
                self.fc_yaw_pos[env_ids] = self._sample_side_friction(
                    dr["coulomb_friction_yaw_pos_nm"], env_ids, side_scale
                )
            if self._has_fc_yaw_neg:
                self.fc_yaw_neg[env_ids] = self._sample_side_friction(
                    dr["coulomb_friction_yaw_neg_nm"], env_ids, side_scale
                )
        # Optional Real2Sim v2 cascade velocity limits & MCU velocity-FF gains.
        opt_scale = dr_scale if (dr.get("enabled", True) and dr_scale > 0.0) else 0.0
        if self._has_yaw_vel_max:
            self.yaw_vel_max[env_ids] = self._sample_side_friction(
                dr["yaw_vel_max_rads"], env_ids, opt_scale
            ).clamp(min=0.5)
        if self._has_pitch_vel_max:
            self.pitch_vel_max[env_ids] = self._sample_side_friction(
                dr["pitch_vel_max_rads"], env_ids, opt_scale
            ).clamp(min=0.5)
        if self._has_mcu_ff_yaw:
            self.mcu_vel_ff_gain_yaw[env_ids] = self._sample_side_friction(
                dr["mcu_vel_ff_gain_yaw"], env_ids, opt_scale
            ).clamp(min=0.0, max=2.0)
        if self._has_mcu_ff_pitch:
            self.mcu_vel_ff_gain_pitch[env_ids] = self._sample_side_friction(
                dr["mcu_vel_ff_gain_pitch"], env_ids, opt_scale
            ).clamp(min=0.0, max=2.0)
        self.accel_lpf_has[env_ids] = False

    def _dm4310_torque_limit(self, tau_cmd: torch.Tensor, rel_omega: torch.Tensor) -> torch.Tensor:
        """
        DM4310 v1.1 24V Torque-Speed Envelope:
        When accelerating in the same direction as rel_omega above omega_rated (12.57 rad/s),
        back-EMF linearly reduces max torque to 0 at omega_no_load (20.94 rad/s).
        Braking (sign(tau) != sign(rel_omega)) allows full peak torque.
        """
        tau_peak = self.tau_peak_nom * self.torque_scale
        # Positive speed along torque direction
        speed_along = torch.sign(tau_cmd) * rel_omega
        avail_frac = torch.clamp(
            (self.omega_no_load - speed_along) / (self.omega_no_load - self.omega_rated),
            min=0.0,
            max=1.0,
        )
        tau_max = tau_peak * avail_frac
        return torch.clamp(tau_cmd, min=-tau_max, max=tau_max)

    def step_substeps(
        self,
        yaw_des: torch.Tensor,
        pitch_des: torch.Tensor,
        chassis_yaw: torch.Tensor,
        chassis_yaw_vel: torch.Tensor,
        chassis_pitch: torch.Tensor,
        chassis_pitch_vel: torch.Tensor,
        dt_sub: float = 0.001,
        num_substeps: int = 10,
    ) -> None:
        """Advance gimbal 1000 Hz IMU-cascade PID + velocity feedforward + DM4310 actuator physics.

        ``yaw_des`` / ``pitch_des`` may be either [N] (held constant across all substeps,
        legacy interface) or [N, num_substeps] (per-1 ms command sequence from the
        sub-step communication-delay queue).
        """
        seq_mode = yaw_des.dim() == 2
        if seq_mode:
            if yaw_des.shape[1] != num_substeps or pitch_des.shape[1] != num_substeps:
                raise ValueError(
                    f"Expected per-substep commands shaped [N, {num_substeps}], "
                    f"got {tuple(yaw_des.shape)} and {tuple(pitch_des.shape)}"
                )
            yaw_seq_raw = yaw_des
            pitch_seq_raw = pitch_des
            # Step-level feedforward references the newest command of the step.
            yaw_des_step = yaw_seq_raw[:, -1]
            pitch_des_step = pitch_seq_raw[:, -1]
        else:
            if yaw_des.dim() != 1 or pitch_des.dim() != 1:
                raise ValueError(
                    f"Expected yaw_des/pitch_des as [N] or [N, {num_substeps}], "
                    f"got {tuple(yaw_des.shape)} and {tuple(pitch_des.shape)}"
                )
            yaw_des_step = yaw_des
            pitch_des_step = pitch_des
            yaw_seq_raw = yaw_des_step.unsqueeze(1).expand(-1, num_substeps)
            pitch_seq_raw = pitch_des_step.unsqueeze(1).expand(-1, num_substeps)

        # Clamp commanded pitch target to Option A hard limits (MCU safety)
        pitch_des_c = torch.clamp(pitch_des_step, self.pitch_hard_min, self.pitch_hard_max)
        pitch_seq_c = (
            torch.clamp(pitch_seq_raw, self.pitch_hard_min, self.pitch_hard_max)
            if seq_mode else pitch_des_c
        )

        # MCU-side reference velocity feedforward from consecutive target angles (40ms LPF prevents step overshoot!)
        dt_ctrl = dt_sub * float(num_substeps)
        raw_yaw_ff = torch.clamp(wrap_angle(yaw_des_step - self.prev_yaw_des) / dt_ctrl, -6.0, 6.0)
        raw_pitch_ff = torch.clamp((pitch_des_c - self.prev_pitch_des) / dt_ctrl, -3.0, 3.0)
        self.yaw_vel_ff = 0.75 * self.yaw_vel_ff + 0.25 * raw_yaw_ff
        self.pitch_vel_ff = 0.75 * self.pitch_vel_ff + 0.25 * raw_pitch_ff
        # Never push feedforward outward into Option A mechanical stops!
        self.pitch_vel_ff = torch.where(pitch_des_c <= self.pitch_soft_min + 0.02, torch.clamp(self.pitch_vel_ff, min=0.0), self.pitch_vel_ff)
        self.pitch_vel_ff = torch.where(pitch_des_c >= self.pitch_soft_max - 0.02, torch.clamp(self.pitch_vel_ff, max=0.0), self.pitch_vel_ff)
        self.prev_yaw_des = yaw_des_step.clone()
        self.prev_pitch_des = pitch_des_c.clone()

        trace_on = self.enable_trace
        for si in range(num_substeps):
            if seq_mode:
                yaw_des_s = yaw_seq_raw[:, si]
                pitch_des_s = pitch_seq_c[:, si]
            else:
                yaw_des_s = yaw_des_step
                pitch_des_s = pitch_des_c

            # --- 1. MCU 1 kHz Inertial-Frame Cascade PD + Velocity & Gravity Feedforward ---
            yaw_err = wrap_angle(yaw_des_s - self.yaw)
            pitch_err = pitch_des_s - self.pitch

            # Backlash deadband reduces effective positional feedback slightly
            yaw_err_eff = torch.sign(yaw_err) * torch.clamp(yaw_err.abs() - self.backlash_yaw, min=0.0)
            pitch_err_eff = torch.sign(pitch_err) * torch.clamp(pitch_err.abs() - self.backlash_pitch, min=0.0)

            if self._has_yaw_vel_max or self._has_mcu_ff_yaw:
                yaw_v_des = (self.kp_yaw / torch.clamp(self.kd_yaw, min=1e-4)) * yaw_err_eff + (
                    self.mcu_vel_ff_gain_yaw * self.yaw_vel_ff
                )
                if self._has_yaw_vel_max:
                    yaw_v_des = torch.clamp(yaw_v_des, -self.yaw_vel_max, self.yaw_vel_max)
                tau_yaw_cmd = self.kd_yaw * (yaw_v_des - self.yaw_vel)
            else:
                tau_yaw_cmd = self.kp_yaw * yaw_err_eff + self.kd_yaw * (self.yaw_vel_ff - self.yaw_vel)
            # Nominal pitch gravity feedforward cancels known CoM torque (0.6008 * cos(pitch))
            tau_pitch_ff = self.pitch_grav_nom * torch.cos(self.pitch)
            if self._has_pitch_vel_max or self._has_mcu_ff_pitch:
                pitch_v_des = (self.kp_pitch / torch.clamp(self.kd_pitch, min=1e-4)) * pitch_err_eff + (
                    self.mcu_vel_ff_gain_pitch * self.pitch_vel_ff
                )
                if self._has_pitch_vel_max:
                    pitch_v_des = torch.clamp(pitch_v_des, -self.pitch_vel_max, self.pitch_vel_max)
                tau_pitch_cmd = self.kd_pitch * (pitch_v_des - self.pitch_vel) + tau_pitch_ff
            else:
                tau_pitch_cmd = self.kp_pitch * pitch_err_eff + self.kd_pitch * (self.pitch_vel_ff - self.pitch_vel) + tau_pitch_ff

            # --- 2. DM4310 24V Torque-Speed Saturation ---
            rel_yaw_vel = self.yaw_vel - chassis_yaw_vel
            rel_pitch_vel = self.pitch_vel - chassis_pitch_vel

            tau_yaw_act = self._dm4310_torque_limit(tau_yaw_cmd, rel_yaw_vel)
            tau_pitch_act = self._dm4310_torque_limit(tau_pitch_cmd, rel_pitch_vel)

            # --- 3. Physical Friction, Slip-Ring Coupling, & Gravity ---
            # Smooth tanh Coulomb friction avoids chattering at 0 velocity.
            # Optional asymmetric yaw Coulomb friction: magnitude depends on motion direction;
            # absent config uses the legacy symmetric fc_yaw expression verbatim.
            if self._asym_yaw_friction:
                fc_yaw_eff = torch.where(rel_yaw_vel >= 0.0, self.fc_yaw_pos, self.fc_yaw_neg)
                tau_yaw_fric = fc_yaw_eff * torch.tanh(rel_yaw_vel * 15.0) + self.bv_yaw * rel_yaw_vel
            else:
                tau_yaw_fric = self.fc_yaw * torch.tanh(rel_yaw_vel * 15.0) + self.bv_yaw * rel_yaw_vel
            # Extra slip-ring drag proportional to chassis spinning speed relative to gimbal
            tau_slip_ring = self.slip_ring_c * rel_yaw_vel

            tau_pitch_fric = self.fc_pitch * torch.tanh(rel_pitch_vel * 15.0) + self.bv_pitch * rel_pitch_vel
            # Real pitch gravity opposes +elev (+pitch UP): pulls barrel downward (-elev)
            tau_pitch_grav_real = -(self.pitch_grav_nom * torch.cos(self.pitch) + self.grav_bias_pitch)

            # --- 4. Rigid-Body Angular Acceleration ---
            self.yaw_acc = (tau_yaw_act - tau_yaw_fric - tau_slip_ring) / self.J_yaw
            self.pitch_acc = (tau_pitch_act + tau_pitch_grav_real - tau_pitch_fric) / self.J_pitch

            self.yaw_vel = self.yaw_vel + self.yaw_acc * dt_sub
            self.yaw = wrap_angle(self.yaw + self.yaw_vel * dt_sub)

            self.pitch_vel = self.pitch_vel + self.pitch_acc * dt_sub
            self.pitch = self.pitch + self.pitch_vel * dt_sub

            # --- 5. Option A Hard Mechanical Stops (Pitch relative to chassis) ---
            # Relative pitch angle = inertial pitch - chassis pitch tilt
            pitch_rel = self.pitch - chassis_pitch
            hit_lo = pitch_rel < self.pitch_hard_min
            hit_hi = pitch_rel > self.pitch_hard_max
            self.pitch = torch.where(hit_lo, chassis_pitch + self.pitch_hard_min, self.pitch)
            self.pitch = torch.where(hit_hi, chassis_pitch + self.pitch_hard_max, self.pitch)
            self.pitch_vel = torch.where(hit_lo & (self.pitch_vel < chassis_pitch_vel), chassis_pitch_vel, self.pitch_vel)
            self.pitch_vel = torch.where(hit_hi & (self.pitch_vel > chassis_pitch_vel), chassis_pitch_vel, self.pitch_vel)

            self.tau_yaw = tau_yaw_act
            self.tau_pitch = tau_pitch_act

            if trace_on:
                yaw_des_rec = yaw_seq_raw[0, si] if seq_mode else yaw_des_step[0]
                pitch_des_rec = pitch_seq_raw[0, si] if seq_mode else pitch_des_step[0]
                self._trace.append((
                    float(self.yaw[0].item()),
                    float(self.yaw_vel[0].item()),
                    float(tau_yaw_act[0].item()),
                    float(self.pitch[0].item()),
                    float(self.pitch_vel[0].item()),
                    float(yaw_des_rec.item()),
                    float(pitch_des_rec.item()),
                ))

    def get_rotmat_world(self, chassis_roll: torch.Tensor) -> torch.Tensor:
        """Gimbal pitch-link rotation matrix in world Z-up frame: [N, 3, 3]."""
        return euler_yaw_elev_roll_to_rotmat(self.yaw, self.pitch, chassis_roll)

    def get_imu_and_encoders(
        self,
        chassis_yaw: torch.Tensor,
        chassis_pitch: torch.Tensor,
        chassis_roll: torch.Tensor,
        chassis_lin_acc_world: torch.Tensor,
        dt: float | None = None,
    ) -> dict[str, torch.Tensor]:
        """
        Compute realistic C-board (link_1) IMU readings and DM4310 encoder angles.
        Includes lever-arm acceleration (r_imu = [-0.0455, 0, +0.0031] m), noise, bias, and vibration.
        """
        R_wb = self.get_rotmat_world(chassis_roll)  # [N, 3, 3]
        g_body = gravity_in_body(R_wb)  # unit gravity in gimbal frame [N, 3]

        # Angular velocity in gimbal body frame:
        # World omega = [0, 0, yaw_vel] + Rz(yaw) @ [0, -pitch_vel, 0] (since +elev = -Ry)
        # Expressed in gimbal body frame:
        cp, sp = torch.cos(self.pitch), torch.sin(self.pitch)
        omega_x = self.yaw_vel * sp
        omega_y = -self.pitch_vel
        omega_z = self.yaw_vel * cp
        omega_body = torch.stack([omega_x, omega_y, omega_z], dim=-1)  # [N, 3]

        alpha_body = torch.stack([
            self.yaw_acc * sp,
            -self.pitch_acc,
            self.yaw_acc * cp,
        ], dim=-1)

        # Lever-arm acceleration at C-board IMU in body frame: alpha x r + omega x (omega x r)
        r_imu = self.r_imu_pitch.unsqueeze(0).expand(self.N, 3)
        a_tang = torch.cross(alpha_body, r_imu, dim=-1)
        a_cent = torch.cross(omega_body, torch.cross(omega_body, r_imu, dim=-1), dim=-1)

        # Specific force in body frame: R_wb^T @ (a_chassis_world - g_world) + a_lever
        # Note: g_world = [0, 0, -9.81], so -g_world = [0, 0, +9.81]
        a_world_sf = chassis_lin_acc_world.clone()
        a_world_sf[:, 2] = a_world_sf[:, 2] + 9.81
        a_body_true = torch.bmm(R_wb.transpose(1, 2), a_world_sf.unsqueeze(-1)).squeeze(-1) + a_tang + a_cent

        # Add IMU noise + bias + friction wheel vibration
        gyro_meas = omega_body + self.gyro_bias + torch.randn_like(omega_body) * self.gyro_noise_std.unsqueeze(-1)
        accel_meas = a_body_true + self.accel_bias + torch.randn_like(a_body_true) * self.accel_noise_std.unsqueeze(-1)

        # Optional Real2Sim 15 Hz first-order LPF on calibrated noisy accel_sf_body,
        # matching REAL/src/comms/comms_manager.cpp (alpha = 1 - exp(-dt / tau)).
        # g_body is gravity-only and intentionally left completely untouched.
        if self.accel_lpf_hz > 0.0:
            dt_eff = self.imu_dt if dt is None else float(dt)
            tau = 1.0 / (2.0 * math.pi * self.accel_lpf_hz)
            alpha = 1.0 - math.exp(-dt_eff / tau)
            first = (~self.accel_lpf_has).unsqueeze(-1)
            prev_state = torch.where(first, accel_meas, self.accel_lpf_state)
            self.accel_lpf_state = torch.where(
                first, accel_meas, prev_state + alpha * (accel_meas - prev_state)
            )
            self.accel_lpf_has = torch.ones_like(self.accel_lpf_has)
            accel_meas = self.accel_lpf_state

        # DM4310 relative encoders (gimbal relative to chassis)
        yaw_enc = wrap_angle(self.yaw - chassis_yaw) + torch.randn(self.N, device=self.device) * self.enc_noise_std
        pitch_enc = (self.pitch - chassis_pitch) + torch.randn(self.N, device=self.device) * self.enc_noise_std

        return {
            "R_wb": R_wb,
            "g_body": g_body,
            "gyro": gyro_meas,
            "accel": accel_meas,
            "yaw_enc": yaw_enc,
            "pitch_enc": pitch_enc,
            "omega_body_true": omega_body,
        }
