"""
Generate Clean Z-Up MuJoCo MJCF Model from Verified URDF Parameters (robot_config.yaml).

Fixes all SolidWorks URDF export issues:
  - Standard Z-Up world convention (+X forward, +Y left, +Z up)
  - Yaw joint: continuous unlimited rotation around +Z (DM4310 7 N*m actuator)
  - Pitch joint: revolute around -Y (+q = UP elevation), Option A limits [-10.0, +45.0] deg
  - Rigidly mounted C-board IMU site, Hikrobot CS016 camera site, and SM01 muzzle exit site
  - Exact URDF aggregated masses, CoMs, and inertia tensors
"""
from __future__ import annotations
from pathlib import Path
import math
import yaml


def build_clean_mjcf(robot_cfg_path: str, out_xml_path: str) -> str:
    with open(robot_cfg_path, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    jy = cfg["joints"]["yaw"]
    jp = cfg["joints"]["pitch"]
    lim = jp["limits_std_elev_deg"]
    frames = cfg["frames_in_pitch_link"]

    h_yaw = float(jy["origin_height_above_ground_m"])       # 0.0947
    h_pitch = float(jp["origin_height_above_ground_m"])     # 0.2876
    dz_yp = h_pitch - h_yaw                                 # 0.1929

    # Yaw-only link mass/inertia (subtract pitch assembly from total yaw+pitch)
    m_pitch = float(jp["total_mass_kg"])                    # 1.3575
    m_yaw_only = max(float(jy["total_mass_kg"]) - m_pitch, 1.0)
    j_pitch = float(jp["inertia_yy_kgm2"])                  # 0.015606
    j_yaw_only = max(float(jy["inertia_zz_kgm2"]) - j_pitch, 0.02)

    com_p = jp["com_in_pitch_frame_m"]                      # [0.0451, 0.0262, 0.0074]
    # Center laterally on barrel/yaw axis (y_barrel = 0.0350)
    com_p_x = float(com_p[0])
    com_p_y = float(com_p[1]) - 0.0350
    com_p_z = float(com_p[2])

    imu_p = frames["imu"]["position_m"]
    imu_xyz = f"{imu_p[0]:.4f} {imu_p[1] - 0.0350:.4f} {imu_p[2]:.4f}"

    cam_p = frames["camera"]["optical_center_approx_m"]
    cam_xyz = f"{cam_p[0]:.4f} {cam_p[1] - 0.0350:.4f} {cam_p[2]:.4f}"

    muz_p = frames["muzzle"]["exit_position_m"]
    muz_xyz = f"{muz_p[0]:.4f} {muz_p[1] - 0.0350:.4f} {muz_p[2]:.4f}"

    p_min_rad = math.radians(float(lim["hard_min_deg"]))    # -10.0 deg
    p_max_rad = math.radians(float(lim["hard_max_deg"]))    # +45.0 deg
    tau_peak = float(cfg["actuator_dm4310"]["peak_torque_nm"])

    xml = f"""<mujoco model="rm_infantry_gimbal_sim2sim">
  <compiler angle="radian" coordinate="local" inertiafromgeom="false" balanceinertia="true"/>
  <option timestep="0.001" gravity="0 0 -9.81" integrator="implicitfast"/>

  <worldbody>
    <light pos="0 0 6" dir="0 0 -1"/>
    <geom name="ground" type="plane" size="20 20 0.1" rgba="0.85 0.85 0.85 1" contype="0" conaffinity="0"/>

    <!-- Ego chassis driven kinematically via slide/hinge joints for exact omni-wheel + spin trajectories -->
    <body name="ego_chassis" pos="0 0 0">
      <joint name="ego_x" type="slide" axis="1 0 0" damping="0"/>
      <joint name="ego_y" type="slide" axis="0 1 0" damping="0"/>
      <joint name="ego_z" type="slide" axis="0 0 1" damping="0"/>
      <joint name="ego_yaw" type="hinge" axis="0 0 1" damping="0"/>
      <inertial pos="0 0 0.08" mass="10.97" diaginertia="0.22 0.22 0.34"/>
      <geom name="chassis_box" type="box" size="0.24 0.24 0.07" pos="0 0 0.08" rgba="0.25 0.28 0.32 0.8" contype="0" conaffinity="0"/>
      <!-- Orange Referee Main Controller visual marker on chassis corner -->
      <geom name="main_ctrl_dome" type="sphere" size="0.045" pos="0.187 0.188 0.19" rgba="1.0 0.45 0.0 0.9" contype="0" conaffinity="0"/>

      <!-- Gimbal Yaw Assembly (unlimited continuous rotation around +Z) -->
      <body name="yaw_link" pos="0 0 {h_yaw:.4f}">
        <joint name="yaw_joint" type="hinge" axis="0 0 1" limited="false" damping="0.03" frictionloss="0.10"/>
        <inertial pos="0 0 0.09" mass="{m_yaw_only:.4f}" diaginertia="0.069970 0.038254 {j_yaw_only:.6f}"/>
        <geom name="yaw_turret" type="cylinder" size="0.10 0.08" pos="0 0 0.09" rgba="0.2 0.4 0.7 0.85" contype="0" conaffinity="0"/>

        <!-- Gimbal Pitch Assembly (Option A: [-10.0, +45.0] deg, +angle = UP via axis="0 -1 0") -->
        <body name="pitch_link" pos="0 0 {dz_yp:.4f}">
          <joint name="pitch_joint" type="hinge" axis="0 -1 0" limited="true" range="{p_min_rad:.6f} {p_max_rad:.6f}" damping="0.015" frictionloss="0.05"/>
          <inertial pos="{com_p_x:.4f} {com_p_y:.4f} {com_p_z:.4f}" mass="{m_pitch:.4f}" diaginertia="0.005 {j_pitch:.6f} 0.012"/>
          <geom name="barrel" type="capsule" fromto="-0.05 0 0 0.236 0 0" size="0.012" rgba="0.85 0.2 0.2 1" contype="0" conaffinity="0"/>
          <geom name="cam_box" type="box" size="0.03 0.015 0.015" pos="{cam_xyz}" rgba="0.1 0.8 0.2 1" contype="0" conaffinity="0"/>
          <geom name="imu_box" type="box" size="0.02 0.025 0.006" pos="{imu_xyz}" rgba="0.9 0.85 0.1 1" contype="0" conaffinity="0"/>

          <!-- Exact URDF sensor & muzzle sites -->
          <site name="imu_site" pos="{imu_xyz}" size="0.005"/>
          <site name="camera_site" pos="{cam_xyz}" size="0.005"/>
          <site name="muzzle_site" pos="{muz_xyz}" size="0.005"/>
        </body>
      </body>
    </body>
  </worldbody>

  <actuator>
    <!-- Stiff kinematic-tracking actuators on ego_chassis so it supports gravity (IMU accel reads exact +9.81!) & resists turret recoil -->
    <position name="drive_x" joint="ego_x" kp="20000" kv="800"/>
    <position name="drive_y" joint="ego_y" kp="20000" kv="800"/>
    <position name="drive_z" joint="ego_z" kp="20000" kv="800"/>
    <position name="drive_yaw" joint="ego_yaw" kp="4000" kv="120"/>
    <!-- DM4310 v1.1 Peak Torque = 7.0 N*m (torque-speed envelope enforced in controller loop) -->
    <motor name="dm4310_yaw" joint="yaw_joint" gear="1" ctrllimited="true" ctrlrange="-{tau_peak:.2f} {tau_peak:.2f}"/>
    <motor name="dm4310_pitch" joint="pitch_joint" gear="1" ctrllimited="true" ctrlrange="-{tau_peak:.2f} {tau_peak:.2f}"/>
  </actuator>

  <sensor>
    <gyro name="imu_gyro" site="imu_site"/>
    <accelerometer name="imu_accel" site="imu_site"/>
    <framequat name="imu_quat" objtype="site" objname="imu_site"/>
    <jointpos name="enc_yaw" joint="yaw_joint"/>
    <jointpos name="enc_pitch" joint="pitch_joint"/>
  </sensor>
</mujoco>
"""
    Path(out_xml_path).parent.mkdir(parents=True, exist_ok=True)
    with open(out_xml_path, "w", encoding="utf-8") as f:
        f.write(xml)
    return out_xml_path


if __name__ == "__main__":
    p = build_clean_mjcf("configs/robot_config.yaml", "verify/rm_gimbal_clean.xml")
    print(f"Generated clean MuJoCo MJCF: {p}")
