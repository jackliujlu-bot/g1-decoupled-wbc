"""Independent CPU MuJoCo Sim2Sim Evaluation for GR00T Decoupled WBC (Unitree G1 29-DoF).

Strictly follows humanoid-locomotion-eval Gate S & Gate V criteria:
- Zero-shot ONNX evaluation via onnxruntime in standalone MuJoCo (g1_gear_wbc.xml)
- Full velocity suite, dynamic accel/stop, decoupled height/RPY/upper-body arms,
  push recovery, low friction (mu=0.3), and 6-deg slope
- Per-joint torque saturation, continuous saturation window, self-collision, joint limits
- Multi-view (side + oblique 45-deg) video rendering & keyframe contact sheet
"""

from __future__ import annotations

import argparse
import collections
import json
import math
import time
from pathlib import Path
from typing import Callable

import imageio.v2 as imageio
import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw

# Exact G1 29-DoF joint order & GR00T g1_gear_wbc.yaml parameters
JOINT_NAMES_29 = [
    "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
    "left_knee_joint", "left_ankle_pitch_joint", "left_ankle_roll_joint",
    "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
    "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
    "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
    "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
    "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
    "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
    "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
]

DEFAULT_ANGLES_15 = np.array([
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0, 0.0,
], dtype=np.float32)

DEFAULT_ANGLES_29 = np.concatenate([DEFAULT_ANGLES_15, np.zeros(14, dtype=np.float32)])

KPS_29 = np.array([
    150, 150, 150, 200, 40, 40,
    150, 150, 150, 200, 40, 40,
    250, 250, 250,
    100, 100, 40, 40, 20, 20, 20,
    100, 100, 40, 40, 20, 20, 20,
], dtype=np.float32)

KDS_29 = np.array([
    2.0, 2.0, 2.0, 4.0, 2.0, 2.0,
    2.0, 2.0, 2.0, 4.0, 2.0, 2.0,
    5.0, 5.0, 5.0,
    5.0, 5.0, 2.0, 2.0, 2.0, 2.0, 2.0,
    5.0, 5.0, 2.0, 2.0, 2.0, 2.0, 2.0,
], dtype=np.float32)

TORQUE_LIMITS_29 = np.array([
    88, 139, 88, 139, 50, 50,
    88, 139, 88, 139, 50, 50,
    88, 50, 50,
    25, 25, 25, 25, 25, 5, 5,
    25, 25, 25, 25, 25, 5, 5,
], dtype=np.float32)

CMD_SCALE = np.array([2.0, 2.0, 0.5], dtype=np.float32)
ACTION_SCALE = 0.25
SIM_DT = 0.002  # 500 Hz explicit PD substeps (matches humanoid-locomotion-eval Gate 0)
DECIMATION = 10
CTRL_DT = SIM_DT * DECIMATION  # 0.02s (50 Hz)

# Reflected rotor inertia (armature) matching Unitree G1 actuators in g1_wbc_robot.py
ARMATURE_5020 = 0.003609725
ARMATURE_7520_14 = 0.010177520
ARMATURE_7520_22 = 0.025101925
ARMATURE_4010 = 0.004250000


def quat_rotate_inverse(q: np.ndarray, v: np.ndarray) -> np.ndarray:
    w, x, y, z = q
    q_conj = np.array([w, -x, -y, -z], dtype=np.float64)
    return np.array([
        v[0] * (q_conj[0] ** 2 + q_conj[1] ** 2 - q_conj[2] ** 2 - q_conj[3] ** 2)
        + v[1] * 2 * (q_conj[1] * q_conj[2] - q_conj[0] * q_conj[3])
        + v[2] * 2 * (q_conj[1] * q_conj[3] + q_conj[0] * q_conj[2]),
        v[0] * 2 * (q_conj[1] * q_conj[2] + q_conj[0] * q_conj[3])
        + v[1] * (q_conj[0] ** 2 - q_conj[1] ** 2 + q_conj[2] ** 2 - q_conj[3] ** 2)
        + v[2] * 2 * (q_conj[2] * q_conj[3] - q_conj[0] * q_conj[1]),
        v[0] * 2 * (q_conj[1] * q_conj[3] - q_conj[0] * q_conj[2])
        + v[1] * 2 * (q_conj[2] * q_conj[3] + q_conj[0] * q_conj[1])
        + v[2] * (q_conj[0] ** 2 - q_conj[1] ** 2 - q_conj[2] ** 2 + q_conj[3] ** 2),
    ], dtype=np.float64)


def quat_to_rpy(q: np.ndarray) -> tuple[float, float, float]:
    w, x, y, z = q
    roll = math.atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y))
    pitch = math.asin(max(-1.0, min(1.0, 2 * (w * y - z * x))))
    yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))
    return roll, pitch, yaw


def load_scene_model(
    robot_xml: Path,
    friction: float = 0.8,
    slope_deg: float = 0.0,
    torso_extra_mass_kg: float = 0.0,
) -> mujoco.MjModel:
    """Load g1_gear_wbc.xml and attach a ground plane (flat or tilted) + lighting."""
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    spec.option.timestep = SIM_DT

    # Add checkered floor texture & material
    tex = spec.add_texture()
    tex.name = "groundplane_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.22, 0.26, 0.32]
    tex.rgb2 = [0.30, 0.35, 0.42]
    tex.width = 512
    tex.height = 512

    mat = spec.add_material()
    mat.name = "groundplane_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "groundplane_tex"
    mat.texrepeat = [15.0, 15.0]
    mat.reflectance = 0.1

    # Update existing floor geom or add one if absent
    floor = None
    for g in spec.worldbody.geoms:
        if g.name == "floor" or g.type == mujoco.mjtGeom.mjGEOM_PLANE:
            floor = g
            break
    if floor is None:
        floor = spec.worldbody.add_geom()
        floor.name = "floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [50.0, 50.0, 0.05]
    floor.material = "groundplane_mat"
    floor.friction = [friction, 0.005, 0.0001]
    if abs(slope_deg) > 1e-6:
        rad = math.radians(slope_deg)
        floor.quat = [math.cos(-rad / 2.0), 0.0, math.sin(-rad / 2.0), 0.0]

    # Set exact motor reflected inertia (armature) matching training actuators
    for j in spec.joints:
        if "hip_pitch" in j.name or "hip_yaw" in j.name or "waist_yaw" in j.name:
            j.armature = ARMATURE_7520_14
        elif "hip_roll" in j.name or "knee" in j.name:
            j.armature = ARMATURE_7520_22
        elif "ankle" in j.name or "waist_roll" in j.name or "waist_pitch" in j.name:
            j.armature = ARMATURE_5020 * 2.0
        elif "wrist_pitch" in j.name or "wrist_yaw" in j.name:
            j.armature = ARMATURE_4010
        elif j.name in JOINT_NAMES_29:
            j.armature = ARMATURE_5020

    # Ensure 29 joint torque actuators exist (mjlab's g1.xml defines joints without XML actuators)
    existing_act = {a.name for a in spec.actuators}
    for jname, tlim in zip(JOINT_NAMES_29, TORQUE_LIMITS_29):
        if jname not in existing_act:
            act = spec.add_actuator()
            act.name = jname
            act.target = jname
            act.trntype = mujoco.mjtTrn.mjTRN_JOINT
            act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
            act.ctrllimited = True
            act.ctrlrange = [-float(tlim), float(tlim)]

    # Optional extra payload on torso_link for Sim2Real Gate
    if abs(torso_extra_mass_kg) > 1e-6:
        for b in spec.bodies:
            if b.name == "torso_link":
                b.mass = float(b.mass) + float(torso_extra_mass_kg)
                break

    # Add light for clean rendering
    light = spec.worldbody.add_light()
    light.pos = [0.0, 0.0, 4.0]
    light.dir = [0.0, 0.0, -1.0]

    model = spec.compile()
    return model


def build_obs_frame(
    data: mujoco.MjData,
    qpos_idx: np.ndarray,
    qvel_idx: np.ndarray,
    loco_cmd: np.ndarray,
    height_cmd: float,
    rpy_cmd: np.ndarray,
    last_action: np.ndarray,
) -> np.ndarray:
    """Exact 86-dim single-frame observation matching G1GearWbcPolicy."""
    quat = data.qpos[3:7]
    omega_b = data.qvel[3:6]  # MuJoCo freejoint qvel[3:6] is already in body (pelvis) frame!
    grav_b = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))

    qj = data.qpos[qpos_idx] - DEFAULT_ANGLES_29
    dqj = data.qvel[qvel_idx]

    obs = np.zeros(86, dtype=np.float32)
    obs[0:3] = loco_cmd * CMD_SCALE
    obs[3] = height_cmd
    obs[4:7] = rpy_cmd
    obs[7:10] = omega_b * 0.5
    obs[10:13] = grav_b
    obs[13:42] = qj * 1.0
    obs[42:71] = dqj * 0.05
    obs[71:86] = last_action
    return obs


def run_scenario(
    name: str,
    sess: ort.InferenceSession,
    robot_xml: Path,
    duration_s: float,
    cmd_fn: Callable[[float], tuple[np.ndarray, float, np.ndarray, np.ndarray]],
    friction: float = 0.8,
    slope_deg: float = 0.0,
    pushes: list[tuple[float, np.ndarray]] | None = None,
    record_video: Path | None = None,
    keyframe_times: list[float] | None = None,
    ctrl_delay_steps: int = 0,
    kp_scale: float = 1.0,
    kd_scale: float = 1.0,
    torque_scale: float = 1.0,
    joint_bias_rad: float = 0.0,
    imu_noise: bool = False,
    torso_extra_mass_kg: float = 0.0,
) -> tuple[dict, list[tuple[str, np.ndarray]]]:
    """Run one MuJoCo evaluation scenario and collect quantitative + visual telemetry."""
    model = load_scene_model(
        robot_xml,
        friction=friction,
        slope_deg=slope_deg,
        torso_extra_mass_kg=torso_extra_mass_kg,
    )
    data = mujoco.MjData(model)
    rng = np.random.default_rng(2026)
    bias_vec = rng.uniform(-joint_bias_rad, joint_bias_rad, size=29).astype(np.float32) if joint_bias_rad > 0 else np.zeros(29, dtype=np.float32)
    eff_kps = KPS_29 * kp_scale
    eff_kds = KDS_29 * kd_scale
    eff_tlim = TORQUE_LIMITS_29 * torque_scale
    action_queue: collections.deque[np.ndarray] = collections.deque(
        [np.zeros(15, dtype=np.float32) for _ in range(ctrl_delay_steps + 1)],
        maxlen=ctrl_delay_steps + 1,
    )

    # Resolve exact joint qpos/qvel/actuator indices matching JOINT_NAMES_29
    qpos_idx = np.array([model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES_29])
    qvel_idx = np.array([model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j)] for j in JOINT_NAMES_29])
    act_idx = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_ACTUATOR, j) for j in JOINT_NAMES_29])
    jnt_ids = np.array([mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, j) for j in JOINT_NAMES_29])
    jnt_limits = model.jnt_range[jnt_ids]  # (29, 2)

    floor_geom_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    l_foot_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "left_ankle_roll_link")
    r_foot_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "right_ankle_roll_link")
    torso_body = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "torso_link")

    # Initialize robot standing pose
    data.qpos[0:3] = [0.0, 0.0, 0.79]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qpos_idx] = DEFAULT_ANGLES_29
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name

    action = np.zeros(15, dtype=np.float32)
    target_q = DEFAULT_ANGLES_29.copy()
    obs_hist: collections.deque[np.ndarray] = collections.deque(
        [np.zeros(86, dtype=np.float32) for _ in range(6)], maxlen=6
    )

    renderer = None
    writer = None
    if record_video is not None or keyframe_times:
        renderer = mujoco.Renderer(model, height=480, width=640)
    if record_video is not None:
        record_video.parent.mkdir(parents=True, exist_ok=True)
        writer = imageio.get_writer(str(record_video), fps=25)

    cam_side = mujoco.MjvCamera()
    cam_side.distance = 2.6
    cam_side.elevation = -12.0
    cam_side.azimuth = 90.0

    cam_oblique = mujoco.MjvCamera()
    cam_oblique.distance = 2.6
    cam_oblique.elevation = -18.0
    cam_oblique.azimuth = 135.0

    n_ctrl_steps = int(round(duration_s / CTRL_DT))
    pushes = pushes or []
    push_done = [False] * len(pushes)

    # Telemetry arrays
    vel_cmds, vel_acts = [], []
    yaw_cmds, yaw_acts = [], []
    h_cmds, h_acts = [], []
    rpy_list = []
    pos_xy_list = []
    foot_contacts = []  # (T, 2)
    sat_counts = np.zeros(29, dtype=np.int64)
    sat_cur_run = np.zeros(29, dtype=np.int64)
    sat_max_run = np.zeros(29, dtype=np.int64)
    limit_hits = np.zeros(29, dtype=np.int64)
    self_coll_steps = 0
    total_substeps = 0
    fell = False
    fall_time = None
    keyframes: list[tuple[str, np.ndarray]] = []
    kf_targets = sorted(keyframe_times or [])
    kf_idx = 0

    for step in range(n_ctrl_steps):
        t = step * CTRL_DT
        loco_cmd, height_cmd, rpy_cmd, arm_target = cmd_fn(t)

        # Apply scheduled push perturbations
        for pi, (pt, dv) in enumerate(pushes):
            if not push_done[pi] and t >= pt:
                data.qvel[0:3] += dv
                push_done[pi] = True

        # Build 516-dim history obs (oldest -> newest)
        single_obs = build_obs_frame(data, qpos_idx, qvel_idx, loco_cmd, height_cmd, rpy_cmd, action)
        if joint_bias_rad > 0.0:
            single_obs[13:42] += bias_vec
        if imu_noise:
            single_obs[7:10] += rng.uniform(-0.1, 0.1, size=3).astype(np.float32)
            single_obs[10:13] += rng.uniform(-0.03, 0.03, size=3).astype(np.float32)
        if step == 0:
            # Fill history with initial observation (same as CircularBuffer on reset)
            for _ in range(6):
                obs_hist.append(single_obs)
        else:
            obs_hist.append(single_obs)

        obs_516 = np.concatenate(list(obs_hist), axis=0)[None, :].astype(np.float32)
        action = sess.run([out_name], {in_name: obs_516})[0].squeeze().astype(np.float32)
        action_queue.append(action.copy())
        applied_action = action_queue[0]
        target_q[:15] = applied_action * ACTION_SCALE + DEFAULT_ANGLES_15
        target_q[15:] = arm_target

        # 10 physics substeps @ 500 Hz with explicit PD + torque clipping
        l_contact, r_contact = False, False
        step_self_coll = False
        for _ in range(DECIMATION):
            q_cur = data.qpos[qpos_idx]
            dq_cur = data.qvel[qvel_idx]
            tau = (target_q - q_cur) * eff_kps - dq_cur * eff_kds
            tau = np.clip(tau, -eff_tlim, eff_tlim)
            data.ctrl[act_idx] = tau
            mujoco.mj_step(model, data)
            total_substeps += 1

            # Per-joint torque saturation (>= 0.95 * peak)
            is_sat = np.abs(tau) >= 0.95 * eff_tlim
            sat_counts += is_sat.astype(np.int64)
            sat_cur_run = np.where(is_sat, sat_cur_run + 1, 0)
            sat_max_run = np.maximum(sat_max_run, sat_cur_run)

            # Joint hard limit check (within 1% of range)
            q_after = data.qpos[qpos_idx]
            at_lim = (q_after <= jnt_limits[:, 0] + 0.01) | (q_after >= jnt_limits[:, 1] - 0.01)
            limit_hits += at_lim.astype(np.int64)

            # Contact inspection (feet + self-collision)
            for ci in range(data.ncon):
                c = data.contact[ci]
                g1, g2 = c.geom1, c.geom2
                if g1 == floor_geom_id or g2 == floor_geom_id:
                    other = g2 if g1 == floor_geom_id else g1
                    b = model.geom_bodyid[other]
                    if b == l_foot_body:
                        l_contact = True
                    elif b == r_foot_body:
                        r_contact = True
                else:
                    # Non-floor contact -> self collision
                    b1, b2 = model.geom_bodyid[g1], model.geom_bodyid[g2]
                    if b1 != b2 and model.body_parentid[b1] != b2 and model.body_parentid[b2] != b1:
                        step_self_coll = True

        if step_self_coll:
            self_coll_steps += 1
        foot_contacts.append((l_contact, r_contact))

        # Record kinematics
        quat = data.qpos[3:7]
        lin_vel_b = quat_rotate_inverse(quat, data.qvel[0:3])
        ang_vel_b = data.qvel[3:6]
        roll, pitch, _ = quat_to_rpy(data.xquat[torso_body])
        pelvis_h = float(data.qpos[2])

        vel_cmds.append(loco_cmd[:2].copy())
        vel_acts.append(lin_vel_b[:2].copy())
        yaw_cmds.append(float(loco_cmd[2]))
        yaw_acts.append(float(ang_vel_b[2]))
        h_cmds.append(float(height_cmd))
        h_acts.append(pelvis_h)
        rpy_list.append((roll, pitch))
        pos_xy_list.append(data.qpos[0:2].copy())

        # Render video (25 fps = every 2 ctrl steps) or keyframe
        need_frame = (writer is not None and step % 2 == 0) or (
            kf_idx < len(kf_targets) and t >= kf_targets[kf_idx]
        )
        if need_frame and renderer is not None:
            lookat = [float(data.qpos[0]), float(data.qpos[1]), 0.72]
            cam_side.lookat[:] = lookat
            cam_oblique.lookat[:] = lookat
            renderer.update_scene(data, camera=cam_side)
            img_side = renderer.render().copy()
            renderer.update_scene(data, camera=cam_oblique)
            img_oblique = renderer.render().copy()
            combined = np.concatenate([img_side, img_oblique], axis=1)
            if writer is not None and step % 2 == 0:
                writer.append_data(combined)
            if kf_idx < len(kf_targets) and t >= kf_targets[kf_idx]:
                keyframes.append((f"{name} t={t:.1f}s", combined))
                kf_idx += 1

        # Fall check
        pelvis_grav_z = quat_rotate_inverse(quat, np.array([0.0, 0.0, -1.0]))[2]
        if pelvis_h < 0.34 or pelvis_grav_z > -0.5:
            fell = True
            fall_time = t
            break

    if writer is not None:
        writer.close()
    if renderer is not None:
        renderer.close()

    # Compute steady-state metrics (skip first 1.0s transient)
    skip = min(int(1.0 / CTRL_DT), max(0, len(vel_acts) - 10))
    vc = np.array(vel_cmds[skip:])
    va = np.array(vel_acts[skip:])
    yc = np.array(yaw_cmds[skip:])
    ya = np.array(yaw_acts[skip:])
    hc = np.array(h_cmds[skip:])
    ha = np.array(h_acts[skip:])
    rp = np.array(rpy_list[skip:])
    xy = np.array(pos_xy_list[skip:])
    fc = np.array(foot_contacts[skip:], dtype=np.float32)

    lin_rmse = float(np.sqrt(np.mean(np.sum((vc - va) ** 2, axis=-1)))) if len(va) else 999.0
    yaw_rmse = float(np.sqrt(np.mean((yc - ya) ** 2))) if len(ya) else 999.0
    height_mae = float(np.mean(np.abs(hc - ha))) if len(ha) else 999.0
    roll_rms_deg = float(np.degrees(np.sqrt(np.mean(rp[:, 0] ** 2)))) if len(rp) else 999.0
    pitch_rms_deg = float(np.degrees(np.sqrt(np.mean(rp[:, 1] ** 2)))) if len(rp) else 999.0
    drift_m = float(np.linalg.norm(xy[-1] - xy[0])) if len(xy) > 1 else 0.0

    # Step frequency & symmetry from foot contact rising edges
    l_steps = int(np.sum((fc[1:, 0] > 0.5) & (fc[:-1, 0] < 0.5))) if len(fc) > 2 else 0
    r_steps = int(np.sum((fc[1:, 1] > 0.5) & (fc[:-1, 1] < 0.5))) if len(fc) > 2 else 0
    ss_dur = max(1e-3, len(fc) * CTRL_DT)
    step_freq = (l_steps + r_steps) / ss_dur
    l_stance = float(np.mean(fc[:, 0])) if len(fc) else 0.0
    r_stance = float(np.mean(fc[:, 1])) if len(fc) else 0.0
    sym_diff_pct = abs(l_stance - r_stance) / max(1e-3, 0.5 * (l_stance + r_stance)) * 100.0

    sat_rates = sat_counts / max(1, total_substeps) * 100.0
    sat_max_s = sat_max_run * SIM_DT
    lower15_max_sat_idx = int(np.argmax(sat_rates[:15]))
    all29_max_sat_idx = int(np.argmax(sat_rates))

    metrics = {
        "scenario": name,
        "survived": not fell,
        "fall_time_s": fall_time,
        "duration_s": round(len(vel_acts) * CTRL_DT, 2),
        "lin_vel_rmse_mps": round(lin_rmse, 4),
        "yaw_vel_rmse_rps": round(yaw_rmse, 4),
        "height_mae_m": round(height_mae, 4),
        "roll_rms_deg": round(roll_rms_deg, 2),
        "pitch_rms_deg": round(pitch_rms_deg, 2),
        "xy_drift_m": round(drift_m, 4),
        "step_freq_hz": round(step_freq, 2),
        "stance_sym_diff_pct": round(sym_diff_pct, 2),
        "lower15_max_sat_pct": round(float(sat_rates[lower15_max_sat_idx]), 3),
        "lower15_max_sat_joint": JOINT_NAMES_29[lower15_max_sat_idx],
        "lower15_max_sat_window_s": round(float(np.max(sat_max_s[:15])), 3),
        "all29_max_sat_pct": round(float(sat_rates[all29_max_sat_idx]), 3),
        "all29_max_sat_joint": JOINT_NAMES_29[all29_max_sat_idx],
        "self_collision_steps": int(self_coll_steps),
        "max_limit_hit_pct": round(float(np.max(limit_hits) / max(1, total_substeps) * 100.0), 3),
    }
    return metrics, keyframes


def make_contact_sheet(keyframes: list[tuple[str, np.ndarray]], out_path: Path, cols: int = 2) -> None:
    if not keyframes:
        return
    tile_w, tile_h = 640, 240  # each combined frame is 1280x480 -> scale 0.5x
    rows = math.ceil(len(keyframes) / cols)
    canvas = Image.new("RGB", (cols * tile_w, rows * tile_h), (18, 18, 22))
    draw = ImageDraw.Draw(canvas)
    for idx, (label, frame) in enumerate(keyframes):
        r, c = divmod(idx, cols)
        im = Image.fromarray(frame).resize((tile_w, tile_h), Image.Resampling.BILINEAR)
        canvas.paste(im, (c * tile_w, r * tile_h))
        draw.rectangle([c * tile_w + 4, r * tile_h + 4, c * tile_w + 260, r * tile_h + 26], fill=(0, 0, 0))
        draw.text((c * tile_w + 10, r * tile_h + 8), label, fill=(255, 255, 120))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Independent MuJoCo Sim2Sim Evaluation for G1 Decoupled WBC")
    parser.add_argument("--onnx", type=str, required=True, help="Path to exported ONNX policy")
    parser.add_argument("--xml", type=str, default="assets/g1/g1_gear_wbc.xml")
    parser.add_argument("--out_dir", type=str, default="eval_outputs")
    args = parser.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    robot_xml = Path(args.xml)

    sess = ort.InferenceSession(args.onnx, providers=["CPUExecutionProvider"])
    zero_arm = np.zeros(14, dtype=np.float32)
    zero_rpy = np.zeros(3, dtype=np.float32)

    def waving_arms(t: float) -> np.ndarray:
        """Large asymmetric decoupled upper-body manipulation motion."""
        a = np.zeros(14, dtype=np.float32)
        a[0] = -0.6 + 0.5 * math.sin(1.2 * t)   # L shoulder pitch
        a[1] = 0.4 + 0.3 * math.cos(0.9 * t)    # L shoulder roll
        a[3] = 0.8 + 0.4 * math.sin(1.5 * t)    # L elbow
        a[7] = -0.5 + 0.6 * math.cos(1.1 * t)   # R shoulder pitch
        a[8] = -0.4 - 0.3 * math.sin(0.8 * t)   # R shoulder roll
        a[10] = 0.7 + 0.4 * math.cos(1.3 * t)   # R elbow
        return a

    scenarios = [
        ("01_stand_10s", 10.0, lambda t: (np.array([0.0, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), 0.8, 0.0, None, [2.0, 8.0]),
        ("02_walk_0.6", 8.0, lambda t: (np.array([0.6, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), 0.8, 0.0, None, [3.0, 6.0]),
        ("03_walk_1.0", 8.0, lambda t: (np.array([1.0, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), 0.8, 0.0, None, [3.0, 6.0]),
        ("04_backward_-0.5", 6.0, lambda t: (np.array([-0.5, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), 0.8, 0.0, None, None),
        ("05_strafe_0.4", 6.0, lambda t: (np.array([0.0, 0.4, 0.0]), 0.74, zero_rpy, zero_arm), 0.8, 0.0, None, None),
        ("06_turn_0.8", 6.0, lambda t: (np.array([0.0, 0.0, 0.8]), 0.74, zero_rpy, zero_arm), 0.8, 0.0, None, None),
        ("07_dynamic_stop", 10.0, lambda t: (
            np.array([0.0, 0.0, 0.0]) if t < 2.0 else (
                np.array([0.9, 0.0, 0.0]) if t < 5.0 else (
                    np.array([0.5, 0.0, 0.6]) if t < 7.0 else np.array([0.0, 0.0, 0.0])
                )
            ), 0.74, zero_rpy, zero_arm
        ), 0.8, 0.0, None, [4.0, 9.0]),
        ("08_decoupled_squat_arms", 10.0, lambda t: (
            np.array([0.0, 0.0, 0.0]),
            0.74 - 0.16 * max(0.0, math.sin(math.pi * (t - 1.0) / 8.0)) if 1.0 <= t <= 9.0 else 0.74,
            np.array([0.0, 0.18 * math.sin(0.8 * t), 0.25 * math.cos(0.7 * t)], dtype=np.float32),
            waving_arms(t),
        ), 0.8, 0.0, None, [3.0, 5.0, 7.5]),
        ("09_decoupled_walk_arms", 8.0, lambda t: (
            np.array([0.6, 0.0, 0.0]), 0.72, zero_rpy, waving_arms(t)
        ), 0.8, 0.0, None, [4.0]),
        ("10_push_recovery", 8.0, lambda t: (np.array([0.4, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), 0.8, 0.0,
         [(2.0, np.array([0.55, 0.0, 0.0])), (5.0, np.array([0.0, 0.40, 0.0]))], [2.4, 5.4]),
        ("11_low_friction_0.3", 8.0, lambda t: (np.array([0.5, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), 0.3, 0.0, None, None),
        ("12_slope_6deg", 8.0, lambda t: (np.array([0.6, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), 0.8, 6.0, None, [5.0]),
    ]

    all_results = []
    all_keyframes = []
    video_scenarios = {"01_stand_10s", "03_walk_1.0", "07_dynamic_stop", "08_decoupled_squat_arms", "09_decoupled_walk_arms", "10_push_recovery"}

    for name, dur, cmd_fn, mu, slope, pushes, kfs in scenarios:
        vid_path = (out_dir / f"{name}.mp4") if name in video_scenarios else None
        res, frames = run_scenario(
            name=name,
            sess=sess,
            robot_xml=robot_xml,
            duration_s=dur,
            cmd_fn=cmd_fn,
            friction=mu,
            slope_deg=slope,
            pushes=pushes,
            record_video=vid_path,
            keyframe_times=kfs,
        )
        all_results.append(res)
        all_keyframes.extend(frames)
        status = "PASS" if res["survived"] else f"FAIL(t={res['fall_time_s']}s)"
        print(
            f"[{status}] {name:24s} | lin_rmse={res['lin_vel_rmse_mps']:.3f} "
            f"yaw_rmse={res['yaw_vel_rmse_rps']:.3f} h_mae={res['height_mae_m']:.3f} "
            f"pitch={res['pitch_rms_deg']:.1f}° roll={res['roll_rms_deg']:.1f}° "
            f"freq={res['step_freq_hz']:.2f}Hz sym={res['stance_sym_diff_pct']:.1f}% "
            f"sat15={res['lower15_max_sat_pct']:.2f}%({res['lower15_max_sat_joint']})"
        )

    # Benchmark single-step CPU ONNX inference latency (Sim2Real Gate: p99 < 5 ms)
    dummy_516 = np.zeros((1, 516), dtype=np.float32)
    in_n, out_n = sess.get_inputs()[0].name, sess.get_outputs()[0].name
    for _ in range(20):
        sess.run([out_n], {in_n: dummy_516})
    lat_ms = []
    for _ in range(500):
        t0 = time.perf_counter()
        sess.run([out_n], {in_n: dummy_516})
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    p50_ms, p99_ms = float(np.percentile(lat_ms, 50)), float(np.percentile(lat_ms, 99))
    print(f"[Sim2Real Latency] CPU ONNX single-step: p50={p50_ms:.3f} ms, p99={p99_ms:.3f} ms (threshold < 5.0 ms)")

    # Sim2Real Gate stress scenarios (delay 20ms, PD +/-15% & strength -10%, bias+IMU noise, +3kg payload)
    s2r_scenarios = [
        ("13_s2r_delay_20ms", 8.0, lambda t: (np.array([0.6, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), {"ctrl_delay_steps": 1}),
        ("14_s2r_pd_mismatch", 8.0, lambda t: (np.array([0.6, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), {"kp_scale": 0.85, "kd_scale": 1.15, "torque_scale": 0.90}),
        ("15_s2r_bias_noise", 8.0, lambda t: (np.array([0.6, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), {"joint_bias_rad": 0.02, "imu_noise": True}),
        ("16_s2r_payload_3kg", 8.0, lambda t: (np.array([0.6, 0.0, 0.0]), 0.74, zero_rpy, zero_arm), {"torso_extra_mass_kg": 3.0}),
    ]

    for name, dur, cmd_fn, kwargs in s2r_scenarios:
        res, frames = run_scenario(
            name=name,
            sess=sess,
            robot_xml=robot_xml,
            duration_s=dur,
            cmd_fn=cmd_fn,
            friction=0.8,
            slope_deg=0.0,
            keyframe_times=[4.0],
            **kwargs,
        )
        res["cpu_p99_ms"] = round(p99_ms, 3)
        all_results.append(res)
        all_keyframes.extend(frames)
        status = "PASS" if res["survived"] else f"FAIL(t={res['fall_time_s']}s)"
        print(
            f"[{status}] {name:24s} | lin_rmse={res['lin_vel_rmse_mps']:.3f} "
            f"yaw_rmse={res['yaw_vel_rmse_rps']:.3f} h_mae={res['height_mae_m']:.3f} "
            f"pitch={res['pitch_rms_deg']:.1f}° roll={res['roll_rms_deg']:.1f}° "
            f"freq={res['step_freq_hz']:.2f}Hz sym={res['stance_sym_diff_pct']:.1f}% "
            f"sat15={res['lower15_max_sat_pct']:.2f}%({res['lower15_max_sat_joint']})"
        )

    with open(out_dir / "eval_summary.json", "w") as f:
        json.dump(all_results, f, indent=2)

    make_contact_sheet(all_keyframes, out_dir / "keyframes_sheet.png", cols=2)
    print(f"\n[Eval] Saved summary to {out_dir / 'eval_summary.json'} and keyframes to {out_dir / 'keyframes_sheet.png'}")


if __name__ == "__main__":
    main()
