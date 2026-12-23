"""Unitree G1 29-DoF robot configuration aligned with GR00T Decoupled WBC (g1_gear_wbc.yaml)."""

from __future__ import annotations

from mjlab.actuator import BuiltinPositionActuatorCfg
from mjlab.asset_zoo.robots.unitree_g1.g1_constants import (
    ARMATURE_4010,
    ARMATURE_5020,
    ARMATURE_7520_14,
    ARMATURE_7520_22,
    FULL_COLLISION,
    get_spec,
)
from mjlab.entity import EntityArticulationInfoCfg, EntityCfg

# Exact 29-DoF joint order matching g1_gear_wbc.xml & G1GearWbcPolicy
G1_29DOF_JOINT_NAMES: tuple[str, ...] = (
    # Left leg (0..5)
    "left_hip_pitch_joint",
    "left_hip_roll_joint",
    "left_hip_yaw_joint",
    "left_knee_joint",
    "left_ankle_pitch_joint",
    "left_ankle_roll_joint",
    # Right leg (6..11)
    "right_hip_pitch_joint",
    "right_hip_roll_joint",
    "right_hip_yaw_joint",
    "right_knee_joint",
    "right_ankle_pitch_joint",
    "right_ankle_roll_joint",
    # Waist (12..14)
    "waist_yaw_joint",
    "waist_roll_joint",
    "waist_pitch_joint",
    # Left arm (15..21)
    "left_shoulder_pitch_joint",
    "left_shoulder_roll_joint",
    "left_shoulder_yaw_joint",
    "left_elbow_joint",
    "left_wrist_roll_joint",
    "left_wrist_pitch_joint",
    "left_wrist_yaw_joint",
    # Right arm (22..28)
    "right_shoulder_pitch_joint",
    "right_shoulder_roll_joint",
    "right_shoulder_yaw_joint",
    "right_elbow_joint",
    "right_wrist_roll_joint",
    "right_wrist_pitch_joint",
    "right_wrist_yaw_joint",
)

LOWER_BODY_AND_WAIST_JOINTS: tuple[str, ...] = G1_29DOF_JOINT_NAMES[:15]
UPPER_BODY_ARM_JOINTS: tuple[str, ...] = G1_29DOF_JOINT_NAMES[15:]

# Default angles matching g1_gear_wbc.yaml (first 15) + zeros for 14 arm joints
G1_GEAR_WBC_DEFAULT_ANGLES_15: tuple[float, ...] = (
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    -0.1, 0.0, 0.0, 0.3, -0.2, 0.0,
    0.0, 0.0, 0.0,
)

# Peak motor torque limits (Nm) from g1_gear_wbc.xml / Unitree G1 specs
G1_29DOF_TORQUE_LIMITS: dict[str, float] = {
    "left_hip_pitch_joint": 88.0,
    "left_hip_roll_joint": 139.0,
    "left_hip_yaw_joint": 88.0,
    "left_knee_joint": 139.0,
    "left_ankle_pitch_joint": 50.0,
    "left_ankle_roll_joint": 50.0,
    "right_hip_pitch_joint": 88.0,
    "right_hip_roll_joint": 139.0,
    "right_hip_yaw_joint": 88.0,
    "right_knee_joint": 139.0,
    "right_ankle_pitch_joint": 50.0,
    "right_ankle_roll_joint": 50.0,
    "waist_yaw_joint": 88.0,
    "waist_roll_joint": 50.0,
    "waist_pitch_joint": 50.0,
    "left_shoulder_pitch_joint": 25.0,
    "left_shoulder_roll_joint": 25.0,
    "left_shoulder_yaw_joint": 25.0,
    "left_elbow_joint": 25.0,
    "left_wrist_roll_joint": 25.0,
    "left_wrist_pitch_joint": 5.0,
    "left_wrist_yaw_joint": 5.0,
    "right_shoulder_pitch_joint": 25.0,
    "right_shoulder_roll_joint": 25.0,
    "right_shoulder_yaw_joint": 25.0,
    "right_elbow_joint": 25.0,
    "right_wrist_roll_joint": 25.0,
    "right_wrist_pitch_joint": 5.0,
    "right_wrist_yaw_joint": 5.0,
}

# PD gains strictly aligned with GR00T-WholeBodyControl g1_gear_wbc.yaml & g1_29dof_gear_wbc.yaml
G1_WBC_INIT_STATE = EntityCfg.InitialStateCfg(
    pos=(0.0, 0.0, 0.785),
    joint_pos={
        ".*_hip_pitch_joint": -0.1,
        ".*_knee_joint": 0.3,
        ".*_ankle_pitch_joint": -0.2,
    },
    joint_vel={".*": 0.0},
)

G1_WBC_ARTICULATION = EntityArticulationInfoCfg(
    actuators=(
        # Hip pitch & yaw: Kp=150, Kd=2.0, effort=88 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_hip_pitch_joint", ".*_hip_yaw_joint"),
            stiffness=150.0,
            damping=2.0,
            effort_limit=88.0,
            armature=ARMATURE_7520_14,
        ),
        # Hip roll: Kp=150, Kd=2.0, effort=139 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_hip_roll_joint",),
            stiffness=150.0,
            damping=2.0,
            effort_limit=139.0,
            armature=ARMATURE_7520_22,
        ),
        # Knee: Kp=200, Kd=4.0, effort=139 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_knee_joint",),
            stiffness=200.0,
            damping=4.0,
            effort_limit=139.0,
            armature=ARMATURE_7520_22,
        ),
        # Ankles: Kp=40, Kd=2.0, effort=50 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_ankle_pitch_joint", ".*_ankle_roll_joint"),
            stiffness=40.0,
            damping=2.0,
            effort_limit=50.0,
            armature=ARMATURE_5020 * 2,
        ),
        # Waist yaw: Kp=250, Kd=5.0, effort=88 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=("waist_yaw_joint",),
            stiffness=250.0,
            damping=5.0,
            effort_limit=88.0,
            armature=ARMATURE_7520_14,
        ),
        # Waist roll & pitch: Kp=250, Kd=5.0, effort=50 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=("waist_roll_joint", "waist_pitch_joint"),
            stiffness=250.0,
            damping=5.0,
            effort_limit=50.0,
            armature=ARMATURE_5020 * 2,
        ),
        # Shoulders pitch/roll: Kp=100, Kd=5.0, effort=25 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_shoulder_pitch_joint", ".*_shoulder_roll_joint"),
            stiffness=100.0,
            damping=5.0,
            effort_limit=25.0,
            armature=ARMATURE_5020,
        ),
        # Shoulder yaw & elbow: Kp=40, Kd=2.0, effort=25 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_shoulder_yaw_joint", ".*_elbow_joint"),
            stiffness=40.0,
            damping=2.0,
            effort_limit=25.0,
            armature=ARMATURE_5020,
        ),
        # Wrist roll: Kp=20, Kd=2.0, effort=25 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_wrist_roll_joint",),
            stiffness=20.0,
            damping=2.0,
            effort_limit=25.0,
            armature=ARMATURE_5020,
        ),
        # Wrist pitch & yaw: Kp=20, Kd=2.0, effort=5 Nm
        BuiltinPositionActuatorCfg(
            target_names_expr=(".*_wrist_pitch_joint", ".*_wrist_yaw_joint"),
            stiffness=20.0,
            damping=2.0,
            effort_limit=5.0,
            armature=ARMATURE_4010,
        ),
    ),
    soft_joint_pos_limit_factor=0.9,
)


def get_g1_wbc_robot_cfg() -> EntityCfg:
    """Return Unitree G1 29-DoF robot config aligned with GR00T Decoupled WBC."""
    return EntityCfg(
        init_state=G1_WBC_INIT_STATE,
        collisions=(FULL_COLLISION,),
        spec_fn=get_spec,
        articulation=G1_WBC_ARTICULATION,
    )
