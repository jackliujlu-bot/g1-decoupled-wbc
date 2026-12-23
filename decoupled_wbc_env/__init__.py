"""Register Unitree G1 Decoupled WBC task in mjlab."""

from mjlab.tasks.registry import register_mjlab_task

from .env_cfg import g1_decoupled_wbc_env_cfg
from .rl_cfg import g1_decoupled_wbc_rl_cfg

TASK_ID = "Mjlab-DecoupledWBC-Unitree-G1"

register_mjlab_task(
    task_id=TASK_ID,
    env_cfg=g1_decoupled_wbc_env_cfg(play=False),
    play_env_cfg=g1_decoupled_wbc_env_cfg(play=True),
    rl_cfg=g1_decoupled_wbc_rl_cfg(),
)
