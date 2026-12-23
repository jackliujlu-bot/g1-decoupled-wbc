"""Train GR00T Decoupled WBC for Unitree G1 from scratch on GPU using mjlab + RSL-RL."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
import sys

# Ensure project root is on path
PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

import decoupled_wbc_env  # noqa: F401
from decoupled_wbc_env.env_cfg import g1_decoupled_wbc_env_cfg
from decoupled_wbc_env.rl_cfg import g1_decoupled_wbc_rl_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Train G1 Decoupled WBC from scratch")
    parser.add_argument("--num_envs", type=int, default=4096)
    parser.add_argument("--max_iterations", type=int, default=3000)
    parser.add_argument("--save_interval", type=int, default=250)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", type=str, default="cuda:0")
    parser.add_argument("--run_name", type=str, default="")
    parser.add_argument("--log_root", type=str, default="logs/g1_decoupled_wbc")
    parser.add_argument("--resume", type=str, default="", help="Optional checkpoint path to resume from")
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    env_cfg = g1_decoupled_wbc_env_cfg(play=False)
    env_cfg.scene.num_envs = args.num_envs

    rl_cfg = g1_decoupled_wbc_rl_cfg()
    rl_cfg.seed = args.seed
    rl_cfg.max_iterations = args.max_iterations
    rl_cfg.save_interval = args.save_interval

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir_name = f"{timestamp}_{args.run_name}" if args.run_name else timestamp
    log_dir = Path(args.log_root) / run_dir_name
    log_dir.mkdir(parents=True, exist_ok=True)

    print(f"[Train] Creating environment: num_envs={args.num_envs}, device={args.device}")
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)

    # Sanity check actor/action dimensions against GR00T Decoupled WBC spec
    obs_dict = vec_env.get_observations()
    actor_dim = obs_dict["actor"].shape[-1]
    critic_dim = obs_dict["critic"].shape[-1]
    act_dim = vec_env.num_actions
    print(f"[Train] Verified dims -> actor={actor_dim} (expected 516), critic={critic_dim}, actions={act_dim} (expected 15)")
    assert actor_dim == 516, f"Actor obs dim mismatch: {actor_dim} != 516"
    assert act_dim == 15, f"Action dim mismatch: {act_dim} != 15"

    runner = MjlabOnPolicyRunner(
        env=vec_env,
        train_cfg=asdict(rl_cfg),
        log_dir=str(log_dir),
        device=args.device,
    )

    if args.resume:
        print(f"[Train] Resuming from {args.resume}")
        runner.load(args.resume)

    print(f"[Train] Starting training for {args.max_iterations} iterations -> {log_dir}")
    runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=True)

    # Export final ONNX (compatible with rsl-rl-lib 5.5.2 & GR00T Decoupled WBC)
    export_dir = log_dir / "exported"
    export_dir.mkdir(parents=True, exist_ok=True)
    onnx_path = export_dir / "g1_decoupled_wbc.onnx"
    onnx_model = runner.alg.get_policy().as_onnx()
    onnx_model.to("cpu")
    onnx_model.eval()
    dummy_in = torch.zeros(1, 516, dtype=torch.float32)
    torch.onnx.export(
        onnx_model,
        (dummy_in,),
        str(onnx_path),
        export_params=True,
        opset_version=17,
        input_names=["obs"],
        output_names=["actions"],
        dynamo=False,
    )
    print(f"[Train] Exported final ONNX to {onnx_path}")

    raw_env.close()


if __name__ == "__main__":
    main()
