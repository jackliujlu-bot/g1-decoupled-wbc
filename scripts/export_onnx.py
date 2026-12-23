"""Export trained RSL-RL checkpoint to GR00T Decoupled WBC compatible ONNX (516 -> 15) + Gate 0 check."""

from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import onnxruntime as ort
import torch

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import MjlabOnPolicyRunner, RslRlVecEnvWrapper

import decoupled_wbc_env  # noqa: F401
from decoupled_wbc_env.env_cfg import g1_decoupled_wbc_env_cfg
from decoupled_wbc_env.rl_cfg import g1_decoupled_wbc_rl_cfg


def main() -> None:
    parser = argparse.ArgumentParser(description="Export G1 Decoupled WBC checkpoint to ONNX and verify Gate 0")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--output", type=str, required=True)
    parser.add_argument("--device", type=str, default="cuda:0")
    args = parser.parse_args()

    env_cfg = g1_decoupled_wbc_env_cfg(play=True)
    env_cfg.scene.num_envs = 2
    rl_cfg = g1_decoupled_wbc_rl_cfg()

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device=args.device)
    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)

    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    runner = MjlabOnPolicyRunner(
        env=vec_env,
        train_cfg=asdict(rl_cfg),
        log_dir=str(out_path.parent),
        device=args.device,
    )
    runner.load(args.checkpoint)

    # Export ONNX (compatible with rsl-rl-lib 5.5.2)
    onnx_model = runner.alg.get_policy().as_onnx()
    onnx_model.to("cpu")
    onnx_model.eval()
    dummy_in = torch.zeros(1, 516, dtype=torch.float32)
    torch.onnx.export(
        onnx_model,
        (dummy_in,),
        str(out_path),
        export_params=True,
        opset_version=17,
        input_names=["obs"],
        output_names=["actions"],
        dynamo=False,
    )
    print(f"[Export] Saved ONNX to {out_path}")

    # Gate 0 verification: PyTorch vs ONNX single-frame + 100-step rolling history consistency
    policy_pt = runner.get_inference_policy(device="cpu")
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    out_name = sess.get_outputs()[0].name
    print(f"[Gate 0] ONNX input: {in_name} {sess.get_inputs()[0].shape}, output: {out_name} {sess.get_outputs()[0].shape}")

    rng = np.random.default_rng(12345)
    # Single-frame check
    x0 = rng.standard_normal((1, 516)).astype(np.float32) * 0.5
    with torch.no_grad():
        y_pt = policy_pt({"actor": torch.from_numpy(x0)}).cpu().numpy()
    y_ort = sess.run([out_name], {in_name: x0})[0]
    single_err = float(np.max(np.abs(y_pt - y_ort)))

    # 100-step continuous rolling history buffer check
    hist = [np.zeros(86, dtype=np.float32) for _ in range(6)]
    max_roll_err = 0.0
    for step in range(100):
        frame = rng.standard_normal(86).astype(np.float32) * 0.5
        hist.pop(0)
        hist.append(frame)
        obs_516 = np.concatenate(hist, axis=0)[None, :]
        with torch.no_grad():
            pt_out = policy_pt({"actor": torch.from_numpy(obs_516)}).cpu().numpy()
        ort_out = sess.run([out_name], {in_name: obs_516})[0]
        err = float(np.max(np.abs(pt_out - ort_out)))
        if err > max_roll_err:
            max_roll_err = err

    print(f"[Gate 0] Single-frame max abs error : {single_err:.3e} (threshold < 1e-4)")
    print(f"[Gate 0] 100-step rolling max error : {max_roll_err:.3e} (threshold < 1e-4)")
    assert single_err < 1e-4 and max_roll_err < 1e-4, "Gate 0 numerical consistency FAILED!"
    print("[Gate 0] PASSED!")

    raw_env.close()


if __name__ == "__main__":
    main()
