# Unitree G1 解耦 WBC（GR00T-WholeBodyControl）从零训练与验收工程

本仓库严格对齐 [NVlabs/GR00T-WholeBodyControl](https://github.com/NVlabs/GR00T-WholeBodyControl) 中 `decoupled_wbc`（`G1GearWbcPolicy` / `g1_gear_wbc.yaml`）的观测、动作、PD 与物理步长接口，基于 `mjlab` + `MuJoCo-Warp` + `RSL-RL` 在 RTX 4090 上实现 Unitree G1（29-DoF）解耦全身控制的**从零训练**、**ONNX 导出（Gate 0）**及**独立 CPU MuJoCo Sim2Sim 全套验收（Gate S / Gate V）**。

## 训练演进与调参报告

- 完整交互式训练演进报告（含模型参数量、每轮改参说明、损失与奖励走势曲线、独立 MuJoCo 验收表）：[reports/training_changelog.html](reports/training_changelog.html)
- 原始逐迭代曲线数据：`reports/metrics/*.json`

## 目录结构

- `decoupled_wbc_env/`：G1 29-DoF 机器人配置、解耦多模态指令生成器（速度 + 高度 + 躯干 RPY + 独立 14-DoF 上肢运动）、86×6=516 维本体观测、奖励与 PPO 配置
- `scripts/train.py`：4090 GPU 从零训练入口
- `scripts/export_onnx.py`：ONNX 导出与 Gate 0（单帧 + 100 步历史滚窗）数值一致性校验
- `scripts/eval_mujoco.py`：独立原生 CPU MuJoCo 全工况验收脚本（含多视角视频与关键帧拼图）
- `scripts/build_report.py`：训练日志解析与 HTML 演进报告自动生成脚本
