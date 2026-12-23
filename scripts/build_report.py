"""Parse RSL-RL training logs, save structured metric curves, and render self-contained HTML changelog report."""

from __future__ import annotations

import argparse
import html
import json
import re
from pathlib import Path

ITER_RE = re.compile(r"Learning iteration\s+(\d+)/(\d+)")
FLOAT_FIELDS = {
    "total_steps": r"Total steps:\s+([\d.]+)",
    "sps": r"Steps per second:\s+([\d.]+)",
    "value_loss": r"Mean value loss:\s+([-+\d.eE]+)",
    "surrogate_loss": r"Mean surrogate loss:\s+([-+\d.eE]+)",
    "entropy_loss": r"Mean entropy loss:\s+([-+\d.eE]+)",
    "mean_reward": r"Mean reward:\s+([-+\d.eE]+)",
    "ep_len": r"Mean episode length:\s+([-+\d.eE]+)",
    "action_std": r"Mean action std:\s+([-+\d.eE]+)",
    "rew_lin_vel": r"Episode_Reward/track_lin_vel_xy:\s+([-+\d.eE]+)",
    "rew_ang_vel": r"Episode_Reward/track_ang_vel_z:\s+([-+\d.eE]+)",
    "rew_height": r"Episode_Reward/track_base_height:\s+([-+\d.eE]+)",
    "rew_rpy": r"Episode_Reward/track_torso_rpy:\s+([-+\d.eE]+)",
    "rew_air_time": r"Episode_Reward/feet_air_time:\s+([-+\d.eE]+)",
    "rew_clearance": r"Episode_Reward/foot_clearance:\s+([-+\d.eE]+)",
    "rew_stand_still": r"Episode_Reward/stand_still:\s+([-+\d.eE]+)",
    "rew_action_rate": r"Episode_Reward/action_rate:\s+([-+\d.eE]+)",
    "rew_self_coll": r"Episode_Reward/self_collisions:\s+([-+\d.eE]+)",
    "err_vel_xy": r"Metrics/wbc_cmd/error_vel_xy:\s+([-+\d.eE]+)",
    "err_vel_yaw": r"Metrics/wbc_cmd/error_vel_yaw:\s+([-+\d.eE]+)",
    "err_height": r"Metrics/wbc_cmd/error_height:\s+([-+\d.eE]+)",
    "term_timeout": r"Episode_Termination/time_out:\s+([-+\d.eE]+)",
    "term_bad_ori": r"Episode_Termination/bad_orientation:\s+([-+\d.eE]+)",
}


def parse_train_log(log_path: Path) -> list[dict]:
    text = log_path.read_text(encoding="utf-8", errors="ignore")
    blocks = re.split(r"#{20,}", text)
    records = []
    for blk in blocks:
        m_it = ITER_RE.search(blk)
        if not m_it:
            continue
        rec = {"iter": int(m_it.group(1)), "max_iter": int(m_it.group(2))}
        for key, pat in FLOAT_FIELDS.items():
            m = re.search(pat, blk)
            if m:
                rec[key] = float(m.group(1))
        if "mean_reward" in rec:
            records.append(rec)
    return records


def render_svg_chart(
    title: str,
    series_list: list[tuple[str, str, list[tuple[float, float]]]],
    y_label: str = "",
    width: int = 560,
    height: int = 240,
) -> str:
    """Render a clean, self-contained inline SVG multi-series line chart (works offline)."""
    pad_l, pad_r, pad_t, pad_b = 58, 18, 34, 34
    pw = width - pad_l - pad_r
    ph = height - pad_t - pad_b

    all_x = [p[0] for _, _, pts in series_list for p in pts]
    all_y = [p[1] for _, _, pts in series_list for p in pts]
    if not all_x or not all_y:
        return f'<div class="chart-card"><div class="chart-title">{html.escape(title)}</div><div class="empty">暂无曲线数据</div></div>'

    x_min, x_max = min(all_x), max(all_x)
    if x_max <= x_min:
        x_max = x_min + 1.0
    y_min, y_max = min(all_y), max(all_y)
    if abs(y_max - y_min) < 1e-9:
        y_min -= 0.5
        y_max += 0.5
    else:
        margin = (y_max - y_min) * 0.08
        y_min -= margin
        y_max += margin

    def sx(x: float) -> float:
        return pad_l + (x - x_min) / (x_max - x_min) * pw

    def sy(y: float) -> float:
        return pad_t + (1.0 - (y - y_min) / (y_max - y_min)) * ph

    grid_lines = []
    for i in range(5):
        frac = i / 4.0
        yv = y_min + frac * (y_max - y_min)
        yp = sy(yv)
        grid_lines.append(
            f'<line x1="{pad_l}" y1="{yp:.1f}" x2="{width - pad_r}" y2="{yp:.1f}" stroke="#263044" stroke-dasharray="3,3"/>'
            f'<text x="{pad_l - 8}" y="{yp + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{yv:.3g}</text>'
        )
    for i in range(5):
        frac = i / 4.0
        xv = x_min + frac * (x_max - x_min)
        xp = sx(xv)
        grid_lines.append(
            f'<text x="{xp:.1f}" y="{height - 10}" fill="#94a3b8" font-size="10" text-anchor="middle">{int(round(xv))}</text>'
        )

    polylines = []
    legends = []
    for idx, (label, color, pts) in enumerate(series_list):
        if not pts:
            continue
        # Downsample slightly if > 300 points to keep HTML crisp & lightweight
        step = max(1, len(pts) // 300)
        sampled = pts[::step]
        if sampled[-1] != pts[-1]:
            sampled.append(pts[-1])
        coords = " ".join(f"{sx(x):.1f},{sy(y):.1f}" for x, y in sampled)
        polylines.append(
            f'<polyline fill="none" stroke="{color}" stroke-width="2.0" points="{coords}"/>'
        )
        lx = pad_l + idx * 145
        legends.append(
            f'<rect x="{lx}" y="12" width="10" height="10" rx="2" fill="{color}"/>'
            f'<text x="{lx + 14}" y="21" fill="#cbd5e1" font-size="11">{html.escape(label)} ({pts[-1][1]:.3g})</text>'
        )

    svg = f"""
    <div class="chart-card">
      <div class="chart-title">{html.escape(title)} <span class="unit">{html.escape(y_label)}</span></div>
      <svg viewBox="0 0 {width} {height}" width="100%" height="{height}">
        <rect x="0" y="0" width="{width}" height="{height}" rx="8" fill="#0f172a"/>
        {''.join(grid_lines)}
        <line x1="{pad_l}" y1="{pad_t}" x2="{pad_l}" y2="{height - pad_b}" stroke="#475569"/>
        <line x1="{pad_l}" y1="{height - pad_b}" x2="{width - pad_r}" y2="{height - pad_b}" stroke="#475569"/>
        {''.join(polylines)}
        {''.join(legends)}
      </svg>
    </div>
    """
    return svg


def build_html(changelog_path: Path, metrics_dir: Path, out_html: Path) -> None:
    data = json.loads(changelog_path.read_text(encoding="utf-8"))
    runs = data.get("runs", [])
    colors = ["#38bdf8", "#34d399", "#fbbf24", "#f87171", "#c084fc"]

    # Load all run curves
    run_curves: dict[str, list[dict]] = {}
    for r in runs:
        mfile = metrics_dir / f"{r['id']}.json"
        if mfile.exists():
            run_curves[r["id"]] = json.loads(mfile.read_text(encoding="utf-8"))
        else:
            run_curves[r["id"]] = []

    def make_series(field: str) -> list[tuple[str, str, list[tuple[float, float]]]]:
        out = []
        for idx, r in enumerate(runs):
            recs = run_curves.get(r["id"], [])
            pts = [(x["iter"], x[field]) for x in recs if field in x]
            if pts:
                out.append((r["id"], colors[idx % len(colors)], pts))
        return out

    charts_html = "\n".join([
        render_svg_chart("平均回合奖励走势 (Mean Reward)", make_series("mean_reward"), "reward"),
        render_svg_chart("平均存活步数 (Mean Episode Length, 满值=1000)", make_series("ep_len"), "steps"),
        render_svg_chart("价值网络损失 (Value Loss)", make_series("value_loss"), "loss"),
        render_svg_chart("策略代理损失 (Surrogate Loss)", make_series("surrogate_loss"), "loss"),
        render_svg_chart("线速度跟踪奖励 (track_lin_vel_xy)", make_series("rew_lin_vel"), "reward"),
        render_svg_chart("基座高度跟踪奖励 (track_base_height)", make_series("rew_height"), "reward"),
        render_svg_chart("躯干姿态跟踪奖励 (track_torso_rpy)", make_series("rew_rpy"), "reward"),
        render_svg_chart("探索标准差 (Action Std)", make_series("action_std"), "std"),
    ])

    # Render run changelog cards
    run_cards = []
    for idx, r in enumerate(runs):
        recs = run_curves.get(r["id"], [])
        latest = recs[-1] if recs else {}
        status_cls = r.get("status", "running")
        changes_li = "".join(f"<li>{html.escape(c)}</li>" for c in r.get("changes", []))
        issues_li = "".join(f"<li>{html.escape(c)}</li>" for c in r.get("issues_and_fixes", []))

        param_rows = "".join(
            f"<tr><td><code>{html.escape(str(k))}</code></td><td>{html.escape(str(v))}</td></tr>"
            for k, v in r.get("key_params", {}).items()
        )

        eval_html = ""
        if r.get("mujoco_eval"):
            eval_rows = ""
            for sc in r["mujoco_eval"]:
                st = "PASS" if sc.get("survived") else f"FAIL({sc.get('fall_time_s')}s)"
                badge = "pass" if sc.get("survived") else "fail"
                eval_rows += (
                    f"<tr>"
                    f"<td><code>{html.escape(sc['scenario'])}</code></td>"
                    f"<td><span class='badge {badge}'>{st}</span></td>"
                    f"<td>{sc.get('lin_vel_rmse_mps', '-')}</td>"
                    f"<td>{sc.get('yaw_vel_rmse_rps', '-')}</td>"
                    f"<td>{sc.get('height_mae_m', '-')}</td>"
                    f"<td>{sc.get('pitch_rms_deg', '-')}° / {sc.get('roll_rms_deg', '-')}°</td>"
                    f"<td>{sc.get('step_freq_hz', '-')} Hz</td>"
                    f"<td>{sc.get('stance_sym_diff_pct', '-')}%</td>"
                    f"<td>{sc.get('lower15_max_sat_pct', '-')}% ({html.escape(str(sc.get('lower15_max_sat_joint', '')))})</td>"
                    f"</tr>"
                )
            eval_html = f"""
            <h4>独立 MuJoCo Sim2Sim 定量验收结果</h4>
            <div class="table-wrap">
            <table>
              <thead><tr>
                <th>场景</th><th>存活</th><th>线速 RMSE (m/s)</th><th>角速 RMSE (rad/s)</th>
                <th>高度 MAE (m)</th><th>Pitch/Roll RMS</th><th>步频</th><th>对称差</th><th>下肢+腰最大力矩饱和率</th>
              </tr></thead>
              <tbody>{eval_rows}</tbody>
            </table>
            </div>
            """

        run_cards.append(f"""
        <section class="run-card">
          <div class="run-header">
            <div>
              <h3>#{idx + 1} {html.escape(r['id'])} — {html.escape(r['title'])}</h3>
              <div class="meta">时间：{html.escape(r.get('date', ''))} ｜ Commit：<code>{html.escape(r.get('commit', '待提交'))}</code></div>
            </div>
            <span class="badge {status_cls}">{html.escape(r.get('status_label', status_cls))}</span>
          </div>

          <div class="kpi-grid">
            <div class="kpi"><div class="kpi-l">当前进度</div><div class="kpi-v">{latest.get('iter', 0)} / {latest.get('max_iter', r.get('max_iterations', 3000))}</div></div>
            <div class="kpi"><div class="kpi-l">Mean Reward</div><div class="kpi-v">{latest.get('mean_reward', '-')}</div></div>
            <div class="kpi"><div class="kpi-l">Episode Length</div><div class="kpi-v">{latest.get('ep_len', '-')}</div></div>
            <div class="kpi"><div class="kpi-l">Value Loss</div><div class="kpi-v">{latest.get('value_loss', '-')}</div></div>
            <div class="kpi"><div class="kpi-l">Action Std</div><div class="kpi-v">{latest.get('action_std', '-')}</div></div>
          </div>

          <div class="two-col">
            <div>
              <h4>1. 原因 / 背景</h4>
              <p>{html.escape(r.get('reason', ''))}</p>
              <h4>2. 参数与代码改动内容</h4>
              <ul>{changes_li}</ul>
              <h4>3. 遇到的问题与解决结果</h4>
              <ul>{issues_li}</ul>
            </div>
            <div>
              <h4>关键参数快照</h4>
              <table><tbody>{param_rows}</tbody></table>
            </div>
          </div>
          {eval_html}
        </section>
        """)

    model_info = data.get("model_summary", {})
    model_rows = "".join(
        f"<tr><td>{html.escape(str(k))}</td><td><code>{html.escape(str(v))}</code></td></tr>"
        for k, v in model_info.items()
    )

    page = f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1.0"/>
<title>{html.escape(data.get('project_title', 'G1 Decoupled WBC 训练演进报告'))}</title>
<style>
  :root {{ --bg:#0b1120; --card:#111827; --border:#1f2937; --text:#e5e7eb; --muted:#94a3b8; --accent:#38bdf8; }}
  * {{ box-sizing:border-box; }}
  body {{ margin:0; font-family:-apple-system,BlinkMacSystemFont,"PingFang SC","Microsoft YaHei",sans-serif; background:var(--bg); color:var(--text); line-height:1.6; }}
  .container {{ max-width:1280px; margin:0 auto; padding:28px 20px 60px; }}
  header {{ border-bottom:1px solid var(--border); padding-bottom:18px; margin-bottom:24px; }}
  h1 {{ margin:0 0 8px; font-size:26px; color:#f8fafc; }}
  h2 {{ margin:28px 0 14px; font-size:20px; color:#f1f5f9; border-left:4px solid var(--accent); padding-left:10px; }}
  h3 {{ margin:0 0 4px; font-size:18px; color:#f8fafc; }}
  h4 {{ margin:14px 0 6px; font-size:14px; color:#93c5fd; }}
  .sub {{ color:var(--muted); font-size:14px; }}
  .summary-box {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:18px; margin-bottom:22px; }}
  .charts-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(480px, 1fr)); gap:16px; }}
  .chart-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:14px; }}
  .chart-title {{ font-size:14px; font-weight:600; margin-bottom:8px; color:#e2e8f0; }}
  .chart-title .unit {{ color:var(--muted); font-weight:400; font-size:12px; }}
  .run-card {{ background:var(--card); border:1px solid var(--border); border-radius:12px; padding:20px; margin-bottom:20px; }}
  .run-header {{ display:flex; justify-content:space-between; align-items:flex-start; gap:12px; border-bottom:1px solid var(--border); padding-bottom:12px; margin-bottom:14px; }}
  .meta {{ font-size:12px; color:var(--muted); }}
  .badge {{ padding:4px 10px; border-radius:999px; font-size:12px; font-weight:600; white-space:nowrap; }}
  .badge.running {{ background:#1e3a8a; color:#93c5fd; }}
  .badge.done, .badge.pass {{ background:#064e3b; color:#6ee7b7; }}
  .badge.fail {{ background:#7f1d1d; color:#fca5a5; }}
  .badge.conditional {{ background:#78350f; color:#fcd34d; }}
  .kpi-grid {{ display:grid; grid-template-columns:repeat(auto-fit, minmax(150px, 1fr)); gap:10px; margin-bottom:16px; }}
  .kpi {{ background:#0f172a; border:1px solid #1e293b; border-radius:8px; padding:10px 12px; }}
  .kpi-l {{ font-size:11px; color:var(--muted); }}
  .kpi-v {{ font-size:18px; font-weight:700; color:#f8fafc; margin-top:2px; }}
  .two-col {{ display:grid; grid-template-columns:1.25fr 1fr; gap:20px; }}
  @media (max-width:900px) {{ .two-col {{ grid-template-columns:1fr; }} }}
  table {{ width:100%; border-collapse:collapse; font-size:13px; }}
  th, td {{ border:1px solid #1f2937; padding:7px 9px; text-align:left; }}
  th {{ background:#0f172a; color:#cbd5e1; }}
  code {{ background:#1e293b; padding:2px 5px; border-radius:4px; font-size:12px; color:#7dd3fc; }}
  ul {{ margin:4px 0 10px; padding-left:20px; }}
  li {{ margin-bottom:4px; font-size:13.5px; }}
  p {{ margin:4px 0 10px; font-size:13.5px; }}
  .table-wrap {{ overflow-x:auto; }}
  .empty {{ color:var(--muted); font-size:13px; padding:24px; text-align:center; }}
</style>
</head>
<body>
<div class="container">
  <header>
    <h1>{html.escape(data.get('project_title', 'Unitree G1 解耦 WBC（GR00T-WholeBodyControl）从零训练演进报告'))}</h1>
    <div class="sub">最后更新：{html.escape(data.get('updated_at', ''))} ｜ 硬件：4090 (48GB) ｜ 框架：mjlab + MuJoCo-Warp + RSL-RL ｜ 目标机型：Unitree G1 (29-DoF)</div>
  </header>

  <div class="summary-box">
    <h2 style="margin-top:0;">一、模型规模与接口对齐总览</h2>
    <table><tbody>{model_rows}</tbody></table>
  </div>

  <h2>二、训练走势曲线（损失 / 奖励 / 存活时长 / 跟踪指标）</h2>
  <div class="charts-grid">
    {charts_html}
  </div>

  <h2>三、迭代调参与问题排查记录（每轮对应 GitHub Commit）</h2>
  {''.join(run_cards)}
</div>
</body>
</html>
"""
    out_html.parent.mkdir(parents=True, exist_ok=True)
    out_html.write_text(page, encoding="utf-8")
    print(f"[Report] Generated {out_html}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--log", type=str, default="", help="Optional train log to parse")
    parser.add_argument("--run_id", type=str, default="v1_scratch")
    parser.add_argument("--changelog", type=str, default="reports/changelog.json")
    parser.add_argument("--metrics_dir", type=str, default="reports/metrics")
    parser.add_argument("--out_html", type=str, default="reports/training_changelog.html")
    args = parser.parse_args()

    metrics_dir = Path(args.metrics_dir)
    metrics_dir.mkdir(parents=True, exist_ok=True)

    if args.log:
        recs = parse_train_log(Path(args.log))
        out_json = metrics_dir / f"{args.run_id}.json"
        out_json.write_text(json.dumps(recs, indent=2), encoding="utf-8")
        print(f"[Report] Parsed {len(recs)} iterations -> {out_json}")

    build_html(Path(args.changelog), metrics_dir, Path(args.out_html))


if __name__ == "__main__":
    main()
