/** Unitree H2 firmware policies (ai_sport 2.5.4.88 `humanoid`, OTA 1.0.3.1 H2 Air/EDU), each driven the way the
 * firmware drives it. Decoded from the (unstripped, x86-64) `humanoid` binary and its FMX configs, and checked
 * against network-I/O captures of the firmware running in the h2vm bench (orange_pi_workbench feature/h2-x86:
 * the stock H2 stack in a KVM guest driving this same MuJoCo model; tools/ai_sport_probe/h2/h2_cap.py, captures in
 * captures_h2_103/). Notes: docs/H2_FIRMWARE_POLICIES.md.
 *
 * All config arrays are in the firmware's motor order = the spec joint order (31: legs, waist, arms, head), so the
 * drivers index joints directly. The IMU is the pelvis one (rt/lowstate.imu_state, config `imu_type: pelvis`).
 * The web command [vx, vy, wz] is the firmware's velocity command (the loco API SetVelocity path the captures
 * used); `velRange` publishes the policy's own maxima.
 *
 * obs schemes (config h2.obs_scheme):
 *  hybrid_walk  601 HybridWalk. frame 78 = [gyro·0.25, projected gravity, cmd_lin·2, cmd_ang·0.25,
 *               (q − default)[active 23], dq[active]·0.05, last raw action 23], 6 frames oldest first (filled with
 *               the entry frame). cmd: clamp ±(1, 1, 2), scaled, then low-passed per tick with cmd_filter_alpha
 *               0.1 (capture c601; the config's cmd_deadzone does not act on the API velocity). target = default + 0.25·action on the active joints (legs, waist, shoulders,
 *               elbows); the wrists stay at the default, the head at 0 (kp 40, kd 1). The x / y / default sessions
 *               of the shipped config are one file.
 *  phase_walk   703 PhaseWalk. frame 76 = [gyro·0.25, gravity, cmd·(2, 2, 0.25), (q − default)[observed 23],
 *               dq[observed]·0.05, last raw action 15, gait command 4 (scale 0), phase 2], 6 frames oldest first.
 *               15 actions (legs + waist); the arms are moved to phase_lock_arm_joint_q and held, wrists 0, head 0.
 *               cmd: vx in [−0.35, 1], vy ±1, wz ±2 scaled by (1 − |vx| / yaw_sensitivity_coef 3); no ramp.
 *               Without the remote's Start toggle the gait / phase slots stay 0 (as captured).
 */
import { clip, matFromWxyz, matTVec } from "../math";
import type { Command, EvalConfig, RobotSpec } from "../types";
import type { Engine } from "../../sim/engine";
import { OnnxSession } from "../policy";
import { assetUrl, loadTraj } from "../assets";
import { BaseDriver } from "./base";

export interface H2FwCfg {
  firmware?: boolean;
  obs_scheme: string;
  fsm_id?: number;
  aux_models?: Record<string, string>;
  aux_files?: Record<string, string>;
  /** the firmware config of the state (decrypted yaml, verbatim) */
  cfg: Record<string, unknown>;
  [k: string]: unknown;
}
export const h2fw = (cfg: EvalConfig): H2FwCfg => cfg.h2 as unknown as H2FwCfg;

const f32 = Math.fround;
type Traj = { data: Float32Array; nRows: number; nCols: number };
type Nets = Record<string, OnnxSession>;

/** Common plumbing: pelvis IMU, 31-wide gains, history stacking. */
abstract class H2FwBase extends BaseDriver {
  readonly h: H2FwCfg;
  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine) {
    super(cfg, spec, eng);
    this.h = h2fw(cfg);
  }
  protected gravity(): number[] { return matTVec(matFromWxyz(this.baseQuat()), [0, 0, -1]); }
  protected gyro(): number[] { return Array.from(this.baseAngVel()); }
  /** set default / kp / kd of joints 0..a.length-1 (config arrays are 29 or 31 wide) */
  protected setGains(def: ArrayLike<number>, kp: ArrayLike<number>, kd: ArrayLike<number>) {
    for (let i = 0; i < def.length; i++) this.default[i] = def[i];
    for (let i = 0; i < kp.length; i++) { this.kp[i] = kp[i]; this.kd[i] = kd[i]; }
  }
  protected setHead(q: number, kp: number, kd: number) {
    for (const j of [29, 30]) { this.default[j] = q; this.kp[j] = kp; this.kd[j] = kd; }
  }
}

function stack(hist: Float32Array[]): Float32Array {
  const n = hist[0].length, o = new Float32Array(n * hist.length);
  hist.forEach((h, k) => o.set(h, k * n));
  return o;
}

// ---------------------------------------------------------------------------------------------- 601
interface HybridCfg {
  observations: { history_length: number };
  actions: { dim: number; scale: number; active_joint_indices: number[]; locked_joint_indices: number[] };
  control: { dt: number; full_default_pose: number[]; full_kps: number[]; full_kds: number[] };
  scaling: { dof_pos: number; dof_vel: number; ang_vel: number; cmd_lin: number[]; cmd_ang: number;
             max_cmd_lin: number[]; max_cmd_ang: number };
  fsm: { cmd_filter_alpha: number };
}

export class H2HybridWalkDriver extends H2FwBase {
  needsCommand = true;
  private readonly c: HybridCfg;
  private readonly act: number[];
  private hist: Float32Array[] = [];
  private last: Float32Array;
  private cmd = new Float32Array(3);

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, readonly net: OnnxSession) {
    super(cfg, spec, eng);
    const c = this.c = this.h.cfg as unknown as HybridCfg;
    this.act = c.actions.active_joint_indices;
    this.setGains(c.control.full_default_pose, c.control.full_kps, c.control.full_kds);
    this.setHead(0, 40, 1);
    this.last = new Float32Array(this.act.length);
    this.stackDepth = c.observations.history_length;
    const n = this.act.length;
    this.frameLayout = [["gyro", 3], ["projected_gravity", 3], ["cmd_lin", 2], ["cmd_ang", 1], ["q-default", n],
      ["dq", n], ["last_action", n]];
    this.actJointNames = this.act.map((j) => this.names[j]);
    const m = c.scaling;
    this.velRange = [-m.max_cmd_lin[0], m.max_cmd_lin[0], -m.max_cmd_lin[1], m.max_cmd_lin[1], -m.max_cmd_ang, m.max_cmd_ang];
  }

  override reset() {
    super.reset();
    this.cmd.fill(0); this.last.fill(0);
    this.hist = Array(this.stackDepth).fill(this.frame());
  }

  private frame(): Float32Array {
    const [q, dq] = this.readQ(), s = this.c.scaling, n = this.act.length;
    const f = new Float32Array(9 + 3 * n), g = this.gyro();
    for (let i = 0; i < 3; i++) f[i] = g[i] * s.ang_vel;
    f.set(this.gravity(), 3); f.set(this.cmd, 6);
    this.act.forEach((j, k) => {
      f[9 + k] = (q[j] - this.default[j]) * s.dof_pos; f[9 + n + k] = dq[j] * s.dof_vel;
    });
    f.set(this.last, 9 + 2 * n);
    return f;
  }

  async step(command: Command): Promise<Float64Array> {
    const s = this.c.scaling, fs = this.c.fsm;
    // velocity command (loco API path, capture c601): clamp, scale, low-pass; no dead zone on this path
    const tgt = [clip(command[0], -s.max_cmd_lin[0], s.max_cmd_lin[0]) * s.cmd_lin[0],
                 clip(command[1], -s.max_cmd_lin[1], s.max_cmd_lin[1]) * s.cmd_lin[1],
                 clip(command[2], -s.max_cmd_ang, s.max_cmd_ang) * s.cmd_ang];
    for (let i = 0; i < 3; i++) this.cmd[i] = f32(this.cmd[i] + fs.cmd_filter_alpha * (tgt[i] - this.cmd[i]));
    const f = this.frame();
    this.hist.push(f); this.hist.shift();
    const obs = stack(this.hist);
    const a = await this.net.run({ obs: { data: obs, dims: [1, obs.length] } });
    this.last = Float32Array.from(a.subarray(0, this.act.length));
    this.lastFrame = f; this.lastAction = this.last;
    const target = Float64Array.from(this.default);
    this.act.forEach((j, k) => { target[j] = f32(this.default[j] + f32(this.last[k] * this.c.actions.scale)); });
    return target;
  }
}

// ---------------------------------------------------------------------------------------------- 703
interface PhaseCfg {
  num_actions: number; num_include_obs_steps: number;
  command_obs_scale: number[]; observation_scale_vector: number[]; observation_clip: number;
  policy_action_clip: number; action_scale: number[]; default_joint_q: number[]; joint_kp: number[]; joint_kd: number[];
  unobserved_joint_indices: number[]; arm_joint_indices: number[]; phase_lock_arm_joint_q: number[];
  command_scale_low: number[]; yaw_sensitivity_coef: number;
}

export class H2PhaseWalkDriver extends H2FwBase {
  needsCommand = true;
  private readonly c: PhaseCfg;
  private readonly obsJ: number[];
  private readonly na: number;
  private hist: Float32Array[] = [];
  private last: Float32Array;
  private cmd = new Float32Array(3);
  private t = 0;
  private armFrom: number[] = [];
  private headFrom = [0, 0];
  /** backwards speed limit of UpdateRemoteCommand (not in the config) */
  static readonly BACK_MAX = -0.35;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, readonly net: OnnxSession) {
    super(cfg, spec, eng);
    const c = this.c = this.h.cfg as unknown as PhaseCfg;
    this.na = c.num_actions;
    this.obsJ = c.default_joint_q.map((_, i) => i).filter((i) => !c.unobserved_joint_indices.includes(i));
    this.setGains(c.default_joint_q, c.joint_kp, c.joint_kd);
    this.setHead(0, 40, 1);
    this.last = new Float32Array(this.na);
    this.stackDepth = c.num_include_obs_steps;
    const n = this.obsJ.length;
    this.frameLayout = [["gyro", 3], ["projected_gravity", 3], ["cmd", 3], ["q-default", n], ["dq", n],
      ["last_action", this.na], ["gait_cmd", 4], ["phase", 2]];
    this.actJointNames = this.names.slice(0, this.na);
    const m = c.command_scale_low;
    this.velRange = [H2PhaseWalkDriver.BACK_MAX, m[0], -m[1], m[1], -m[2], m[2]];
  }

  override reset() {
    super.reset();
    this.cmd.fill(0); this.last.fill(0); this.t = 0;
    const [q] = this.readQ();
    this.armFrom = this.c.arm_joint_indices.map((j) => q[j]);
    this.headFrom = [q[29], q[30]];
    this.hist = Array(this.stackDepth).fill(this.frame());
  }

  private frame(): Float32Array {
    const [q, dq] = this.readQ(), c = this.c, n = this.obsJ.length, sv = c.observation_scale_vector;
    const f = new Float32Array(9 + 2 * n + this.na + 6);
    f.set(this.gyro(), 0); f.set(this.gravity(), 3);
    for (let i = 0; i < 3; i++) f[6 + i] = this.cmd[i] * c.command_obs_scale[i];
    this.obsJ.forEach((j, k) => { f[9 + k] = q[j] - c.default_joint_q[j]; f[9 + n + k] = dq[j]; });
    f.set(this.last, 9 + 2 * n);
    // gait command (4, scale 0) + phase (2): 0 unless the Start toggle engages the phase gait
    for (let i = 0; i < f.length; i++) f[i] = clip(f[i] * sv[i], -c.observation_clip, c.observation_clip);
    return f;
  }

  async step(command: Command): Promise<Float64Array> {
    const c = this.c, m = c.command_scale_low;
    // UpdateRemoteCommand (capture c703): vx in [BACK_MAX, max], vy, wz clamped; the yaw rate is scaled down with the
    // forward speed, wz·(1 − |vx| / yaw_sensitivity_coef). No ramp.
    const vx = clip(command[0], H2PhaseWalkDriver.BACK_MAX, m[0]);
    this.cmd[0] = vx; this.cmd[1] = clip(command[1], -m[1], m[1]);
    this.cmd[2] = f32(clip(command[2], -m[2], m[2]) * Math.max(1 - Math.abs(vx) / c.yaw_sensitivity_coef, 0));
    const f = this.frame();
    this.hist.push(f); this.hist.shift();
    const obs = stack(this.hist);
    const a = await this.net.run({ obs: { data: obs, dims: [1, obs.length] } });
    this.last = Float32Array.from(a.subarray(0, this.na), (v) => clip(v, -c.policy_action_clip, c.policy_action_clip));
    this.lastFrame = f; this.lastAction = this.last;
    this.t += 0.02;
    const target = Float64Array.from(this.default);
    for (let j = 0; j < this.na; j++) target[j] = f32(c.default_joint_q[j] + f32(this.last[j] * c.action_scale[j]));
    // arms → locked pose (≈0.5 s on the robot), head → 0 over 2 s
    const s = Math.min(this.t / 0.5, 1), e = s * s * (3 - 2 * s);
    c.arm_joint_indices.forEach((j, k) => { target[j] = this.armFrom[k] + e * (c.phase_lock_arm_joint_q[k] - this.armFrom[k]); });
    const hs = Math.max(1 - this.t / 2, 0);
    target[29] = this.headFrom[0] * hs; target[30] = this.headFrom[1] * hs;
    return target;
  }
}

// ---------------------------------------------------------------------------------------------- factory
export async function makeH2FwDriver(cfg: EvalConfig, spec: RobotSpec, eng: Engine): Promise<BaseDriver> {
  const h = h2fw(cfg);
  const url = (p: string) => assetUrl(p).replace(/\.mnn$/, ".onnx");
  const net = await OnnxSession.load(url(cfg.policy.path));
  const aux: Nets = {};
  for (const [role, p] of Object.entries(h.aux_models ?? {})) if (p) aux[role] = await OnnxSession.load(url(p));
  const files: Record<string, Traj> = {};
  for (const [role, p] of Object.entries(h.aux_files ?? {})) if (p) files[role] = await loadTraj(p);
  switch (h.obs_scheme) {
    case "hybrid_walk": return new H2HybridWalkDriver(cfg, spec, eng, net);
    case "phase_walk": return new H2PhaseWalkDriver(cfg, spec, eng, net);
  }
  void aux; void files;
  throw new Error(`${cfg.name}: unknown h2 obs_scheme '${h.obs_scheme}'`);
}
