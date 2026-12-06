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
 *  walk_new     701 dual-IMU 84-value stick walker; traj_loco 504 latent/path stick walker + velocity estimator.
 *  mimic_playback  502/503/550/1100 clip libraries; getup 802 / liedown 803 floor transitions.
 *  beyond_mimic 100 embedded-reference API motions, run on the h2_bm model (training armature); teleop_moe 515
 *               HumanTeleop without a stream (default-trajectory latent, nearest-expert decoder).
 *  pose         2 Protection, 3 Sit, 4 FixStand, 1101 ReadyBox.
 */
import { clip, matFromWxyz, matTVec } from "../math";
import type { Command, EvalConfig, RobotSpec } from "../types";
import type { Engine } from "../../sim/engine";
import { OnnxSession } from "../policy";
import { assetUrl, loadTraj } from "../assets";
import { BaseDriver } from "./base";
import { TwistGen } from "./g1_vq";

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
    this.hist = [];                       // filled with the entry frame at the first tick (after a hand-over too)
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
    if (!this.hist.length) this.hist = Array(this.stackDepth).fill(f);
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
  command_scale_low: number[]; yaw_sensitivity_coef: number; base_gait_f: number; gait_phi_offset: number[];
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
  private phaseOn = false;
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
    this.phaseOn = !!this.h.phase_start;
    this.hist = [];
  }

  override remoteCombos(): string[] { return ["Start"]; }
  override remote(combo: string) { if (combo === "Start") { this.phaseOn = !this.phaseOn; this.t = 0; } }

  private frame(): Float32Array {
    const [q, dq] = this.readQ(), c = this.c, n = this.obsJ.length, sv = c.observation_scale_vector;
    const f = new Float32Array(9 + 2 * n + this.na + 6);
    f.set(this.gyro(), 0); f.set(this.gravity(), 3);
    for (let i = 0; i < 3; i++) f[6 + i] = this.cmd[i] * c.command_obs_scale[i];
    this.obsJ.forEach((j, k) => { f[9 + k] = q[j] - c.default_joint_q[j]; f[9 + n + k] = dq[j]; });
    f.set(this.last, 9 + 2 * n);
    // gait command (4, scale 0) + the two leg phases (Start toggles these on)
    if (this.phaseOn) {
      const off = c.gait_phi_offset, f0 = c.base_gait_f;
      f[f.length - 2] = Math.sin(2 * Math.PI * (this.t * f0 + off[0]));
      f[f.length - 1] = Math.sin(2 * Math.PI * (this.t * f0 + off[1]));
    }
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
    if (!this.hist.length) {              // entry: history = the entry frame, arm / head transitions start here
      this.hist = Array(this.stackDepth).fill(f);
      const [q] = this.readQ();
      this.armFrom = c.arm_joint_indices.map((j) => q[j]);
      this.headFrom = [q[29], q[30]];
    }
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

// ---------------------------------------------------------------------------------------------- 701
interface WalkNewCfg {
  num_obs: number; memory_size: number; use_torso_imu: boolean; vel_range: number[]; angular_coupling_strength: number;
  default_dof_pos: number[]; output_scale: number[]; action_scale: number; action_joint_idx: number[];
  kp: number[]; kd: number[];
}

/** 701 WalkNew: two IMU frames (secondary/torso first, pelvis second), command, 23 q/dq/last-action blocks. */
export class H2WalkNewDriver extends H2FwBase {
  needsCommand = true;
  private readonly c: WalkNewCfg;
  private hist: Float32Array[] = [];
  private last: Float32Array;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, readonly net: OnnxSession) {
    super(cfg, spec, eng);
    const c = this.c = this.h.cfg as unknown as WalkNewCfg;
    this.setGains(c.default_dof_pos, c.kp, c.kd);
    this.setHead(0, 40, 1);
    this.last = new Float32Array(c.action_joint_idx.length);
    this.stackDepth = c.memory_size;
    const n = c.action_joint_idx.length;
    this.frameLayout = [["torso_gyro", 3], ["torso_gravity", 3], ["pelvis_gyro", 3], ["pelvis_gravity", 3],
      ["cmd", 3], ["q-default", n], ["dq", n], ["last_action", n]];
    this.actJointNames = c.action_joint_idx.map((j) => this.names[j]);
    const vr = c.vel_range;
    this.velRange = [-vr[1], vr[1], -vr[3], vr[3], -vr[5], vr[5]];   // symmetric stick scale (backward: see frame)
  }

  override reset() {
    super.reset();
    this.hist = []; this.last.fill(0);
  }

  private frame(command: Command): Float32Array {
    const c = this.c, [q, dq] = this.readQ(), n = c.action_joint_idx.length;
    const f = new Float32Array(c.num_obs), tq = this.eng.sensorData("secondary_imu_quat");
    f.set(this.eng.sensorData("secondary_imu_gyro"), 0);
    f.set(matTVec(matFromWxyz(tq), [0, 0, -1]), 3);
    f.set(this.gyro(), 6); f.set(this.gravity(), 9);
    // stick → command (bench captures r701 / r701b, remote on rt/wirelesscontroller; the loco-API SetVelocity is
    // ignored by this state): vx = ly·vr[1] forward, |ly|·vr[0] backward; vy = −lx·vr[3]; wz = −rx·vr[5]·(1 − c·n),
    // n = min(|(vx, vy)| / |(vr[1], vr[3])|, 1), c = angular_coupling_strength. No dead zone, no ramp. The web command
    // is stick × the positive maxima (velRange), so the stick is recovered first.
    const vr = c.vel_range, sx = clip(command[0] / vr[1], -1, 1), sy = clip(command[1] / vr[3], -1, 1);
    const sw = clip(command[2] / vr[5], -1, 1);
    const vx = sx >= 0 ? sx * vr[1] : -sx * vr[0], vy = sy * vr[3];
    const cpl = Math.min(Math.hypot(vx, vy) / Math.hypot(vr[1], vr[3]), 1);
    f[12] = vx; f[13] = vy; f[14] = f32(sw * vr[5] * (1 - c.angular_coupling_strength * cpl));
    c.action_joint_idx.forEach((j, k) => {
      f[15 + k] = q[j] - c.default_dof_pos[j]; f[15 + n + k] = dq[j];
    });
    f.set(this.last, 15 + 2 * n);
    return f;
  }

  async step(command: Command): Promise<Float64Array> {
    const c = this.c, f = this.frame(command);
    if (!this.hist.length) this.hist = Array(this.stackDepth).fill(f);
    this.hist.push(f); this.hist.shift();
    const obs = stack(this.hist), input = this.net.inputNames[0];
    const a = await this.net.run({ [input]: { data: obs, dims: [1, this.stackDepth, c.num_obs] } });
    this.last = Float32Array.from(a.subarray(0, c.action_joint_idx.length));
    this.lastFrame = f; this.lastAction = this.last;
    const target = Float64Array.from(this.default);
    c.action_joint_idx.forEach((j, k) => {
      target[j] = f32(c.default_dof_pos[j] + f32(this.last[k] * c.action_scale * c.output_scale[k]));
    });
    return target;
  }
}

// ---------------------------------------------------------------------------------------------- mimic family
/** Rotation helpers (row-major 3×3). */
type M3 = number[];
const mmul = (a: M3, b: M3): M3 => {
  const o = new Array(9).fill(0);
  for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) for (let k = 0; k < 3; k++) o[3 * i + j] += a[3 * i + k] * b[3 * k + j];
  return o;
};
const mT = (a: M3): M3 => [a[0], a[3], a[6], a[1], a[4], a[7], a[2], a[5], a[8]];
const rz = (a: number): M3 => { const c = Math.cos(a), s = Math.sin(a); return [c, -s, 0, s, c, 0, 0, 0, 1]; };
const qmat = (q: ArrayLike<number>): M3 => Array.from(matFromWxyz(q));
const qyaw = (q: ArrayLike<number>) => Math.atan2(2 * (q[0] * q[3] + q[1] * q[2]), 1 - 2 * (q[2] * q[2] + q[3] * q[3]));
const qmulc = (a: ArrayLike<number>, b: ArrayLike<number>): number[] => {       // a ⊗ conj(b)
  const [w1, x1, y1, z1] = [a[0], a[1], a[2], a[3]], [w2, x2, y2, z2] = [b[0], -b[1], -b[2], -b[3]];
  return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
          w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2];
};
const smooth = (x: number) => { const t = clip(x, 0, 1); return t * t * (3 - 2 * t); };

interface MimicCfg {
  num_include_obs_steps: number; observation_scale_angular_vel: number; observation_scale_dof_pos: number;
  observation_scale_dof_vel: number; observation_clip: number; action_scale: number[];
  default_joint_q: number[]; joint_kp: number[]; joint_kd: number[];
  fixed_joint_indices: number[]; unobserved_joint_indices: number[];
}
/** FsmPassive's damping row as rt/lowcmd carries it (kp 0): legs 5, ankles 0.2, waist 5 / 0.5 / 0.5, shoulder
 * pitch / roll 5, shoulder yaw 0.01, elbow 0.2, wrists 0.01, head 5 (bench capture m803 after the lie-down). */
export const H2_PASSIVE_KD = [5, 5, 5, 5, 0.2, 0.2, 5, 5, 5, 5, 0.2, 0.2, 5, 0.5, 0.5,
  5, 5, 0.01, 0.2, 0.01, 0.01, 0.01, 5, 5, 0.01, 0.2, 0.01, 0.01, 0.01, 5, 5];

/** The HumanMimic core every "mimic" state shares (FsmHumanMimic and subclasses, FsmHumanMimicGlobal): MNN decoder
 * net with inputs p_obs (10 × 75, oldest first, the entry frame ×10 at start) and cmd (73), output act (23).
 *   frame 75 = [gyro·0.2, projected gravity, (q − default)[observed 23], dq·0.05, previous raw act]
 *   cmd 73   = [VQ latent 64 = columns 0..63 of the clip row, root position error 3 (0 when masked),
 *               root rotation error 6 = Rz(ψ)ᵀ·(A·R_ref·Rᵀ)·Rz(ψ) as m00 m01 m10 m11 m20 m21]
 *              R = robot IMU, ψ its yaw, R_ref = clip row columns 67..70 (quat wxyz),
 *              A = Rz(yaw(q₀ ⊗ conj(q_ref₀))) recorded when the clip starts (RecordRootPoseDelta)
 *   target   = default_joint_q + act·action_scale on the 23 non-fixed joints.
 * All of it verified tick-exact against bench captures (m803 lie-down / get-up, r550 dance). */
abstract class H2MimicBase extends H2FwBase {
  protected readonly m: MimicCfg;
  protected readonly obsJ: number[];
  protected readonly fixed: number[];
  protected hist: Float32Array[] = [];
  protected last: Float32Array;
  protected obsStack: Float32Array = new Float32Array(0);
  protected align: M3 = rz(0);
  private refP0 = [0, 0, 0];
  private refOrigin = [0, 0];

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, readonly nets: Nets, readonly files: Record<string, Traj>) {
    super(cfg, spec, eng);
    const m = this.m = this.h.cfg as unknown as MimicCfg;
    this.fixed = m.fixed_joint_indices;
    this.obsJ = m.default_joint_q.map((_, i) => i).filter((i) => !m.unobserved_joint_indices.includes(i));
    this.setGains(m.default_joint_q, m.joint_kp, m.joint_kd);
    this.setHead(0, 160, 4);
    this.last = new Float32Array(this.obsJ.length);
    this.stackDepth = m.num_include_obs_steps;
    const n = this.obsJ.length;
    this.frameLayout = [["gyro·0.2", 3], ["projected_gravity", 3], ["q-default", n], ["dq·0.05", n], ["last_action", n]];
    this.actJointNames = this.obsJ.map((j) => this.names[j]);
  }

  protected row(t: Traj, k: number): Float32Array {
    const r = Math.min(Math.max(k, 0), t.nRows - 1);
    return t.data.subarray(r * t.nCols, (r + 1) * t.nCols);
  }

  protected mimicFrame(): Float32Array {
    const [q, dq] = this.readQ(), m = this.m, n = this.obsJ.length;
    const f = new Float32Array(6 + 3 * n), w = this.gyro(), g = this.gravity();
    for (let i = 0; i < 3; i++) { f[i] = w[i] * m.observation_scale_angular_vel; f[3 + i] = g[i]; }
    this.obsJ.forEach((j, k) => {
      f[6 + k] = (q[j] - m.default_joint_q[j]) * m.observation_scale_dof_pos;
      f[6 + n + k] = dq[j] * m.observation_scale_dof_vel;
    });
    f.set(this.last, 6 + 2 * n);
    for (let i = 0; i < f.length; i++) f[i] = clip(f[i], -m.observation_clip, m.observation_clip);
    return f;
  }

  /** RecordRootPoseDelta: heading alignment of the clip to the robot, from the clip row the playback starts at */
  protected recordAlign(refRow: Float32Array) {
    this.align = refRow.length >= 71 ? rz(qyaw(qmulc(this.baseQuat(), refRow.subarray(67, 71)))) : rz(0);
    this.refP0 = refRow.length >= 67 ? Array.from(refRow.subarray(64, 67)) : [0, 0, 0];
    this.refOrigin = [this.eng.qpos[this.bqp], this.eng.qpos[this.bqp + 1]];
  }

  /** cmd = latent + root position error + root rotation error. Public global clips also carry reference head /
   * wrist columns after the task pose; those are joint targets, not part of the network's cmd. */
  protected cmdVec(refRow: Float32Array, maskPos = true, maxErr = 1, minErr = 0): Float32Array {
    const c = new Float32Array(73);
    c.set(refRow.subarray(0, 64), 0);
    if (refRow.length < 71) { c.set([1, 0, 0, 1, 0, 0], 67); return c; }
    if (!maskPos) {
      const d = refRow.subarray(64, 67), a = this.align;
      const v = [d[0] - this.refP0[0], d[1] - this.refP0[1], d[2] - this.refP0[2]];
      const wx = a[0] * v[0] + a[1] * v[1] + a[2] * v[2] + this.refOrigin[0] - this.eng.qpos[this.bqp];
      const wy = a[3] * v[0] + a[4] * v[1] + a[5] * v[2] + this.refOrigin[1] - this.eng.qpos[this.bqp + 1];
      const y = qyaw(this.baseQuat()), cy = Math.cos(y), sy = Math.sin(y);
      let ex = clip(cy * wx + sy * wy, -maxErr, maxErr), ey = clip(-sy * wx + cy * wy, -maxErr, maxErr);
      if (Math.abs(ex) <= minErr && Math.abs(ey) <= minErr) { ex = 0; ey = 0; }
      c[64] = ex; c[65] = ey;
    }
    const q = this.baseQuat(), R = qmat(q), Y = rz(qyaw(q));
    const e = mmul(mT(Y), mmul(mmul(this.align, qmat(refRow.subarray(67, 71))), mmul(mT(R), Y)));
    c[67] = e[0]; c[68] = e[1]; c[69] = e[3]; c[70] = e[4]; c[71] = e[6]; c[72] = e[7];
    return c;
  }

  /** one inference: history push, net, raw act kept for the next frame */
  protected async infer(net: OnnxSession, cmd: Float32Array): Promise<Float32Array> {
    const f = this.mimicFrame();
    if (!this.hist.length) this.hist = Array(this.stackDepth).fill(f);
    this.hist.push(f); this.hist.shift();
    const pObs = this.obsStack = stack(this.hist);
    const out = await net.run({ p_obs: { data: pObs, dims: [1, this.stackDepth, f.length] },
                                cmd: { data: cmd, dims: [1, cmd.length] } });
    this.last = Float32Array.from(out.subarray(0, this.obsJ.length));
    this.lastFrame = f; this.lastAction = this.last;
    return this.last;
  }

  /** default + act·scale on the policy joints; the rest keeps `base` */
  protected actTarget(act: Float32Array, base: Float64Array): Float64Array {
    const t = Float64Array.from(base), m = this.m;
    this.obsJ.forEach((j, k) => { t[j] = f32(m.default_joint_q[j] + f32(act[k] * m.action_scale[j])); });
    return t;
  }

  protected passive() { this.kp.fill(0); this.kd.set(H2_PASSIVE_KD); }
  protected gains(headKp = 160, headKd = 4) {
    const m = this.m;
    for (let i = 0; i < m.joint_kp.length; i++) { this.kp[i] = m.joint_kp[i]; this.kd[i] = m.joint_kd[i]; }
    for (const j of [29, 30]) { this.kp[j] = headKp; this.kd[j] = headKd; }
  }
}

interface TrajLocoCfg extends MimicCfg {
  anchor_motion_latent: number[]; twist_max_v: number[]; twist_max_av: number[]; twist_low_acc_v_pts: number[];
  twist_deadzone: number[]; back_v_max: number; omega_drop_scale: number; ema_alpha: number;
  num_path_points: number; dt_path_points: number; stand_adjust_thresh: [number, number];
  should_stop_thresh: [number, number]; stand_adjust_time: number;
}

/** 504 TrajLoco: the 75-value mimic history plus a 163-value latent/path command and a velocity estimator. */
export class H2TrajLocoDriver extends H2MimicBase {
  needsCommand = true;
  private readonly tw: TwistGen;
  private readonly anchor: Float32Array;
  private odom = [0, 0];
  private ticks = 0;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, nets: Nets, files: Record<string, Traj>) {
    super(cfg, spec, eng, nets, files);
    const t = this.h.cfg as unknown as TrajLocoCfg, mv = t.twist_max_v.slice(3, 6);
    this.tw = new TwistGen({ max_v: mv, max_acc: t.twist_max_av.slice(3, 6),
      low_acc_pts: t.twist_low_acc_v_pts.slice(2, 4) as [number, number], deadzone: t.twist_deadzone,
      back_v_max: t.back_v_max, omega_drop_scale: t.omega_drop_scale, ema_alpha: t.ema_alpha,
      num_path_points: t.num_path_points, dt_path_points: t.dt_path_points });
    this.anchor = Float32Array.from(t.anchor_motion_latent);
    this.velRange = [-t.back_v_max, mv[0], -mv[1], mv[1], -mv[2], mv[2]];
  }

  override reset() {
    super.reset(); this.gains();
    this.hist = []; this.last.fill(0); this.odom = [0, 0]; this.ticks = 0; this.done = false;
  }

  async step(command: Command): Promise<Float64Array> {
    const tw = this.tw, vr = this.velRange!, mv = tw.c.max_v;
    const bq = this.baseQuat(), yaw = qyaw(bq), cy = Math.cos(yaw), sy = Math.sin(yaw);
    if (!this.ticks) { tw.reset(yaw); this.odom = [0, 0]; }
    const stick = [clip(command[0], vr[0], vr[1]) / mv[0], clip(command[1], vr[2], vr[3]) / mv[1],
      clip(command[2], vr[4], vr[5]) / mv[2]];
    const path = tw.update(stick), n = path.length, cmd = new Float32Array(64 + 9 * (n + 1));
    cmd.set(this.anchor, 0);
    const R = matFromWxyz(bq);
    for (let i = 0; i < n; i++) {
      const dx = path[i][0] - this.odom[0], dy = path[i][1] - this.odom[1], lim = 5 * (0.02 + i * tw.c.dt_path_points);
      const ct = Math.cos(path[i][2]), st = Math.sin(path[i][2]), rot: number[] = [];
      for (let r = 0; r < 3; r++) rot.push(R[r] * ct + R[3 + r] * st, -R[r] * st + R[3 + r] * ct);
      cmd.set([clip(cy * dx + sy * dy, -lim, lim), clip(-sy * dx + cy * dy, -lim, lim), 0, ...rot], 64 + 9 * i);
    }
    cmd.set(cmd.slice(64, 73), 64 + 9 * n);
    const act = await this.infer(this.nets.main, cmd);
    if (Math.hypot(tw.v[0], tw.v[1], tw.v[2]) <= 0) this.odom = [tw.pose[0], tw.pose[1]];
    else if (this.nets.estimator) {
      const e = await this.nets.estimator.run({ p_obs: { data: this.obsStack, dims: [1, this.stackDepth, 75] },
        cmd: { data: new Float32Array([0.5]), dims: [1, 1] } });
      const ex = clip(e[0], -8, 8), ey = clip(e[1], -8, 8), wx = ex * cy - ey * sy, wy = ex * sy + ey * cy;
      if (Math.abs(wx) > 0.01) this.odom[0] += 0.02 * wx;
      if (Math.abs(wy) > 0.01) this.odom[1] += 0.02 * wy;
    }
    this.ticks++;
    return this.actTarget(act, Float64Array.from(this.default));
  }
}

interface PlaybackMotion {
  file: string; net?: string; combo?: string; api?: number;
  start?: number; end?: number; fps?: number; mask_root_pos?: boolean;
  /** the clip ends on the floor (502 front_get_down): hold its last row until the get-up combo */
  down?: boolean;
}
/** 502 idle: the stick-driven free-walk decoder instead of a clip replay (lambda#4 of initializeNetAndFunc) */
interface IdleWalkCfg {
  net: string; rot_deg: number; bias: number[]; max: number[]; min_vx: number;
  cutoff_hz: number; step: number; min_v: number[]; min_w: number; offset: number[];
}
interface PlaybackCfg {
  stance?: string; stance_net?: string; stance_mask_root_pos?: boolean;
  idle_walk?: IdleWalkCfg;
  /** follow the clips' wrist columns although the config masks them (502: mask_wrist true leaves the open hands
   * flat-palmed, which looks like claws on this model) */
  ref_wrists?: boolean;
  getup?: { front: string; back: string; combo: string; fps?: number };
  motions: PlaybackMotion[]; auto_play?: boolean; done_on_end?: boolean; maneuver?: boolean;
}

/** Shared 50 Hz clip player for FsmHumanMimicGlobal and the other 73-column-command mimic states. A pack can idle
 * on stance and wait for remote/API motions, play one motion and hold its last row, or chain a whole library. */
export class H2MimicPlaybackDriver extends H2MimicBase {
  clipDriven = true;
  private readonly p: PlaybackCfg;
  private current = -1;
  private k = 0;
  private playing = false;
  private initialized = false;
  private pending: number | null = null;
  private q0 = new Float64Array(31);
  private head = [0, 0];
  // idle free walk (502): filtered / ramped stick command, shoulder offset ramp
  private lp = [0, 0, 0];
  private vel = [0, 0, 0];
  private offs = 0;
  private lying = false;           // a `down` clip finished: hold its last row until get-up
  private downAt = 0;              // tick the robot reached the floor (get-up allowed 2 s later)
  private tick = 0;
  private getupMotions: PlaybackMotion[] = [];

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, nets: Nets, files: Record<string, Traj>) {
    super(cfg, spec, eng, nets, files);
    this.p = this.h.playback as PlaybackCfg;
    this.maneuver = !!this.p.maneuver;
    const w = this.p.idle_walk;
    if (w) {
      this.needsCommand = true;
      this.velRange = [w.min_vx, w.max[0], -w.max[1], w.max[1], -w.max[2], w.max[2]];
    }
    if (this.p.getup) {
      const g = this.p.getup;
      this.getupMotions = [g.front, g.back].map((file) => ({ file, fps: g.fps ?? 50, mask_root_pos: true }));
    }
  }

  override remoteCombos(): string[] {
    return [...new Set([...this.p.motions.flatMap((m) => [...(m.combo ? [m.combo] : []),
      ...(m.api !== undefined ? [`api:${m.api}`] : [])]), ...(this.p.getup ? [this.p.getup.combo] : [])])];
  }

  override remote(combo: string) {
    if (this.p.getup && combo === this.p.getup.combo) {
      // firmware: only once the robot has been on the floor for 2 s; the clip by lying side (gravity x < 0 = back)
      if (this.lying && this.tick - this.downAt >= 100) this.pending = this.gravity()[0] < 0 ? -3 : -2;
      return;
    }
    const i = this.p.motions.findIndex((m) => m.combo === combo || (m.api !== undefined && combo === `api:${m.api}`));
    if (i >= 0 && !this.playing && !this.lying) this.pending = i;
  }

  private wrist = new Float64Array(6);
  /** Wrist (fixed joint) targets. The firmware commands the clip's wrist columns when it uses them (r550) and 0
   * otherwise (m550, m1100, t515, m803 lowcmd) — not the entry pose. With `ref_wrists` (a web choice) the change
   * between clip and idle is smoothed (τ 0.15 s) instead of jumping. */
  private wristTo(base: Float64Array, ref: Float32Array | null) {
    const a = this.p.ref_wrists ? 1 - Math.exp(-0.02 / 0.15) : 1;
    for (let i = 0; i < 6; i++) {
      this.wrist[i] += a * ((ref ? ref[i] : 0) - this.wrist[i]);
      base[this.fixed[i]] = this.wrist[i];
    }
  }

  private motion(i: number): PlaybackMotion { return i <= -2 ? this.getupMotions[-2 - i] : this.p.motions[i]; }

  override reset() {
    super.reset();
    this.gains();
    this.hist = []; this.last.fill(0); this.done = false;
    this.current = this.p.stance ? -1 : 0;
    this.playing = !this.p.stance; this.initialized = false; this.pending = null;
    this.lp = [0, 0, 0]; this.vel = [0, 0, 0]; this.offs = 0; this.lying = false; this.tick = 0;
    this.wrist = Float64Array.from(this.fixed, (j) => this.readQ()[0][j]);   // smooth from where they are
  }

  private motionRows(m: PlaybackMotion): [number, number] {
    const t = this.files[m.file], fps = m.fps ?? 50;
    const first = Math.max(0, Math.min(t.nRows - 1, Math.round((m.start ?? 0) * fps)));
    const last = m.end && m.end > 0 ? Math.max(first, Math.min(t.nRows - 1, Math.round(m.end * fps))) : t.nRows - 1;
    return [first, last];
  }

  private selectMotion(i: number) {
    const m = this.motion(i);
    this.current = i; this.k = this.motionRows(m)[0]; this.playing = true;
    this.q0 = Float64Array.from(this.readQ()[0]);
    this.head = [this.q0[29], this.q0[30]];
    this.recordAlign(this.row(this.files[m.file], this.k));
  }

  private selectStance() {
    this.current = -1; this.playing = false;
    const t = this.files[this.p.stance!];
    this.q0 = Float64Array.from(this.readQ()[0]);
    this.head = [this.q0[29], this.q0[30]];
    this.recordAlign(this.row(t, 0));
  }

  /** 502 idle: free-walk decoder on cmd 76 = [latent of the default traj's last row (64), rotated stick velocity +
   * bias (3), position error 0 (3), identity rotation 1 0 0 1 0 0 (6)]. Sticks: × loco_params, 0.6 Hz low-pass,
   * ramp twist_decay_step per tick, below min_valid_* -> 0, vx ≥ min_linx_v. */
  private async idleWalk(w: IdleWalkCfg, command: Command): Promise<Float64Array> {
    const want = [clip(command[0], w.min_vx, w.max[0]), clip(command[1], -w.max[1], w.max[1]),
      clip(command[2], -w.max[2], w.max[2])];
    const a = 1 - Math.exp(-2 * Math.PI * w.cutoff_hz * 0.02);
    for (let i = 0; i < 3; i++) {
      this.lp[i] += a * (want[i] - this.lp[i]);
      this.vel[i] += clip(this.lp[i] - this.vel[i], -w.step, w.step);
    }
    let [vx, vy, wz] = this.vel;
    if (Math.hypot(vx, vy) < Math.hypot(w.min_v[0], w.min_v[1]) && Math.abs(wz) < w.min_w &&
        Math.hypot(...want) === 0) { vx = 0; vy = 0; wz = 0; }
    const r = w.rot_deg * Math.PI / 180, c = Math.cos(r), s = Math.sin(r);
    const t = this.files[this.p.stance!], last = this.row(t, t.nRows - 1);
    const cmd = new Float32Array(76);
    cmd.set(last.subarray(0, 64), 0);
    cmd.set([f32(c * vx - s * vy + w.bias[0]), f32(s * vx + c * vy + (w.bias[1] ?? 0)), f32(wz + (w.bias[2] ?? 0))], 64);
    cmd.set([1, 0, 0, 1, 0, 0], 70);
    const act = await this.infer(this.nets[w.net] ?? this.nets.main, cmd);
    const base = Float64Array.from(this.default);
    this.wristTo(base, null);
    const target = this.actTarget(act, base);
    this.offs = Math.min(1, this.offs + 0.02);           // joint_offset_at_adapt_walk ramps in over 1 s
    w.offset.forEach((o, j) => { if (o) target[j] += this.offs * o; });
    return target;
  }

  async step(command: Command = [0, 0, 0]): Promise<Float64Array> {
    this.tick++;
    if (!this.initialized) {
      this.initialized = true;
      if (this.current === -1) this.selectStance(); else this.selectMotion(this.current);
    }
    if (this.pending !== null) {
      const i = this.pending; this.pending = null; this.lying = false; this.offs = 0; this.selectMotion(i);
    }
    if (this.current === -1 && this.p.idle_walk && !this.lying) return this.idleWalk(this.p.idle_walk, command);
    const stance = this.current === -1, m = stance ? null : this.motion(this.current);
    const t = this.files[stance ? this.p.stance! : m!.file];
    const last = stance ? 0 : this.motionRows(m!)[1];
    this.k = Math.min(this.k, last);
    const ref = this.row(t, this.k);
    const netRole = stance ? this.p.stance_net : m!.net;
    const net = this.nets[netRole || "main"] ?? this.nets.main;
    const cmd = this.cmdVec(ref, stance ? !!this.p.stance_mask_root_pos : m!.mask_root_pos !== false,
      (this.h.cfg.max_root_pos_error as number | undefined) ?? 1,
      (this.h.cfg.min_root_pos_error as number | undefined) ?? 0);
    const act = await this.infer(net, cmd);
    const base = Float64Array.from(this.default);
    const c = this.h.cfg as unknown as { mask_wrist?: boolean; head_pitch_positive_scale?: number;
      head_pitch_scale?: number; head_yaw_scale?: number; head_smooth_process?: number };
    // wrists: the clip's columns 73..78 unless masked (502: the web follows them anyway, `ref_wrists`), else 0
    this.wristTo(base, ref.length >= 79 && (!c.mask_wrist || (this.p.ref_wrists && !stance)) ? ref.subarray(73, 79) : null);
    const target = this.actTarget(act, base);

    if (ref.length >= 79) {
      const hp = ref[71] * (ref[71] > 0 ? (c.head_pitch_positive_scale ?? 1) : 1) * (c.head_pitch_scale ?? 1);
      const hy = ref[72] * (c.head_yaw_scale ?? 1), tau = c.head_smooth_process ?? 0;
      const a = tau > 0 ? 1 - Math.exp(-0.02 / tau) : 1;
      this.head[0] += a * (hp - this.head[0]); this.head[1] += a * (hy - this.head[1]);
      target[29] = this.head[0]; target[30] = this.head[1];
    }

    if (this.playing && ++this.k > last) {
      if (this.p.auto_play && this.current + 1 < this.p.motions.length) this.selectMotion(this.current + 1);
      else {
        this.playing = false; this.k = last;
        if (m?.down) { this.lying = true; this.downAt = this.tick; }      // stay on the floor, last row held
        else if (this.p.done_on_end && this.current === this.p.motions.length - 1) this.done = true;
        else if (this.p.stance) this.selectStance();
      }
    }
    return target;
  }
}

interface GetupBlock {
  /** clip role per lying side */
  faceup: string; facedown: string;
  /** web start: lying pose (31 joints) + base quat per side, the side this pack starts on */
  start: "faceup" | "facedown"; start_q: Record<string, number[]>; start_quat: Record<string, number[]>;
  pre_ticks: number; blend_ticks: number;
}

/** 802 FsmGetup. Entry: pre_ticks (250) of q_cmd = (1 − n/N)·q_measured + (n/N)·default_joint_q (head kp 40 kd 1),
 * then the get-up clip of the side the robot lies on; its first blend_ticks (30) blend from the joint positions
 * measured at the first clip tick to the policy target with smoothstep(n/29), the wrists stay where they were
 * measured. When the clip ends the scheduler switches to HybridWalk (next_policy). */
export class H2GetupDriver extends H2MimicBase {
  groundStart = true; maneuver = true;
  private readonly g: GetupBlock;
  private pre = 0;
  private clip: Traj | null = null;
  private k = 0;
  private q0: Float64Array = new Float64Array(31);

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, nets: Nets, files: Record<string, Traj>) {
    super(cfg, spec, eng, nets, files);
    this.g = this.h.getup as GetupBlock;
  }

  override reset() {
    const g = this.g, all = Array.from({ length: this.eng.model.nbody }, (_, i) => i).filter((i) => i !== 0);
    this.seat(g.start_q[g.start], g.start_quat[g.start], all, 0.02);
    this.pre = 0; this.k = 0; this.clip = null; this.hist = []; this.last.fill(0); this.done = false;
    this.gains(40, 1);
  }

  async step(): Promise<Float64Array> {
    const g = this.g, m = this.m, [q] = this.readQ();
    if (this.pre <= g.pre_ticks) {                     // InitializeRobot: measured → default
      const a = this.pre / g.pre_ticks, t = new Float64Array(31);
      for (let j = 0; j < 31; j++) t[j] = (1 - a) * q[j] + a * (j < 29 ? m.default_joint_q[j] : 0);
      this.pre++;
      this.lastFrame = this.mimicFrame();
      return t;
    }
    if (!this.clip) {                                  // SelectGetupTrajectory: lying on the back = gravity x < 0
      this.clip = this.files[this.gravity()[0] < 0 ? g.faceup : g.facedown];
      this.recordAlign(this.row(this.clip, 0));
      this.q0 = Float64Array.from(q); this.k = 0;
      this.gains(160, 4);
    }
    const act = await this.infer(this.nets.main, this.cmdVec(this.row(this.clip, this.k)));
    const base = Float64Array.from(this.default);
    for (const j of this.fixed) base[j] = this.q0[j];
    const want = this.actTarget(act, base), e = smooth(this.k / (g.blend_ticks - 1));
    for (const j of this.obsJ) want[j] = this.q0[j] + e * (want[j] - this.q0[j]);
    if (++this.k >= this.clip.nRows) this.done = true;
    return want;
  }
}

interface LiedownBlock { clip: string }

/** 803 FsmLiedown: plays its lie-down clip from standing (no blend), then FsmPassive: kp 0 and the damping row. */
export class H2LiedownDriver extends H2MimicBase {
  maneuver = true;
  private readonly l: LiedownBlock;
  private k = -1;
  private limp = false;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, nets: Nets, files: Record<string, Traj>) {
    super(cfg, spec, eng, nets, files);
    this.l = this.h.liedown as LiedownBlock;
  }

  override reset() {
    this.gains(); this.setStand();
    super.reset();
    this.k = -1; this.hist = []; this.last.fill(0); this.limp = false; this.done = false;
  }
  /** web start: the walker's standing pose (the state is entered from HybridWalk / PhaseWalk on the robot) */
  private setStand() {
    const st = this.h.stand_q as number[] | undefined;
    if (st) for (let i = 0; i < st.length; i++) this.default[i] = st[i];
  }

  override remoteCombos(): string[] { return this.h.getup_policy ? ["Get up"] : []; }
  override remote(combo: string) {
    if (combo === "Get up" && this.limp && this.h.getup_policy) { this.nextPolicy = this.h.getup_policy as string; this.done = true; }
  }
  nextPolicy?: string;

  async step(): Promise<Float64Array> {
    const t = this.files[this.l.clip], [q] = this.readQ();
    if (this.limp) { this.lastFrame = this.mimicFrame(); return Float64Array.from(q); }
    if (this.k < 0) { this.recordAlign(this.row(t, 0)); this.k = 0; this.gains(); }
    const act = await this.infer(this.nets.main, this.cmdVec(this.row(t, this.k)));
    const base = new Float64Array(31);           // wrists 0 (bench m803 lowcmd)
    const want = this.actTarget(act, base);
    if (++this.k >= t.nRows) { this.limp = true; this.passive(); }
    return want;
  }
}

/** 515 HumanTeleop without a teleop stream, as the firmware runs it (bench capture t515, tick-exact): the default
 * trajectory (default.csv) is encoded once at entry into an L2-normalised 64-d latent (config teleop.latent, the
 * firmware's own value); cmd = [latent, root position error 0 (masked), root rotation error vs the default
 * trajectory's root attitude (teleop.ref_quat, w x y z), yaw-aligned at entry]; the router returns one distance per
 * expert and the NEAREST expert (argmin) decodes p_obs (10 × 75, the mimic frame) + cmd into 23 actions; target =
 * default + act. Head kp 30 kd 1, wrists 0. Only the experts the router can pick for this latent ship (teleop.experts
 * maps expert index → net role). */
export class H2TeleopDriver extends H2MimicBase {
  private readonly t: { latent: number[]; ref_quat: number[]; experts: Record<string, string> };
  private readonly refRow: Float32Array;
  private expert = -1;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, nets: Nets, files: Record<string, Traj>) {
    super(cfg, spec, eng, nets, files);
    this.t = this.h.teleop as H2TeleopDriver["t"];
    // a clip row in the mimic layout: latent 0..63, root position 64..66 (unused, masked), root quat w x y z 67..70
    this.refRow = new Float32Array(71);
    this.refRow.set(this.t.latent, 0); this.refRow.set(this.t.ref_quat, 67);
    this.setHead(0, 30, 1);
  }

  override reset() {
    super.reset(); this.gains(30, 1);
    this.hist = []; this.last.fill(0); this.done = false; this.expert = -1;
  }

  async step(): Promise<Float64Array> {
    if (this.expert < 0) this.recordAlign(this.refRow);
    const cmd = this.cmdVec(this.refRow);
    const dist = await this.nets.router.run({ obs: { data: cmd, dims: [1, 73] } });
    let best = 0;
    for (let i = 1; i < dist.length; i++) if (dist[i] < dist[best]) best = i;
    const role = this.t.experts[String(best)];
    if (role) this.expert = best;
    else if (this.expert < 0) this.expert = Number(Object.keys(this.t.experts)[0]);   // nearest expert not shipped
    const act = await this.infer(this.nets[this.t.experts[String(this.expert)]], cmd);
    return this.actTarget(act, Float64Array.from(this.default));
  }
}

interface BeyondMetadata {
  joint_names: string[]; obs_joint_names: string[]; act_joint_names: string[];
  joint_stiffness: number[]; joint_damping: number[]; default_joint_pos: number[]; action_scale: number[];
  total_steps: number; reference_steps?: number | number[];
}
interface BeyondBlock {
  metadata: BeyondMetadata; api_id: number; start: number; end: number; ground_start?: boolean;
  /** "ref" (firmware: open-loop wrists follow the reference) | "zero" (web: wrists held at 0 — the retargeted
   * references roll the forearms the opposite way to the policy's own default pose, which twists the wrist-roll
   * link visibly on this model) */
  wrists?: "ref" | "zero";
}

/** 100 BeyondMimic, the way the firmware runs it (bench captures b123 / b153, MNN I/O of FSM 100). The net embeds
 * its reference motion: per tick one zero-obs query per reference step s (metadata reference_steps: 0, or
 * [0, 5, 10, 20]) at time_step t + s gives the reference joint_pos / joint_vel / body poses; then the real call
 * (its time_step does not affect the actions) with
 *   obs = [ref q(t+s), ref dq(t+s) for each s; motion_anchor_ori_b 6; PELVIS gyro; q − default (obs_joint_names,
 *          default by joint name); dq; last raw action]          -> 148 (31 joints, 1 step) / 326 (4 steps, 23
 *          actions) / 154 (29 joints)
 *   motion_anchor_ori_b = (torso IMU)ᵀ · Rz(δ) · R_ref(body 7) as m00 m01 m10 m11 m20 m21, δ = torso − reference
 *          anchor heading at the first tick (ResetInitR).
 * target = default + action·action_scale on act_joint_names; open-loop joints (wrists, head) follow the reference.
 * Unscaled gyro / dq, pelvis gyro and the yaw alignment were checked against the capture (tick-exact). */
export class H2BeyondDriver extends H2FwBase {
  maneuver = true;
  private readonly b: BeyondBlock;
  private readonly m: BeyondMetadata;
  private readonly aj: number[];
  private readonly obsJ: number[];
  private readonly defBy: Map<string, number>;
  private readonly open: string[];
  private readonly scale: Float64Array;
  private readonly steps: number[];
  private readonly nRef: number;
  private readonly nObs: number;
  private readonly zero: Float32Array;
  private last: Float32Array;
  private tick = 0;
  private needSeat = false;
  private align: M3 | null = null;
  private readonly zeroWrists: boolean;
  /** seat the clip at this heading instead of the reference's (the library starts clips where the robot stands) */
  keepYaw: number | null = null;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, readonly net: OnnxSession) {
    super(cfg, spec, eng);
    this.b = this.h.beyond as BeyondBlock; this.m = this.b.metadata;
    const m = this.m;
    this.open = (this.h.cfg as unknown as { open_loop_joints: string[] }).open_loop_joints;
    this.zeroWrists = (this.b.wrists ?? this.h.wrists) === "zero";
    this.aj = m.act_joint_names.map((n) => this.names.indexOf(n));
    this.obsJ = m.obs_joint_names.map((n) => this.names.indexOf(n));
    this.defBy = new Map(m.joint_names.map((n, i) => [n, m.default_joint_pos[i]]));
    const rs = m.reference_steps ?? 0;
    this.steps = Array.isArray(rs) ? rs.map((x) => Math.round(x)) : [0];
    this.nRef = m.joint_names.length;
    this.nObs = 2 * this.nRef * this.steps.length + 9 + 2 * this.obsJ.length + this.aj.length;
    this.zero = new Float32Array(this.nObs);
    this.last = new Float32Array(this.aj.length);
    // joints the clip does not drive (the 29-joint clips 204-209 have no head) keep the FSM's head hold; without it
    // they had kp 0 and the head hung limp, facing down
    this.setHead(0, 40, 1);
    m.joint_names.forEach((n, i) => {
      const j = this.names.indexOf(n);
      if (j >= 0) { this.default[j] = m.default_joint_pos[i]; this.kp[j] = m.joint_stiffness[i]; this.kd[j] = m.joint_damping[i]; }
    });
    // action_scale follows act_joint_names when it has their length (the 4-step clips), else joint_names
    this.scale = Float64Array.from(m.act_joint_names.map((n, i) =>
      m.action_scale.length === m.act_joint_names.length ? m.action_scale[i] : m.action_scale[m.joint_names.indexOf(n)]));
    this.groundStart = !!this.b.ground_start;
    this.actJointNames = this.aj.map((j) => this.names[j]);
    this.frameLayout = [...this.steps.flatMap((st) => [[`ref_q+${st}`, this.nRef], [`ref_dq+${st}`, this.nRef]] as [string, number][]),
      ["anchor_rot6d", 6], ["pelvis_gyro", 3], ["q-default", this.obsJ.length], ["dq", this.obsJ.length],
      ["last_action", this.aj.length]];
  }

  override reset() {
    super.reset();                    // placeholder; the first step seats the robot in the reference's first frame
    this.last.fill(0); this.tick = this.b.start; this.done = false; this.needSeat = true; this.align = null;
  }

  private isWrist(name: string) { return this.zeroWrists && name.includes("wrist"); }

  private ref(t: number) {
    const ts = { data: new Float32Array([Math.min(t, this.m.total_steps - 1)]), dims: [1, 1] };
    return this.net.runAll({ obs: { data: this.zero, dims: [1, this.nObs] }, time_step: ts });
  }

  async step(): Promise<Float64Array> {
    const m = this.m, t = Math.min(this.tick, this.b.end);
    const refs = [];
    for (const st of this.steps) refs.push(await this.ref(t + st));
    const ref = refs[0], rp = ref.joint_pos;
    if (this.needSeat) {
      const q0 = Float64Array.from(this.default);
      m.joint_names.forEach((name, i) => { const j = this.names.indexOf(name); if (j >= 0) q0[j] = this.isWrist(name) ? 0 : rp[i]; });
      // the library keeps the robot's heading: rotate the reference root (pose and world velocity) about z
      const q = ref.body_quat_w.subarray(0, 4), dy = this.keepYaw === null ? 0 : this.keepYaw - qyaw(q);
      const c = Math.cos(dy / 2), s = Math.sin(dy / 2);
      const qs = [c * q[0] - s * q[3], c * q[1] - s * q[2], c * q[2] + s * q[1], c * q[3] + s * q[0]];
      // ground starts (the get-up clip) lie in their first frame: drop onto every body, not just the feet
      const drop = this.groundStart ? Array.from({ length: this.eng.model.nbody }, (_, i) => i).filter((i) => i !== 0) : this.feet;
      this.seat(q0, qs, drop, 0.002);
      // BeyondMimic resets into the reference STATE: joint velocities, root linear velocity (world) and root angular
      // velocity (world in the net, body-local in the free joint). Starting from rest on a moving frame is out of
      // distribution (offline: 123 falls from rest, completes when seated with velocities).
      const qv = this.eng.qvel;
      m.joint_names.forEach((name, i) => {
        const j = this.names.indexOf(name);
        if (j >= 0 && this.vadr[j] >= 0 && !this.isWrist(name)) qv[this.vadr[j]] = ref.joint_vel[i];
      });
      const Rb = qmat(ref.body_quat_w.subarray(0, 4)), w = ref.body_ang_vel_w.subarray(0, 3), v = ref.body_lin_vel_w;
      const Ry = rz(dy);
      for (let i = 0; i < 3; i++) {
        qv[this.bqv + i] = Ry[3 * i] * v[0] + Ry[3 * i + 1] * v[1] + Ry[3 * i + 2] * v[2];
        qv[this.bqv + 3 + i] = Rb[i] * w[0] + Rb[3 + i] * w[1] + Rb[6 + i] * w[2];   // Rᵀ·ω (body-local: heading-free)
      }
      this.eng.forward();
      this.needSeat = false;
    }
    const Rt = qmat(this.eng.sensorData("secondary_imu_quat")), Ra = qmat(ref.body_quat_w.subarray(7 * 4, 8 * 4));
    if (!this.align) { const yaw = (M: M3) => Math.atan2(M[3], M[0]); this.align = rz(yaw(Rt) - yaw(Ra)); }
    const rot = mmul(mT(Rt), mmul(this.align, Ra));
    const obs = new Float32Array(this.nObs);
    let o = 0;
    for (const r of refs) { obs.set(r.joint_pos.subarray(0, this.nRef), o); obs.set(r.joint_vel.subarray(0, this.nRef), o + this.nRef); o += 2 * this.nRef; }
    obs.set([rot[0], rot[1], rot[3], rot[4], rot[6], rot[7]], o); obs.set(this.gyro(), o + 6); o += 9;
    const [q, dq] = this.readQ(), n = this.obsJ.length;
    this.obsJ.forEach((j, k) => { obs[o + k] = q[j] - (this.defBy.get(this.names[j]) ?? 0); obs[o + n + k] = dq[j]; });
    obs.set(this.last, o + 2 * n);
    const ts0 = { data: new Float32Array([0]), dims: [1, 1] };
    const out = await this.net.runAll({ obs: { data: obs, dims: [1, this.nObs] }, time_step: ts0 });
    this.last = Float32Array.from(out.actions.subarray(0, this.aj.length)); this.lastFrame = obs; this.lastAction = this.last;
    const target = Float64Array.from(this.default);
    this.aj.forEach((j, i) => { target[j] = f32((this.defBy.get(this.names[j]) ?? 0) + f32(this.last[i] * this.scale[i])); });
    for (const name of this.open) {
      const j = this.names.indexOf(name), r = m.joint_names.indexOf(name);
      if (j >= 0 && r >= 0) target[j] = this.isWrist(name) ? 0 : rp[r];
    }
    if (++this.tick > this.b.end) this.done = true;
    return target;
  }
}

interface PoseBlock {
  kind: "fix_stand" | "sit" | "protection" | "ready_box";
  total_time: number; target?: number[]; kp?: number[]; kd?: number[];
}

/** Non-neural firmware states: smooth measured-pose → target transition, then hold. None of them balances (their
 * Run() reads no IMU): open-loop joint PD, gantry states on the robot — the web runs them on the hoist.
 *   2 Protection / 3 Sit (FsmProtection / FsmSit::Init): target 0 on every joint except hip pitch, knee, ankle pitch
 *     (both legs) and, for Protection, elbow (both), shoulder roll / yaw (right = −left); kp 100 kd 5, ankles from
 *     joint_kp/kd_ankle; smoothstep over total_time. Sit: after the transition START toggles the hip-pitch lock
 *     (release: kp 0 on hips 0 / 6; lock: kp back, holding the current angle).
 *   4 FixStand: smoothstep to default_joint_q (the firmware also ramps waist roll / pitch kp from 0; not here, see step).
 *   1101 ReadyBox: bench-captured target / gains. */
export class H2PoseDriver extends H2FwBase {
  hoistHold = true;
  private readonly p: PoseBlock;
  private q0 = new Float64Array(31);
  private pose = new Float64Array(31);
  private ticks = 0;
  private hipLock = true;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine) {
    super(cfg, spec, eng);
    this.p = this.h.pose as PoseBlock;
    const c = this.h.cfg as unknown as { default_joint_q?: number[]; joint_kp?: number[]; joint_kd?: number[];
      joint_kp_ankle?: number; joint_kd_ankle?: number; hip_pitch_des?: number; knee_des?: number;
      ankle_pitch_des?: number; elbow_pitch_des?: number; shoulder_roll_des?: number; shuolder_yaw_des?: number };
    if (this.p.kp) this.kp.set(this.p.kp);
    if (this.p.kd) this.kd.set(this.p.kd);
    if (c.joint_kp) this.kp.set(c.joint_kp);
    if (c.joint_kd) this.kd.set(c.joint_kd);
    if (c.joint_kp_ankle !== undefined) {
      this.kp.fill(100); this.kd.fill(5);
      for (const j of [4, 5, 10, 11]) { this.kp[j] = c.joint_kp_ankle; this.kd[j] = c.joint_kd_ankle ?? 0.2; }
    }
    if (this.p.target) this.default.set(this.p.target);
    else if (c.default_joint_q) this.default.set(c.default_joint_q);
  }

  override remoteCombos(): string[] { return this.p.kind === "sit" ? ["Start"] : []; }
  override remote(combo: string) {
    if (combo !== "Start" || this.p.kind !== "sit" || this.ticks * this.cfg.control.step_dt < this.p.total_time) return;
    this.hipLock = !this.hipLock;
    const q = this.readQ()[0];
    for (const j of [0, 6]) {
      this.kp[j] = this.hipLock ? 100 : 0;
      if (this.hipLock) { this.pose[j] = q[j]; this.q0[j] = q[j]; }
    }
  }

  override reset() {
    super.reset();
    this.q0 = Float64Array.from(this.readQ()[0]); this.pose = Float64Array.from(this.default);
    const c = this.h.cfg as unknown as { hip_pitch_des?: number; knee_des?: number; ankle_pitch_des?: number;
      elbow_pitch_des?: number; shoulder_roll_des?: number; shuolder_yaw_des?: number };
    if (this.p.kind === "sit" || this.p.kind === "protection") {
      this.pose.fill(0);                                   // Init memsets the target: every other joint goes to 0
      for (const j of [0, 6]) this.pose[j] = c.hip_pitch_des ?? this.pose[j];
      for (const j of [3, 9]) this.pose[j] = c.knee_des ?? this.pose[j];
      for (const j of [5, 11]) this.pose[j] = c.ankle_pitch_des ?? this.pose[j];
    }
    if (this.p.kind === "protection") {
      for (const j of [18, 25]) this.pose[j] = c.elbow_pitch_des ?? 0;
      this.pose[16] = c.shoulder_roll_des ?? 0; this.pose[23] = -this.pose[16];     // right = −left (Init, 0x23ddec)
      this.pose[17] = c.shuolder_yaw_des ?? 1.5; this.pose[24] = -this.pose[17];
    }
    this.hipLock = true;
    if (this.p.kind === "sit") for (const j of [0, 6]) this.kp[j] = 100;
    this.ticks = 0; this.done = false;
  }

  async step(): Promise<Float64Array> {
    const dt = this.cfg.control.step_dt, r = this.ticks * dt / this.p.total_time, s = smooth(r);
    // (FixStand ramps waist roll / pitch kp from 0 with t / total_time; on the robot the waist linkage is barely
    // back-drivable, in the sim the joint is free and the hanging robot flails — kept at full kp here)
    void r;
    const target = new Float64Array(31);
    for (let j = 0; j < 31; j++) target[j] = this.q0[j] + s * (this.pose[j] - this.q0[j]);
    this.lastAction = Float32Array.from(target);
    this.ticks++;
    return target;
  }
}

// ---------------------------------------------------------------------------------------------- 100 library
interface BeyondClip extends Omit<BeyondBlock, "api_id"> { api: number; net: string }

/** FSM 100 as an API library: the firmware plays one clip per entry (`SetPunchApi {"data":[api]}`, API 120–209)
 * and then switches to 504 TrajLoco. Here the pack idles on that 504 walker (sticks), and each API button seats
 * the robot in its clip's reference state where it stands (keeping its heading), plays it with the firmware
 * BeyondMimic observation, and returns to the walker from the clip's last state. */
export class H2BeyondLibraryDriver extends H2FwBase {
  needsCommand = true;
  private readonly idle: H2TrajLocoDriver;
  private readonly clips: BeyondClip[];
  private readonly made = new Map<number, H2BeyondDriver>();
  private clip: H2BeyondDriver | null = null;
  private queued: number | null = null;

  constructor(cfg: EvalConfig, spec: RobotSpec, eng: Engine, readonly nets: Nets, files: Record<string, Traj>) {
    super(cfg, spec, eng);
    this.clips = this.h.clips as BeyondClip[];
    const idle = this.h.idle as H2FwCfg;
    this.idle = new H2TrajLocoDriver({ ...cfg, h2: idle } as EvalConfig, spec, eng,
      { main: nets.main, ...(nets.estimator ? { estimator: nets.estimator } : {}) }, files);
    this.velRange = this.idle.velRange;
  }

  private sub(api: number): H2BeyondDriver {
    let d = this.made.get(api);
    if (!d) {
      const c = this.clips.find((x) => x.api === api)!;
      const h2 = { ...this.h, obs_scheme: "beyond_mimic", beyond: { ...c, api_id: c.api } };
      d = new H2BeyondDriver({ ...this.cfg, h2 } as EvalConfig, this.spec, this.eng, this.nets[c.net]);
      this.made.set(api, d);
    }
    return d;
  }

  private adopt(d: BaseDriver) {
    this.kp = Float64Array.from(d.kp); this.kd = Float64Array.from(d.kd); this.default = Float64Array.from(d.default);
    this.lastFrame = d.lastFrame; this.lastAction = d.lastAction; this.frameLayout = d.frameLayout;
    this.actJointNames = d.actJointNames; this.stackDepth = d.stackDepth;
  }

  override reset() {
    this.clip = null; this.queued = null; this.maneuver = false; this.clipDriven = false;
    this.idle.homeXY = this.homeXY; this.idle.reset(); this.adopt(this.idle);
  }

  override remoteCombos(): string[] { return this.clips.map((c) => `api:${c.api}`); }

  /** like the firmware, a new API is taken only between clips (pressed during one, it plays next) */
  override remote(combo: string) {
    const api = Number(combo.replace(/^api:/, ""));
    if (this.clips.some((c) => c.api === api)) this.queued = api;
  }

  async step(command: Command): Promise<Float64Array> {
    if (!this.clip && this.queued !== null) {
      const d = this.sub(this.queued); this.queued = null;
      const b = this.bqp;
      d.homeXY = [this.eng.qpos[b], this.eng.qpos[b + 1]];
      d.keepYaw = qyaw(this.eng.qpos.subarray(b + 3, b + 7));
      d.reset();                                  // seats on its first step
      this.clip = d; this.maneuver = true; this.clipDriven = true;
    }
    if (this.clip) {
      const target = await this.clip.step();
      this.adopt(this.clip);
      if (this.clip.done) {                       // back to the walker from the clip's last state (no re-seat)
        const qpos = Float64Array.from(this.eng.qpos), qvel = Float64Array.from(this.eng.qvel);
        this.idle.reset(); this.eng.qpos.set(qpos); this.eng.qvel.set(qvel); this.eng.forward();
        this.clip = null; this.maneuver = false; this.clipDriven = false;
      }
      return target;
    }
    const target = await this.idle.step(command);
    this.adopt(this.idle);
    return target;
  }
}

// ---------------------------------------------------------------------------------------------- factory
export async function makeH2FwDriver(cfg: EvalConfig, spec: RobotSpec, eng: Engine): Promise<BaseDriver> {
  const h = h2fw(cfg);
  if (h.obs_scheme === "pose") return new H2PoseDriver(cfg, spec, eng);
  const url = (p: string) => assetUrl(p).replace(/\.mnn$/, ".onnx");
  const net = await OnnxSession.load(url(cfg.policy.path));
  const aux: Nets = {};
  for (const [role, p] of Object.entries(h.aux_models ?? {})) if (p) aux[role] = await OnnxSession.load(url(p));
  const files: Record<string, Traj> = {};
  for (const [role, p] of Object.entries(h.aux_files ?? {})) if (p) files[role] = await loadTraj(p);
  const nets: Nets = { main: net, ...aux };
  switch (h.obs_scheme) {
    case "hybrid_walk": return new H2HybridWalkDriver(cfg, spec, eng, net);
    case "phase_walk": return new H2PhaseWalkDriver(cfg, spec, eng, net);
    case "walk_new": return new H2WalkNewDriver(cfg, spec, eng, net);
    case "traj_loco": return new H2TrajLocoDriver(cfg, spec, eng, nets, files);
    case "beyond_mimic": return new H2BeyondDriver(cfg, spec, eng, net);
    case "beyond_library": return new H2BeyondLibraryDriver(cfg, spec, eng, nets, files);
    case "teleop_moe": return new H2TeleopDriver(cfg, spec, eng, nets, files);
    case "mimic_playback": return new H2MimicPlaybackDriver(cfg, spec, eng, nets, files);
    case "getup": return new H2GetupDriver(cfg, spec, eng, nets, files);
    case "liedown": return new H2LiedownDriver(cfg, spec, eng, nets, files);
  }
  throw new Error(`${cfg.name}: unknown h2 obs_scheme '${h.obs_scheme}'`);
}
