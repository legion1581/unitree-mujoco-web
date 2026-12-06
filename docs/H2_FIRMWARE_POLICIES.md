# H2 policies — one bundle, firmware-faithful (`h2-all.zip`)

Every policy of the Unitree H2 `ai_sport` module (2.5.4.88, binary `humanoid`, OTA 1.0.3.1 H2 Air/EDU), driven the way
the firmware drives it. Driver: `src/core/drivers/h2_fw.ts` (config block `h2:` with `firmware: true`, the state's own
decrypted firmware config verbatim under `h2.cfg`); registry `registry/h2/` (generated), weights / CSVs in
`assets/policies/h2/` (gitignored, from your own module tree).

    python3 scripts/import_h2_ai_sport.py --src <.../unitree/module/ai_sport>
    node scripts/build-packs.mjs --robot h2          # -> policy-packs/h2-all.zip (42 packs, ~293 MB)

`--src` is the module directory holding `fsm/`, `policies/` and `offline_trajectories/`. FMX-wrapped configs are
decrypted on the fly (`scripts/fmx.py`); `.mnn` nets are converted with `scripts/mnn_graph_to_onnx.py`, `.onnx` nets
copied. The importer also writes the non-runnable entries (`runnable: false`) so the registry lists every network the
module ships.

## Sources and method

The H2 main computer is x86-64, so the stock stack runs unmodified in a KVM guest (orange_pi_workbench branch
`feature/h2-x86`, `h2vm/`): basic_service, master_service and ai_sport talk to an emulated MCU (`mcu_ffs`, personality
H2) whose plant is this same MuJoCo model (`public/assets/models/h2/h2.xml`, the official unitree_mujoco model). Each
state was captured there with `tools/ai_sport_probe/h2/h2_cap.py`: every network input / output (LD_PRELOAD hooks on
onnxruntime and MNN), rt/lowstate, rt/lowcmd, the secondary IMU and the plant pose, under loco-API (`SetFsmId`,
`SetVelocity`, `SetArmTask`, `SetPunchApi`) and remote-controller (rt/wirelesscontroller) stimuli. The drivers rebuild
the observation, command and joint targets from those captures and from the binary (the build is not stripped:
`HX::Fsm*` symbols; Ghidra / IDA decompiles). Web runs use `h2_webrun.py` (same metrics as `h2_benchsum.py` on a
bench capture).

The bench feeds both IMUs from the plant: basic_service publishes the MCU's double-IMU ("crotch") record as the pelvis
IMU (rt/lowstate) and the main IMU record as the torso IMU (rt/secondary_imu), both checked against the plant to
< 0.004 rad. States the stock scheduler cannot enter (100, 504, 515) were captured with bench-only edits that were
undone afterwards: `fsm_scheduler.yaml` `block: []` for 100, and two retargeted `AddManualSwicth` immediates in a copy
of `humanoid` (601 → 515, 703 → 504).

Joint order everywhere is the firmware's motor order (31): left leg hip pitch, roll, yaw, knee, ankle **roll**, ankle
**pitch**; right leg; waist yaw, roll, pitch; left arm shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw; right
arm; head pitch, yaw. The hips / knees are m107_v2 motors, the ankles and waist parallel linkages; the plant is the MJCF
joint space.

**Web model (2026-12-06).** The bench plant is the unitree_mujoco H2 (`unitree_robots/h2/h2_mujoco.xml`, added June
2026 and not updated since). The web model has been moved to Unitree's current H2 description (unitree_ros
`robots/h2_description` H2.urdf, the same as unitree_rl_mjlab `unitree_h2`). 26 of 32 meshes and every other joint,
limit and inertia are identical. The differences:
- the bionic-face head and its neck (unitree_mujoco ships the featureless H2 Plus shell);
- the wrist-pitch joint 41 mm further out (unitree_ros fix 2026-11-03, also in H2_Plus.urdf; the wrist-yaw frame and
  the 0.616 kg wrist + hand mass are unchanged), with the hand as its own `hand_link`;
- the pelvis inertia (8.548 kg). The unitree_mujoco model has none, so MuJoCo took 4.25 kg from the mesh volume:
  the robot is 75.6 kg instead of 71.3 kg.

The foot collision shapes stay the unitree_mujoco ones. unitree_rl_mjlab has changed them (2026-11-22); this is
untested here. Re-verified on the new model: 601 / 504 / 701 / 703 / 502 walk, turn and stand; 802 both get-ups,
550 / 503 / 1100 / 515 stand; BeyondMimic 21 of 23 (new: 181 falls at 5.7 s with both changes, completes with
either alone).

## FSM ids

| id | state | stock reachability | in the web |
|---|---|---|---|
| 1 / 2 / 3 / 4 | Passive / Protection / Sit / FixStand | unconditional | 2, 3, 4 archived (gantry pose states); Passive = the damping row 803 ends in |
| 100 | BeyondMimic | blocked (`fsm_scheduler.yaml` `block`); 601 / 701 / 703 → 100 registered | 22 packs on the `h2_bm` model (1 archived), see below |
| 502 | HumanMimic (fight library) | not registered + blocked | runnable pack: stick-driven guard-stance walk + 19 motions |
| 503 | HumanMimic2 (older public dances) | not registered + blocked | runnable pack |
| 504 | TrajLoco | registered, no transition into it (only 504 → 803) | runnable pack |
| 515 | HumanTeleop | registered, no transition into or out of it | runnable pack (no teleop stream) |
| 550 | HumanMimicGlobal | SetFsmId | runnable pack |
| 601 | HybridWalk | SetFsmId / stand-up target | 4 packs |
| 701 | WalkNew | SetFsmId | runnable pack |
| 703 | PhaseWalk | SetFsmId | 3 packs (+1 archived) |
| 802 / 803 | Getup / Liedown | SetFsmId | 2 + 2 packs |
| 1100 / 1101 | Inbox / ReadyBox | SetFsmId | 3 packs (1101 archived) |

502 = HumanMimic is stated by the firmware itself (`fsm_inbox_config.yaml`: "502=KHumanMimic"); the stock scheduler
registers neither 502 nor 503, the web runs both directly.

## Per policy

### Walkers

| pack | notes |
|---|---|
| hybrid_walk/601_hybrid_walk (+3 unreferenced checkpoints) | ONNX, obs 6 × 78 oldest first `[gyro·0.25, gravity, cmd_lin·2, cmd_ang·0.25, q−def (23), dq·0.05, last act]`; 23 actions (legs, waist, shoulders, elbows), target = default + 0.25·act; command clamp (1, 1, 2), low-pass α 0.1. The three ORT sessions of the config (x / y / default) are one file. Steps only from ~0.5 m/s commands, as on the bench. |
| phase_walk/703_phase_walk (+2, 1 archived) | ONNX, obs 6 × 76, 15 actions (legs + waist), arms moved to `phase_lock_arm_joint_q` and held. Command vx ∈ [−0.35, 1], vy ±1, wz ±2·(1 − \|vx\|/3), no ramp. START toggles the phase gait (4 gait-command + 2 phase slots, 0 until toggled); the firmware loads only the shipped checkpoint (2026-05-11, = `703_phase_walk`). 04-09 and 05-09 were trained with non-zero gait-command inputs (their first-layer weights on those four columns are trained; 05-11 / 05-18 keep the untouched init) while the firmware always feeds 0 there: **04-09 is archived** (leans 17–26°, drifts and turns at zero command), 05-09 still walks (≤ 6°). |
| walk_new/701_walk_new | MNN, obs 10 × 84 `[torso gyro, torso gravity, pelvis gyro, pelvis gravity, cmd 3, q−def 23, dq 23, last act 23]`, 10 frames, target = default + 0.25·act (binary loads `h2p_walk_new.yaml`). Follows the **remote sticks only** (SetVelocity is ignored): vx = ly·1.5 (back \|ly\|·1.3), vy = −lx·1.2, wz = −rx·2.3·(1 − 0.65·\|(vx, vy)\|/\|(1.5, 1.2)\|), no dead zone, no ramp — fitted to 4 digits on the bench. It falls on the bench only while the torso IMU was wrong; with both IMUs right the stock firmware walks. |
| traj_loco/504_traj_loco | latent / path walker with a learned velocity estimator; 75-value mimic history + 163-value command (anchor latent 64 + 11 path points × 9: dx, dy, 0, heading rot6d, every 0.1 s, first point clipped to ±0.1 m). Sticks only, like 701. |

### Floor transitions

| pack | notes |
|---|---|
| liedown/803_faceup, 803_facedown | plays the lie-down clip from standing, then FsmPassive (kp 0, damping row); "Get up" hands over to the matching 802 pack. |
| getup/802_faceup, 802_facedown | entry: 250 ticks q_cmd = (1 − n/250)·q_measured + (n/250)·default; then the clip of the side the robot lies on (gravity x < 0 = on the back), first 30 ticks smoothstep-blended from the measured pose; at the end the scheduler's switch to HybridWalk (next_policy). |

Mimic family core (802 / 803 / 502 / 503 / 550 / 1100), verified tick-exact on the bench: MNN decoder, `p_obs` 10 × 75
oldest first `[gyro·0.2, gravity, q−def (23), dq·0.05, last raw act]`, `cmd` 73 = 64-d VQ latent (CSV columns 0..63 of
the current row) + root position error 3 (0 when masked) + root rotation error 6 = Rz(ψ)ᵀ·(A·R_ref·Rᵀ)·Rz(ψ) written
m00 m01 m10 m11 m20 m21 (R_ref from CSV columns 67..70, A = Rz(yaw(q₀ ⊗ q_ref₀*)) recorded at clip start); target =
default + act on the 23 non-wrist joints, head kp 160 kd 4. Wrists: the networks never drive them. With
`mask_wrist: true` (502, 550, 1100, 803) the firmware commands 0 (bench lowcmd), which on this model's open hands reads
as flat "claw" palms; with `mask_wrist: false` (remote dance) they follow CSV columns 73..78. The decoders are
H2 Plus-trained (`h2p_*`, which differs from H2 only in the hands), so the body kinematics match the H2 model. Web
deviation: 502 sets `ref_wrists: true` and follows the clip wrists, low-passed with τ 0.15 s, back to 0 in the idle walk.

### Clip libraries

| pack | notes |
|---|---|
| human_mimic_global/550_public_dances | stance decoder while idle, public decoder for the four dances, API 402–405 (R1 + direction on the remote). |
| human_mimic2/503_public_dances | the older public-dance FSM with its own stance (`mimic_base_2026`) and dance (`public_dance_0601.25k`) decoders. |
| human_mimic/502_fight_library | see below |
| inbox/1100_march_in_place, 1100_box_down, 1100_box_up | the Inbox stages as separate packs: one march cycle into the wide stance; fold into the shipping-box squat; rise from it and hand back to HybridWalk. |

### 502 HumanMimic (fight library)

`offline_trajs` rows are `[fps, rot_detect, cool_time_s, api]`. **Idle is not a clip replay**: with no clip running the
firmware runs `punch_adapt_walk` (`h2p_punch_free_walk_decoder`, lambda #4 of `initializeNetAndFunc`, 0x24cb20) on a
76-value command = the last latent row of `vq_walk.csv` (64) + the stick velocity rotated by `twist_dir_offset` (25°)
plus `init_lin_command_bias` (0.05 m/s forward) + zero position error (3) + identity rotation (6). That is a stick-driven
omni-walker in the bladed guard stance (sticks × `loco_params` (1, 0.8, 2), 0.6 Hz low-pass, ramp 0.025 per tick,
`joint_offset_at_adapt_walk` +0.2 rad shoulder pitch). Motions use `punch_base` (cmd 73), aligned to the current root
pose; after a clip the robot returns to the walker. The web port before 2026-12-07 replayed `vq_walk` through
`punch_base`, which made the robot turn in place.

Remote: the stock config binds only **L2+Down** (api 201, lie down face first) and **L2+Up** (get up, front / back clip
by the lying side, after ≥ 2 s on the floor). The per-motion buttons are commented out in the config ("OLD MOTIONS");
the pack binds those legacy single-press combos so a pad can trigger the moves; the double-click ones stay API-only.
Button bits are the standard `xKeySwitch` layout (R1 b0, L1 b1, START b2, SELECT b3, R2 b4, L2 b5, A–Y b8–11, d-pad
b12–15), confirmed by 550 (API 402–405 = R1 + direction).

| group | api → combo |
|---|---|
| Hand strikes | 0 R1+Up · 1 R1+Left · 2 R1+Right · 3 R1+Down |
| Kicks (30 s cooldown class) | 20 R2+Up · 21 R2+Left · 22 R2+Right · 23 R2+Down |
| Power strikes (40 s class) | 40 R1+Select · 41 R2+Select (a 2.6 m lunge) |
| Dodges | 60–63 (legacy: double Up / Left / Right / Down) · 64 — API only |
| Taunts | 80 · 81 (legacy double B) · 82 (legacy double A) — API only |
| Floor | 201 L2+Down · get up L2+Up |

Cooldowns apply only to remote combos and only with `enable_cooling` (off by default; R1+A+L2 toggles it).

### Pose states

`fix_stand/4_fix_stand` (3.0 s), `sit/3_sit` (5.0 s), `protection/2_protection` (5.0 s), `ready_box/1101_ready_box`
(the shipping pose: bent elbows, head down): measured pose → firmware target, then hold. Their `Run()` reads no IMU:
open-loop joint PD, gantry states — on the floor the real robot topples too (FixStand's ankle kp 40 / 60 is far below
the ~690 N·m/rad gravity stiffness). They are therefore **archived** (`runnable: false`); the driver stays for reference. Firmware details: Protection / Sit set every joint but hip pitch, knee, ankle pitch (and for
Protection elbow, shoulder roll / yaw, right = −left) to 0, kp 100 kd 5, ankles 10 / 0.2, smoothstep over 5 s; Sit:
after the sit-down START toggles the hip-pitch lock (kp 0 ↔ 100 holding the current angle). FixStand also ramps the
waist roll / pitch kp from 0 — not reproduced: the sim's waist is freely back-drivable and the hanging robot flails.

### Teleop

`teleop/515_teleop` is HumanTeleop with no teleop stream, which is what the robot does without a mocap / VR source
(bench capture t515, tick-exact): the default trajectory (`default.csv`) is encoded once at entry into an
L2-normalised 64-d latent (the pack carries the firmware's value); each tick the router returns 8 expert distances and
the **nearest** expert decodes (expert 1 here, by a wide margin, so only it ships); the observation is the mimic core,
the root-rotation term relative to the default trajectory's attitude. Head kp 30 / kd 1, wrists 0. It stands in place
(firmware: 1.3 cm drift in 11 s; web: the same, upright).

### BeyondMimic

**Web pack: `beyond_mimic/100_beyond_mimic`, an API library.** Between clips it idles on the 504 TrajLoco walker
(where the firmware goes after each clip; the sticks walk). Each Moves button (`api:<id>`, grouped as Kicks & jumps /
Moves / Combos / Long) seats the robot in its clip's reference state at its current position and heading, plays the
clip and returns to the walker from the last state. A press during a clip queues the next clip. 155 and 181 are left out.
The 22 single-clip packs below are archived (same driver). The duplicate pairs 126/153, 122/154 and 128/155 are the
same motions, trained separately. Web deviation: the wrists are held at 0. The references roll the forearms (left
wrist roll averages −0.4 to −0.75, against the policy's own default of +0.4), which twists the wrist-roll link
visibly on this model. The H2 Plus wrist and hand frames are identical to the H2's.

`beyond_mimic/100_<api>_*` (22 packs, API 120–209 without 155) run on **`h2_bm`**: the same H2 bundle compiled from
`scene_bm.xml` → `h2_bm.xml`, which differs from `h2.xml` only by per-joint **armature = stiffness / (2π·10 Hz)²** from
the BeyondMimic metadata (hips / knees 0.160 kg·m², waist 0.025 / 0.050, shoulders 0.025 / 0.019, elbows and wrist
roll 0.019, wrist pitch / yaw 0.0036, ankles 0.0017 / 0.021). The packs select it (`robot: h2_bm`, same UI slot);
the hand-over to TrajLoco at the end of a clip stays on it. The nets embed their reference motion.

What the firmware does (bench, FSM 100 unblocked, motion chosen with `SetPunchApi {"data": [api]}` right after entry —
other payload shapes crash ai_sport): per tick one zero-obs reference query per reference step at `time_step` t + s,
then the real call. Three observation families: 120–130 obs 148 (31 joints), 153–181 obs 326 (reference steps
0 / 5 / 10 / 20, 23 actions), 204–209 obs 154 (29 joints):

    obs = [ref q(t+s), ref dq(t+s) for each step s;  motion_anchor_ori_b 6;  pelvis gyro;
           q − default (obs_joint_names, default by joint NAME);  dq;  last raw action]
    motion_anchor_ori_b = (torso IMU)ᵀ · Rz(δ) · R_ref(body 7 = torso), m00 m01 m10 m11 m20 m21, δ = heading at start
    target = default + action · action_scale on act_joint_names; wrists and head follow the reference

The driver reproduces this (captures b123 / b153, tick-exact) and, like BeyondMimic training, starts each clip **in
its reference state**: seated in the first frame with the reference joint / root velocities (several clips start
mid-motion, e.g. 121 at 9 rad/s).

Why the stock firmware falls on the bench, and why the clips need `h2_bm`: these are high-gain trackers (hip / knee
kp 633, kd 40) trained with realistic reflected rotor inertia; on the unitree_mujoco H2 (armature 0.01 everywhere) they
track slow phases but lose the dynamic ones (a fast run fails exactly when the feet should lift). Offline, firmware
observation: plain model 14 of 23 clips complete; `h2_bm` 22 of 23 (21 since the pelvis / wrist model update: 181). The bench additionally enters from the HybridWalk
stand into a mid-motion reference frame. Kinematics are not the issue: the reference body poses match the H2 model to
millimetres (the training model's "ankle_roll_link" is the foot), and the H2 Plus differs only by its hands.
Self-collision, finer physics, ground friction and torque margins made no difference.

Web (production build, final bundle, 2026-12-06): all 22 runnable clips play from their first frame to the end, finish
standing (1.04 m, tilt ≤ 2°) and hand over to TrajLoco — e.g. 120 goes down to the floor (0.08 m) and back up, 176 /
177 crouch to 0.48 m, 180 / 181 run their 45 s routines (lowest 0.68 / 0.59 m).

Not runnable: **155** (`BY_MODITIYUEZHUANTI_001`), an aerial (both feet ~2 m up) — falls at take-off under every
variant tried. The 29-joint clips 204–209 run in the web although they crash the stock ai_sport.

## Web verification

Production build (`npm run build` + `vite preview`), the final `h2-all.zip` imported into a fresh browser, scripted
runs covering all 25 non-BeyondMimic packs (`h2_webrun.py`, 2026-12-06), all passing; BeyondMimic below. Walkers: 3 s at a 0.8 m/s command, body
velocity over the segment:

| pack | vx (m/s) | end height / tilt |
|---|---|---|
| 601 hybrid_walk / 04-06 / 04-12 / 04-19 | 0.72 / 0.67 / 0.66 / 0.76 | 1.04 m, ≤ 3° |
| 703 phase_walk / 04-09 / 05-09 / 05-18 | 0.78 / 1.06 / 0.74 / 0.85 | 1.01–1.04 m, ≤ 12° |
| 701 walk_new | 1.01 | 1.04 m, 8° |
| 504 traj_loco | 1.03 | 1.04 m, 0° |

Bench reference for 601 with the same API command: 0.75 m/s (0.8 forward), 0.57 (0.8 sideways), 0.74 rad/s turn; 703:
0.79 m/s forward. Stick-driven states, same sticks web / bench:

| stick | 701 WalkNew | 504 TrajLoco |
|---|---|---|
| ly 0.5 | 0.92 / 0.89 m/s | 0.98 / 0.92 m/s |
| ly 1.0 | 1.45 / 1.46 | 1.65 / 1.56 |
| lx 0.5 | −0.54 / −0.56 | −0.72 / −0.57 |
| rx 0.5 | −1.14 / −1.13 rad/s | −1.03 / −1.03 rad/s |
| ly −0.6 | −0.79 / −0.88 | — |

Other packs: 802 face-up and face-down rise to 1.03 m and hand over to 601; 803 face-up and face-down lie down (pelvis
0.08 m) and go limp; 1100 march stays standing, box-down settles at 0.60 m, box-up rises and hands over to 601; the
pose states 2 / 3 / 4 / 1101 hold their pose on the hoist; 550 and 503 play all four dances (API 402–405) and stand
afterwards; 502 plays all 19 fight motions and stands afterwards (tilt ≤ 5°).

## Open issues

- 504 TrajLoco walks 6 % faster forward and 26 % faster sideways than the firmware for the same stick: the commanded
  path speeds match the firmware's, so the difference is in how the path is anchored to the estimator odometry.
- BeyondMimic 155 (aerial) does not complete.
- BeyondMimic heads follow the reference (as the firmware does); several clips hold head pitch ≈ +0.5 rad (≈ 30° down)
  for most of the motion (123, 176–178). The 29-joint clips 204–209 have no head in the reference: held at 0.
- 502's stick law (low-pass, ramp, dead band) is the config's parameters applied in the obvious order, not traced tick by
  tick; the 1101 target is the bench capture (static RE suggests the in-box crouch row of `h2_box_down_raw.csv`).
- The h2vm bench plant still uses the zero-armature model, so the stock firmware's BeyondMimic falls there.
