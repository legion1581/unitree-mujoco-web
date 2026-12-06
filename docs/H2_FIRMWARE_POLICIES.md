# H2 policies — one bundle, firmware-faithful (`h2-all.zip`)

Every policy of the Unitree H2 `ai_sport` module (2.5.4.88, binary `humanoid`, OTA 1.0.3.1 H2 Air/EDU), driven the way
the firmware drives it. Driver: `src/core/drivers/h2_fw.ts` (config block `h2:` with `firmware: true`, the state's own
decrypted firmware config verbatim under `h2.cfg`); registry `registry/h2/` (generated), weights / CSVs in
`assets/policies/h2/` (gitignored, from your own module tree).

    python3 scripts/import_h2_ai_sport.py --src <.../unitree/module/ai_sport>
    node scripts/build-packs.mjs --robot h2          # -> policy-packs/h2-all.zip (24 packs, ~233 MB)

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

Joint order everywhere is the firmware's motor order (31): left leg hip pitch, roll, yaw, knee, ankle **roll**, ankle
**pitch**; right leg; waist yaw, roll, pitch; left arm shoulder pitch, roll, yaw, elbow, wrist roll, pitch, yaw; right
arm; head pitch, yaw. The hips / knees are m107_v2 motors, the ankles and waist parallel linkages; the plant is the MJCF
joint space.

## FSM ids

| id | state | stock reachability | in the web |
|---|---|---|---|
| 1 / 2 / 3 / 4 | Passive / Protection / Sit / FixStand | unconditional | 2, 3, 4 as pose packs (rigid hoist); Passive = the damping row 803 ends in |
| 100 | BeyondMimic | blocked (`fsm_scheduler.yaml` `block`) | archived, see below |
| 502 | HumanMimic (fight library) | not registered + blocked | runnable pack |
| 503 | HumanMimic2 (older public dances) | not registered + blocked | runnable pack |
| 504 | TrajLoco | registered, no transition | runnable pack |
| 515 | HumanTeleop | registered, no transition | archived, see below |
| 550 | HumanMimicGlobal | SetFsmId | runnable pack |
| 601 | HybridWalk | SetFsmId / stand-up target | 4 packs |
| 701 | WalkNew | SetFsmId | runnable pack |
| 703 | PhaseWalk | SetFsmId | 4 packs |
| 802 / 803 | Getup / Liedown | SetFsmId | 2 + 2 packs |
| 1100 / 1101 | Inbox / ReadyBox | SetFsmId | 3 packs + 1 |

502 = HumanMimic is stated by the firmware itself (`fsm_inbox_config.yaml`: "502=KHumanMimic"); the stock scheduler
registers neither 502 nor 503, the web runs both directly.

## Per policy

### Walkers

| pack | notes |
|---|---|
| hybrid_walk/601_hybrid_walk (+3 unreferenced checkpoints) | ONNX, obs 6 × 78 oldest first `[gyro·0.25, gravity, cmd_lin·2, cmd_ang·0.25, q−def (23), dq·0.05, last act]`; 23 actions (legs, waist, shoulders, elbows), target = default + 0.25·act; command clamp (1, 1, 2), low-pass α 0.1. The three ORT sessions of the config (x / y / default) are one file. Steps only from ~0.5 m/s commands, as on the bench. |
| phase_walk/703_phase_walk (+3) | ONNX, obs 6 × 76, 15 actions (legs + waist), arms moved to `phase_lock_arm_joint_q` and held. Command vx ∈ [−0.35, 1], vy ±1, wz ±2·(1 − \|vx\|/3), no ramp. START toggles the phase gait (4 gait-command + 2 phase slots, 0 until toggled); the 2026-04-09 checkpoint needs the phase gait on to walk. |
| walk_new/701_walk_new | MNN, obs 10 × 84 with two IMU blocks (secondary / torso first, pelvis second). The stock binary hard-codes `h2p_walk_new.yaml`, an **H2 Plus** net; on the bench it falls after a few seconds, in the web it walks (~1.0 m/s). |
| traj_loco/504_traj_loco | latent / path walker with a learned velocity estimator; 75-value mimic history + 163-value command. |

### Floor transitions

| pack | notes |
|---|---|
| liedown/803_faceup, 803_facedown | plays the lie-down clip from standing, then FsmPassive (kp 0, damping row); "Get up" hands over to the matching 802 pack. |
| getup/802_faceup, 802_facedown | entry: 250 ticks q_cmd = (1 − n/250)·q_measured + (n/250)·default; then the clip of the side the robot lies on (gravity x < 0 = on the back), first 30 ticks smoothstep-blended from the measured pose; at the end the scheduler's switch to HybridWalk (next_policy). |

Mimic family core (802 / 803 / 502 / 503 / 550 / 1100), verified tick-exact on the bench: MNN decoder, `p_obs` 10 × 75
oldest first `[gyro·0.2, gravity, q−def (23), dq·0.05, last raw act]`, `cmd` 73 = 64-d VQ latent (CSV columns 0..63 of
the current row) + root position error 3 (0 when masked) + root rotation error 6 = Rz(ψ)ᵀ·(A·R_ref·Rᵀ)·Rz(ψ) written
m00 m01 m10 m11 m20 m21 (R_ref from CSV columns 67..70, A = Rz(yaw(q₀ ⊗ q_ref₀*)) recorded at clip start); target =
default + act on the 23 non-wrist joints, head kp 160 kd 4.

### Clip libraries

| pack | notes |
|---|---|
| human_mimic_global/550_public_dances | stance decoder while idle, public decoder for the four dances, API 402–405 (R1 + direction on the remote). |
| human_mimic2/503_public_dances | the older public-dance FSM with its own stance (`mimic_base_2026`) and dance (`public_dance_0601.25k`) decoders. |
| human_mimic/502_fight_library | boxing guard plus the 19 API-addressable fight motions of `fsm_human_mimic_config.yaml` (punch decoder). |
| inbox/1100_march_in_place, 1100_box_down, 1100_box_up | the Inbox stages as separate packs: one march cycle into the wide stance; fold into the shipping-box squat; rise from it and hand back to HybridWalk. |

### Pose states

`fix_stand/4_fix_stand` (3.0 s), `sit/3_sit` (5.0 s), `protection/2_protection` (5.0 s), `ready_box/1101_ready_box`
(the shipping pose: bent elbows, head down): measured pose → firmware target, then hold. These do not balance, so the
web hoist holds the robot rigidly while they run (`hoistHold`), as the gantry does on the bench.

## Archived (`runnable: false`)

- **100 BeyondMimic** (23 checkpoints, API 120–209). Every metadata file and most names are H2 Plus (`*_H2P`); the
  nets embed their reference motion (one call yields the reference at `time_step`). On the standard H2 body the
  standing motions fall; API 120 (a get-up) ran once experimentally. Not reliable enough to ship; the driver stays in
  `h2_fw.ts` (`H2BeyondDriver`).
- **515 HumanTeleop** (`hs_moe8`, eight-expert decoder). It needs a stream of raw / SMPL reference frames encoded by
  `TeleopMnnEncoder` (FSQ latent); that encoder path is not reproduced. Playing the zero latent with an identity root
  task runs but drifts ~11 m and is not a valid stance. Driver `H2TeleopDriver` kept for future work.

## Web verification

Production build (`npm run build` + `vite preview`), the final `h2-all.zip` imported into a fresh browser, 48 scripted
runs covering all 24 runnable packs (`h2_webrun.py`, 2026-12-06), all passing. Walkers: 3 s at a 0.8 m/s command, body
velocity over the segment:

| pack | vx (m/s) | end height / tilt |
|---|---|---|
| 601 hybrid_walk / 04-06 / 04-12 / 04-19 | 0.72 / 0.67 / 0.66 / 0.76 | 1.04 m, ≤ 3° |
| 703 phase_walk / 04-09 / 05-09 / 05-18 | 0.78 / 1.06 / 0.74 / 0.85 | 1.01–1.04 m, ≤ 12° |
| 701 walk_new | 1.01 | 1.04 m, 8° |
| 504 traj_loco | 1.03 | 1.04 m, 0° |

Bench reference for 601 with the same API command: 0.75 m/s (0.8 forward), 0.57 (0.8 sideways), 0.74 rad/s turn; 703:
0.79 m/s forward.

Other packs: 802 face-up and face-down rise to 1.03 m and hand over to 601; 803 face-up and face-down lie down (pelvis
0.08 m) and go limp; 1100 march stays standing, box-down settles at 0.60 m, box-up rises and hands over to 601; the
pose states 2 / 3 / 4 / 1101 hold their pose on the hoist; 550 and 503 play all four dances (API 402–405) and stand
afterwards; 502 plays all 19 fight motions and stands afterwards (tilt ≤ 5°).

## Open issues

- 701 WalkNew is an H2 Plus network on the standard body; it walks in the web but falls on the bench.
- BeyondMimic and Teleop: see Archived.
- Bench: feeding the plant's torso IMU into the secondary-IMU record (`MCU_IMU2_TORSO=1`) makes the stock stand-up
  fall, so the bench keeps mirroring the pelvis IMU there; 701's torso-IMU block is therefore pelvis data on the bench.
