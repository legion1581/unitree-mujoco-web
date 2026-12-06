/** Unitree H2 robot spec — 31-DOF full-size humanoid (1.8 m), the official unitree_mujoco model
 * (unitree_robots/h2/h2_mujoco.xml) updated to Unitree's current H2 description (unitree_ros robots/h2_description,
 * = unitree_rl_mjlab unitree_h2): the bionic-face head + its neck, the corrected wrist-pitch joint location (2026-11
 * fix; the wrist-yaw frame and arm mass are unchanged) with the hand as its own link, and the pelvis inertia (the
 * unitree_mujoco model has none, so MuJoCo took 4.25 kg from the mesh volume instead of 8.55 kg: 71.3 → 75.6 kg).
 * The foot collision spheres / box stay the unitree_mujoco ones (the firmware bench plant's).
 *
 * 31 controlled joints in the firmware's rt/lowcmd / rt/lowstate (unitree_hg) order, which is also the order of
 * every ai_sport config array: left leg (0..5), right leg (6..11), waist (12..14), left arm (15..21), right arm
 * (22..28), head pitch / yaw (29, 30). Unlike the G1 the ankle ROLL joint comes before the ankle PITCH (the MJCF
 * chain is knee → ankle_roll → ankle_pitch).
 *
 * Torque limits = the MJCF actuator ctrlrange (hips / knees 360, waist 120 / 180, ankle roll 19, ankle pitch 66.9,
 * shoulders 130 / 60, wrists 60 / 10, head 50 N·m), as on the firmware bench plant (orange_pi_workbench h2vm, the
 * H2 1.0.3 stack driving this same model). 1 kHz physics like that plant.
 */
import type { RobotSpec } from "../core/types";

export const H2_JOINT_NAMES = [
  // left leg (0-5)
  "left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint",
  "left_knee_joint", "left_ankle_roll_joint", "left_ankle_pitch_joint",
  // right leg (6-11)
  "right_hip_pitch_joint", "right_hip_roll_joint", "right_hip_yaw_joint",
  "right_knee_joint", "right_ankle_roll_joint", "right_ankle_pitch_joint",
  // waist (12-14)
  "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint",
  // left arm (15-21)
  "left_shoulder_pitch_joint", "left_shoulder_roll_joint", "left_shoulder_yaw_joint",
  "left_elbow_joint", "left_wrist_roll_joint", "left_wrist_pitch_joint", "left_wrist_yaw_joint",
  // right arm (22-28)
  "right_shoulder_pitch_joint", "right_shoulder_roll_joint", "right_shoulder_yaw_joint",
  "right_elbow_joint", "right_wrist_roll_joint", "right_wrist_pitch_joint", "right_wrist_yaw_joint",
  // head (29-30)
  "head_pitch_joint", "head_yaw_joint",
];

export const H2: RobotSpec = {
  robot: "h2",
  anchor_body: "pelvis",
  // the gantry holds the robot at shoulder level (between the shoulder pitch joints)
  hoist_body: "torso_link",
  hoist_offset: [0.003, 0, 0.36],
  floating_base_joint: "floating_base_joint",
  foot_bodies: ["left_ankle_pitch_link", "right_ankle_pitch_link"],
  num_act: 31,
  joint_names: H2_JOINT_NAMES,
  model_dir: "/assets/models/h2",
  fall_height: 0.6,        // pelvis z below this = fell (stands ~1.03 m; lying ~0.15 m)
  sim_dt: 0.001,
};

/** H2 with the BeyondMimic training rotor inertia (scene_bm.xml → h2_bm.xml: per-joint armature = stiffness /
 * (2π·10 Hz)², from the BeyondMimic metadata; hips / knees 0.16 kg·m² instead of the model's 0.01). The 100
 * BeyondMimic packs need it: offline, 22 of 23 clips complete on it, while on the plain model the high-gain tracking
 * falls in the dynamic phases. Same joints / bundle; shares the H2 slot in the UI. */
export const H2_BM: RobotSpec = { ...H2, robot: "h2_bm", scene: "scene_bm.xml" };
