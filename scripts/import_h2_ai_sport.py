#!/usr/bin/env python3
"""Import every Unitree H2 firmware policy (OTA 1.0.3.1 H2 Air/EDU, ai_sport 2.5.4.88 `humanoid`) into
unitree-mujoco-web as firmware-faithful packs for ONE bundle (h2-all.zip).

Driver: src/core/drivers/h2_fw.ts (config block `h2:` with `firmware: true`, the state's own firmware config
verbatim under `h2.cfg`). Behaviour decoded from the unstripped x86-64 `humanoid` binary and checked against
network-I/O captures of the firmware in the h2vm bench (orange_pi_workbench feature/h2-x86, tools/ai_sport_probe/h2);
notes in docs/H2_FIRMWARE_POLICIES.md.

Usage:
  python3 scripts/import_h2_ai_sport.py --src <.../unitree/module/ai_sport>     # holds fsm/, policies/, offline_trajectories/
  node scripts/build-packs.mjs --robot h2 --public .                            # -> policy-packs/h2-all.zip
FMX-wrapped configs are decrypted on the fly (scripts/fmx.py); .mnn nets are converted with
scripts/mnn_graph_to_onnx.py (checked against MNN on random inputs), .onnx nets copied.
"""
from __future__ import annotations
import argparse, json, os, shutil, subprocess, sys
import yaml

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ASSET = "assets/policies/h2"
REG = "registry/h2"
SRC_TAG = "H2 OTA 1.0.3.1 ai_sport 2.5.4.88"

# 515 HumanTeleop entry latent: the L2-normalised encoder output of default.csv the firmware feeds (bench capture t515)
# BeyondMimic clips that do not complete on h2_bm (offline replay of the web driver, 2026-12-06) and per-clip notes
BEYOND_FAIL = {155, 181}
BEYOND_NOTE = {120: "; goes down to the floor and gets back up", 155: "; archived: an aerial (feet 2 m up), falls at take-off",
               181: "; archived: falls at 5.7 s on the corrected model (pelvis 8.55 kg + unitree_ros wrists; each alone completes)",
               180: "; 45 s routine"}

TELEOP_LATENT = [
    -0.15376131, -0.011526146, 0.00090464263, 0.1795591, 0.043652643, -0.14152732, 0.089356907, 0.036013406,
    -0.059482146, -0.14026752, -0.16782664, 0.26470035, -0.17910671, -0.093356594, 0.18984944, -0.10119651,
    -0.078414693, -0.11173993, 0.035212647, 0.085410878, 0.12917519, 0.15285543, 0.1867197, -0.17382279,
    -0.12596002, -0.15293056, -0.053355824, -0.10956198, -0.025778959, -0.066760354, 0.063621864, -0.10226922,
    0.2404075, -0.2143725, 0.075906441, -0.072384618, -0.022213344, -0.11155001, 0.05247768, -0.21506159,
    -0.085772924, -0.031397961, -0.21918289, 0.16034499, -0.056771219, -0.16600151, -0.068680838, -0.081602089,
    -0.11549319, 0.11313156, -0.00019945618, -0.11085243, 0.012633554, 0.052051611, -0.042876661, -0.11932099,
    -0.12164865, 0.093710423, 0.23829469, 0.10079806, 0.11789659, -0.16278119, 0.092763498, -0.019169426,
]


def read_cfg(path):
    raw = open(path, "rb").read()
    if raw[:3] == b"FMX":
        sys.path.insert(0, os.path.join(REPO, "scripts"))
        import fmx  # noqa: E402
        raw = fmx.decrypt_file(path)
    return raw


def yload(path):
    return yaml.safe_load(read_cfg(path)) or {}


def convert(src_mnn, dst_onnx):
    os.makedirs(os.path.dirname(dst_onnx), exist_ok=True)
    if os.path.exists(dst_onnx) and os.path.getmtime(dst_onnx) >= os.path.getmtime(src_mnn):
        return
    r = subprocess.run([sys.executable, os.path.join(REPO, "scripts", "mnn_graph_to_onnx.py"), src_mnn, "--out",
                        dst_onnx], capture_output=True, text=True)
    ok = [ln for ln in r.stdout.splitlines() if ln.strip().startswith("OK")]
    if r.returncode or not ok or not os.path.exists(dst_onnx):
        raise SystemExit(f"conversion failed: {src_mnn}\n{r.stdout}\n{r.stderr}")
    print("  " + ok[0].strip()[:110])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help=".../unitree/module/ai_sport (holds fsm/, policies/)")
    a = ap.parse_args()
    pol = os.path.join(a.src, "policies")
    need: dict[str, str] = {}            # asset rel path -> source file (net: .onnx copied / .mnn converted)
    data: dict[str, str] = {}            # asset rel path -> source data file (copied)

    def net(ref):
        """`../policies/x/y.onnx|mnn` (config-relative) or a path under policies/ -> onnx asset path"""
        ref = ref.strip().replace("../policies/", "").lstrip("/")
        rel = f"{ASSET}/{os.path.splitext(ref)[0]}.onnx"
        need[rel] = os.path.join(pol, ref)
        return rel

    def traj(ref, base=None):
        """Copy a firmware CSV and return its asset path; refs may be policies-relative or config-dir-relative."""
        src = os.path.normpath(os.path.join(base or pol, ref))
        rel = f"{ASSET}/{os.path.relpath(src, a.src)}"
        data[rel] = src
        return rel

    entries = []

    def pack(name, fsm, scheme, main_rel, label, note, cfg, aux=None, files=None, extra=None, actions=None,
             dof=None, step_dt=0.02, runnable=True, robot="h2"):
        h = {"firmware": True, "fsm_id": fsm, "obs_scheme": scheme, "cfg": cfg}
        if aux: h["aux_models"] = aux
        if files: h["aux_files"] = files
        if extra: h.update(extra)
        c = {"name": name, "robot": robot, "family": "h2_fw", "source": SRC_TAG,
             # 1 kHz plant like the h2vm bench (the firmware's own stack on this model)
             "control": {"step_dt": step_dt, "sim_dt": 0.001},
             "policy": {"path": main_rel, "num_act": dof or 31}, "h2": h,
             "control_ui": {"actions": actions or []}}
        path = f"{REG}/{name}.yaml"
        os.makedirs(os.path.dirname(os.path.join(REPO, path)), exist_ok=True)
        with open(os.path.join(REPO, path), "w") as f:
            f.write(f"# H2 FSM {fsm} {label}: {note}\n")
            yaml.safe_dump(c, f, sort_keys=False, width=120, default_flow_style=None)
        entries.append({"name": name, "family": "h2_fw", "robot": robot, "dof": 31, "policy": main_rel,
                        "runnable": runnable, "config": path, "note": f"{label} — {note}", "fsm_id": fsm})

    # ---- 601 HybridWalk (ONNX; the x / y / default sessions of the shipped config are one file) ----
    hw = yload(os.path.join(pol, "hybrid_walk", "h1_3_config_amp.yaml"))
    hw.pop("mimic", None)
    pack("hybrid_walk/601_hybrid_walk", 601, "hybrid_walk", net(hw["inference"]["policy_path_default"]), "HybridWalk",
         "the stock walker (23 actions: legs, waist, shoulders, elbows); steps from ~0.5 m/s commands", hw)
    for d in sorted(os.listdir(os.path.join(pol, "hybrid_walk"))):
        f = os.path.join("hybrid_walk", d, "actor_1.onnx")
        if os.path.isfile(os.path.join(pol, f)) and net(f) != net(hw["inference"]["policy_path_default"]):
            tag = d.split("_", 2)[-1]
            pack(f"hybrid_walk/601_{d[:10]}_{tag}", 601, "hybrid_walk", net(f), "HybridWalk",
                 f"unreferenced checkpoint {d} under the shipped config", hw)

    # ---- 703 PhaseWalk ----
    pw = yload(os.path.join(pol, "arm_walk", "fsm_phase_walk_config.yaml"))
    pw_net = next(v for k, v in pw.items() if isinstance(v, str) and v.endswith(".onnx"))
    pack("phase_walk/703_phase_walk", 703, "phase_walk", net(pw_net), "PhaseWalk",
         "legs + waist walker (15 actions), arms held at the locked pose (arm-SDK capable state)", pw)
    for d in sorted(os.listdir(os.path.join(pol, "arm_walk"))):
        f = os.path.join("arm_walk", d, "actor_1.onnx")
        if os.path.isfile(os.path.join(pol, f)) and net(f) != net(pw_net):
            # The firmware loads only the shipped checkpoint (2026-05-11). 04-09 and 05-09 were trained with non-zero
            # gait-command inputs (their first-layer weights on those 4 columns are trained; 05-11 / 05-18 keep the
            # untouched init), but the firmware feeds 0 there (observation scale 0): 04-09 leans 17-26 deg and drifts
            # even standing (web, 2026-12-06) -> archived; 05-09 still walks within 6 deg.
            ood = d.startswith("2026-04-09") or d.startswith("2026-05-09")
            pack(f"phase_walk/703_{d[:10]}_{d.split('_', 2)[-1].rstrip('_')}", 703, "phase_walk", net(f), "PhaseWalk",
                 f"unreferenced checkpoint {d} under the shipped config"
                 + ("; trained with gait-command inputs the firmware zeroes" if ood else ""), pw,
                 extra={"phase_start": d.startswith("2026-04-09")} if d.startswith("2026-04-09") else None,
                 runnable=not d.startswith("2026-04-09"))

    # ---- 515 HumanTeleop, no teleop stream (bench capture t515: the stock scheduler has no transition into 515; the
    # h2vm bench added 601 -> 515 in a patched copy of the binary). Without rt/fsm/teleop/cmd the firmware encodes the
    # static default trajectory (default.csv) ONCE at entry: trajs_raw (2 x 56, robot-state independent) -> encoder ->
    # L2-normalised 64-d latent (hypersphere); each tick the router returns 8 expert distances and the NEAREST expert
    # (argmin) decodes. With this latent the router picks expert 1 by a wide margin (0.043 vs 0.234), so the pack ships
    # the router + expert 1 only (the other seven experts are ~150 MB). TELEOP_LATENT = the normalised encoder output
    # the firmware fed (cmd[0:64]), verbatim from the capture.
    tele = yload(os.path.join(pol, "teleop", "fsm_config.yaml"))
    tele_nets = {role.replace("moe_", ""): ref for row in tele["policy_files"] for role, (ref, _b) in row.items()}
    dq = [float(v) for v in open(os.path.join(pol, "teleop", "default.csv")).readline().split(",")]
    pack("teleop/515_teleop", 515, "teleop_moe", net(tele_nets["expert1"]), "HumanTeleop",
         "no teleop stream: the default trajectory encoded at entry, nearest-expert MoE decoder; stands in place",
         tele, aux={"router": net(tele_nets["router"])},
         extra={"teleop": {"latent": TELEOP_LATENT, "experts": {"1": "main"},
                           # default.csv root quaternion is x y z w -> w x y z
                           "ref_quat": [dq[6], dq[3], dq[4], dq[5]]}})

    # ---- 100 BeyondMimic API library, on the h2_bm model (scene_bm.xml: BeyondMimic training armature). Blocked by
    # the stock scheduler; bench test (FSM 100 unblocked): the stock firmware falls, entering from standing on the
    # zero-armature plant, and 204-209 kill ai_sport. In the web: the firmware observation (captures b123 / b153),
    # seated in each clip's first frame with its velocities (BeyondMimic resets into the reference state), and per-joint
    # armature = stiffness / (2*pi*10 Hz)^2 -> 22 of 23 clips complete offline. Not: 155 (an aerial, feet 2 m up). ----
    bc = yload(os.path.join(pol, "beyond_mimic", "fsm_cfg.yaml"))
    ba = yload(os.path.join(pol, "beyond_mimic", "api_id.yaml"))
    bm_clips, bm_nets = [], {}
    for row in ba["models"]:
        for api_id, metadata_ref in row.items():
            md = yload(os.path.join(pol, "beyond_mimic", os.path.basename(metadata_ref)))
            stem = os.path.basename(metadata_ref).replace("_metadata.yaml", "").replace("policy_metadata.", "policy.").replace(".yaml", "")
            candidates = [stem + ".mnn"]
            if stem == "lianji2-006": candidates.insert(0, "lianji2-006_new.mnn")
            model_file = next(f for f in candidates if os.path.isfile(os.path.join(pol, "beyond_mimic", f)))
            rule = ba["api"].get(api_id, {})
            start, end = rule.get("range", ba["api"]["default"]["range"])
            if end < 0: end = int(md["total_steps"]) + end
            tag = stem.replace("policy.", "").replace("2025-12-", "")
            if api_id not in BEYOND_FAIL:
                bm_nets[f"bm_{api_id}"] = net(f"../policies/beyond_mimic/{model_file}")
                bm_clips.append({"api": api_id, "net": f"bm_{api_id}", "metadata": md, "start": start, "end": end,
                                 "ground_start": api_id == 120})
            # single-clip packs: archived, superseded by the API library pack below (same driver, same clips)
            pack(f"beyond_mimic/100_{api_id}_{tag}", 100, "beyond_mimic",
                 net(f"../policies/beyond_mimic/{model_file}"), "BeyondMimic",
                 f"API {api_id}, embedded reference rows {start}–{end}" + BEYOND_NOTE.get(api_id, ""), bc,
                 extra={"next_policy": "traj_loco/504_traj_loco",
                        "beyond": {"metadata": md, "api_id": api_id, "start": start, "end": end,
                                   "ground_start": api_id == 120}}, runnable=False, robot="h2_bm")

    # ---- Non-neural pose FSMs (a tiny walking ONNX is carried as the pack checkpoint but not loaded). Archived
    # (runnable: false): open-loop joint PD without balance (Run() reads no IMU), gantry-only states — not useful in
    # the web. ----
    pose_net = net(hw["inference"]["policy_path_default"])
    for name, fsm, source, kind in (("fix_stand/4_fix_stand", 4, "fsm_fix_stand.yaml", "fix_stand"),
                                    ("sit/3_sit", 3, "fsm_sit.yaml", "sit"),
                                    ("protection/2_protection", 2, "fsm_protection.yaml", "protection")):
        pc = yload(os.path.join(a.src, "fsm", source))
        pack(name, fsm, "pose", pose_net, kind.replace("_", " ").title(),
             f"firmware measured-pose transition over {pc['total_time']} s, then hold (no balance: runs on the hoist)",
             pc, extra={"pose": {"kind": kind, "total_time": pc["total_time"]}}, step_dt=pc["control_dt"], runnable=False,
             actions=[{"group": "Sit", "items": [{"combo": "Start", "label": "hip-pitch lock on / off (after the sit-down)"}]}]
             if kind == "sit" else None)

    ready_q = [-0.1301, -0.0054, 0.0557, 0.2063, 0.0042, 0.5221,
               -0.1307, 0.0083, -0.0524, 0.2066, -0.0042, 0.5224, 0.0008, 0.0013, -0.0004,
               0.0222, 0.0521, 0.0122, 1.4323, 0.1634, 0.1161, 0.2147,
               0.0211, -0.0474, -0.0077, 1.4317, -0.1799, 0.1184, -0.2347, 0.7583, 0.0142]
    ready_kp = [200, 200, 200, 200, 0, 0, 200, 200, 200, 200, 0, 0, 99.1, 99.1, 198.2,
                99.1, 75.08, 75.08, 75.08, 75.08, 14.25, 14.25, 99.1, 75.08, 75.08, 75.08, 75.08, 14.25, 14.25, 20, 20]
    ready_kd = [10, 10, 10, 10, 0.42, 5.19, 10, 10, 10, 10, 0.42, 5.19, 6.31, 6.31, 12.62,
                6.31, 4.8, 4.8, 4.8, 4.8, 0.91, 0.91, 6.31, 4.8, 4.8, 4.8, 4.8, 0.91, 0.91, 1, 1]
    pack("ready_box/1101_ready_box", 1101, "pose", pose_net, "ReadyBox",
         "shipping pose captured from the firmware: bent elbows, head down, then hold", {},
         extra={"pose": {"kind": "ready_box", "total_time": 1.0, "target": ready_q,
                         "kp": ready_kp, "kd": ready_kd}}, runnable=False)

    # ---- 701 WalkNew (the shipped binary selects the H2-Plus 84-observation network) ----
    wn = yload(os.path.join(pol, "walk_new", "h2p_walk_new.yaml"))
    pack("walk_new/701_walk_new", 701, "walk_new", net(wn["model"]), "WalkNew",
         "remote-stick walker (the binary loads h2p_walk_new.yaml): torso + pelvis IMU, 10-frame history; bench match "
         "0.92/0.89 m/s at half stick, 1.45/1.46 at full", wn)

    # ---- 504 TrajLoco (registered by the firmware, although its stock scheduler has no inbound transition) ----
    tc = yload(os.path.join(pol, "traj_loco", "fsm_config.yaml"))
    pack("traj_loco/504_traj_loco", 504, "traj_loco", net(tc["policy_files"][0]["traj_loco"][0]), "TrajLoco",
         "latent/path locomotion with learned velocity estimation; exposed directly in the web policy list", tc,
         aux={"estimator": net(tc["policy_files"][1]["traj_loco_estimator"][0])})

    # ---- 100 BeyondMimic as an API library: idles on the 504 walker (where the firmware goes after each clip);
    # each API button plays its clip from where the robot stands, then back to the walker. Labels: clip-name
    # translations (TIYUE jump kick, ZHUTUIHENGTI support-leg side kick, ZUHEQUAN punch combo, lianji combo,
    # kuaisupao sprint) and, for the run-id clips, what the reference does (120 floor + get-up, 180/181 45 s
    # routines); the other run-id clips are unnamed "Move". 126 / 153, 122 / 154 and 128 / 155 are the same
    # motions (separately trained). ----
    bm_names = {120: "Floor & get up", 122: "Jump kick 1", 126: "Jump kick 2", 153: "Jump kick 3",
                154: "Jump kick 4", 128: "Aerial kick", 176: "Side kick 1", 177: "Side kick 2",
                178: "Punch combo", 204: "Combo 1", 205: "Combo 2", 206: "Combo 3", 207: "Combo 4", 209: "Combo 5",
                208: "Sprint 12 m", 180: "Routine 1", 181: "Routine 2"}
    bm_groups = [("Kicks & jumps", [122, 126, 153, 154, 128, 176, 177]), ("Moves", [121, 123, 127, 129, 130]),
                 ("Combos", [178, 204, 205, 206, 207, 209]), ("Long", [180, 208, 120])]
    have = {c["api"] for c in bm_clips}
    bm_actions = [{"group": g, "items": [{"combo": f"api:{a}", "label": f"{bm_names.get(a, 'Move')} · {a}"}
                                         for a in apis if a in have]} for g, apis in bm_groups]
    assert sorted(a for _, apis in bm_groups for a in apis if a in have) == sorted(have)
    pack("beyond_mimic/100_beyond_mimic", 100, "beyond_library", net(tc["policy_files"][0]["traj_loco"][0]),
         "BeyondMimic", f"API library ({len(bm_clips)} clips, SetPunchApi 120–209): walks on 504 TrajLoco (sticks) "
         "between clips", bc,
         aux={"estimator": net(tc["policy_files"][1]["traj_loco_estimator"][0]), **bm_nets},
         extra={"idle": {"firmware": True, "fsm_id": 504, "obs_scheme": "traj_loco", "cfg": tc},
                # web: wrists held at 0 (the references roll the forearms against the policy's own default pose)
                "wrists": "zero", "clips": bm_clips},
         actions=bm_actions, robot="h2_bm")

    # ---- 802 Getup / 803 Liedown (the same 73-cmd decoder and reference format as HumanMimic) ----
    gu = yload(os.path.join(pol, "getup", "fsm_getup_config.yaml"))
    ld = yload(os.path.join(pol, "getup", "fsm_liedown_config.yaml"))
    getup_net = net("../policies/getup/getup.mnn")
    getup_files = {"faceup": traj(gu["faceup_traj_name"]), "facedown": traj(gu["facedown_traj_name"])}
    down_q = {"faceup": gu["back_down_jpos"] + [0, 0], "facedown": gu["front_down_jpos"] + [0, 0]}
    down_quat = {"faceup": [2 ** -0.5, 0, -(2 ** -0.5), 0],
                 "facedown": [2 ** -0.5, 0, 2 ** -0.5, 0]}
    for side in ("faceup", "facedown"):
        pack(f"getup/802_{side}", 802, "getup", getup_net, "Get up",
             f"pre-transition to the default pose, then the {side} get-up clip; returns to HybridWalk", gu,
             files=getup_files, extra={"next_policy": "hybrid_walk/601_hybrid_walk", "getup": {
                 "faceup": "faceup", "facedown": "facedown", "start": side,
                 "start_q": down_q, "start_quat": down_quat, "pre_ticks": 250, "blend_ticks": 30}})
        clip_role = "liedown_faceup" if side == "faceup" else "liedown_facedown"
        clip_src = ld["default_traj_name"] if side == "faceup" else "../offline_trajectories/liedown_getup/vq_liedown_facedown.csv"
        stand_q = list(hw["control"]["full_default_pose"]) + [0, 0]
        pack(f"liedown/803_{side}", 803, "liedown", getup_net, "Lie down",
             f"{side} lie-down clip, then passive damping; Get up hands over to 802", ld,
             files={"clip": traj(clip_src)}, extra={"stand_q": stand_q, "getup_policy": f"getup/802_{side}",
                                                    "liedown": {"clip": "clip"}})

    # ---- 550 HumanMimicGlobal: stance decoder + the four motions enabled in public/motion.yaml ----
    gg = yload(os.path.join(pol, "human_mimic_global", "fsm_human_mimic_global_config.yaml"))
    gm = yload(os.path.join(pol, "human_mimic_global", "public", "motion.yaml"))
    global_base = os.path.join(pol, "human_mimic_global")
    global_files = {"stance": traj("stance/stance.csv", global_base)}
    motions, items = [], []
    button_name = {"button_R1_": "R1", "button_R2_": "R2", "button_L1_": "L1", "button_L2_": "L2",
                   "button_UP_": "Up", "button_DOWN_": "Down", "button_LEFT_": "Left", "button_RIGHT_": "Right",
                   "button_SELECT_": "Select", "button_START_": "Start"}
    for i, (name, spec) in enumerate(gm.items()):
        role = f"m{i}"
        global_files[role] = traj(f"public/{name}.csv", global_base)
        parts = [button_name[b] for b in spec["buttons"]]
        mods = [b for b in ("R1", "R2", "L1", "L2") if b in parts]
        keys = [b for b in parts if b not in mods]
        combo = "+".join(mods + keys)
        motions.append({"file": role, "combo": combo, "api": spec["api_id"], "fps": spec["fps"],
                        "start": spec["time_start"], "end": spec["time_end"], "mask_root_pos": spec["mask_root_pos"]})
        items.append({"combo": combo, "label": f"{spec['api_id']}: {name}"})
    pack("human_mimic_global/550_public_dances", 550, "mimic_playback",
         net("../policies/human_mimic_global/public/decoder.mnn"), "HumanMimicGlobal",
         "public dance library (402–405), stance decoder while idle; R1 + direction starts each clip", gg,
         aux={"stance": net("../policies/human_mimic_global/stance/decoder.mnn")}, files=global_files,
         extra={"playback": {"stance": "stance", "stance_net": "stance", "motions": motions}},
         actions=[{"group": "Public dances", "items": items}])

    # ---- 503 HumanMimic2: the older public-dance FSM (blocked by the stock scheduler, directly runnable here) ----
    h2m2 = yload(os.path.join(pol, "human_mimic", "fsm_human_mimic2_config.yaml"))
    m2files = {"stance": traj("../offline_trajectories/public_dance/stance.csv")}
    m2motions = []
    for i, (name, spec) in enumerate(gm.items()):
        role = f"m{i}"
        m2name = name.replace("_shoulder_head_modified", "_head_modified").replace("1_2X", "1_2x")
        m2files[role] = traj(f"../offline_trajectories/public_dance/{m2name}.csv")
        m2motions.append(dict(motions[i], file=role, net="main"))
    pack("human_mimic2/503_public_dances", 503, "mimic_playback",
         net("../policies/human_mimic/public_dance_0601.25k.mnn"), "HumanMimic2",
         "older public-dance FSM with its own stance and dance decoders (stock scheduler blocks 503)", h2m2,
         aux={"stance": net("../policies/human_mimic/mimic_base_2026.mnn")}, files=m2files,
         extra={"playback": {"stance": "stance", "stance_net": "stance", "stance_mask_root_pos": True,
                             "motions": m2motions}}, actions=[{"group": "Public dances", "items": items}])

    # ---- 502 HumanMimic fight library (fsm_inbox_config: "502=KHumanMimic") ----
    # offline_trajs rows are [fps, rot_detect, cool_time_s, api]. Idle (no clip) is NOT a clip replay: the firmware runs
    # `punch_adapt_walk` (h2p_punch_free_walk_decoder, cmd 76 = vq_walk's last latent + the stick velocity rotated by
    # twist_dir_offset (25 deg) with init_lin_command_bias, zero position error and an identity rotation), i.e. a
    # stick-driven omni-walker in the guard stance (lambda#4 of initializeNetAndFunc, 0x24cb20). Clips use punch_base.
    # Stock remote: L2+Down -> front_get_down (api 201), L2+Up -> get up (front / back clip by lying side). The
    # config's per-motion remote buttons are commented out ("OLD MOTIONS"); the web binds those legacy single-press
    # combos (R1/R2 + d-pad / Select) so a pad can trigger the motions, the double-click ones stay API-only.
    hm = yload(os.path.join(pol, "human_mimic", "fsm_human_mimic_config.yaml"))
    fight_files = {"stance": traj(hm["default_traj_name"]),
                   "getup_front": traj(hm["front_get_up_traj_name"]), "getup_back": traj(hm["back_get_up_traj_name"])}
    fight_groups = [  # (group, apis); categories from the clips (bench-free: clip length / travel, cooldown class)
        ("Hand strikes", [0, 1, 2, 3]), ("Kicks", [20, 21, 22, 23]), ("Power strikes", [40, 41]),
        ("Dodges", [60, 61, 62, 63, 64]), ("Taunts", [80, 81, 82]), ("Floor", [201])]
    legacy_combo = {0: "R1+Up", 1: "R1+Left", 2: "R1+Right", 3: "R1+Down", 20: "R2+Up", 21: "R2+Left",
                    22: "R2+Right", 23: "R2+Down", 40: "R1+Select", 41: "R2+Select", 201: "L2+Down"}
    legacy_double = {60: "double Up", 61: "double Left", 62: "double Right", 63: "double Down", 81: "double B",
                     82: "double A"}
    fight_motions, by_api = [], {}
    for row in hm["offline_trajs"]:
        for path, params in row.items():
            if path == hm["default_traj_name"] or len(params) < 4 or not isinstance(params[3], int): continue
            role = f"m{len(fight_motions)}"
            api = params[3]
            fight_files[role] = traj(path)
            motion = {"file": role, "api": api, "fps": params[0], "mask_root_pos": True}
            if api in legacy_combo: motion["combo"] = legacy_combo[api]
            if api == 201: motion["down"] = True          # ends lying face down: hold it until L2+Up
            fight_motions.append(motion)
            by_api[api] = (os.path.splitext(os.path.basename(path))[0].replace("vq_", ""), params[2])
    # short button names (the combo / api is shown under each button): categories from the clips (length, travel,
    # cooldown class); the dodge directions follow the legacy double-tap d-pad binding
    fight_names = {0: "Strike 1", 1: "Strike 2", 2: "Strike 3", 3: "Strike 4", 20: "Kick 1", 21: "Kick 2",
                   22: "Kick 3", 23: "Kick 4", 40: "Power strike", 41: "Lunge strike", 60: "Dodge forward",
                   61: "Dodge left", 62: "Dodge right", 63: "Step back", 64: "Dodge in place", 80: "Taunt 1",
                   81: "Taunt 2", 82: "Taunt 3", 201: "Get down (front)"}
    fight_actions = []
    for group, apis in fight_groups:
        items = [{"combo": legacy_combo.get(api, f"api:{api}"), "label": f"{fight_names.get(api, 'Motion')} · {api}"}
                 for api in apis if api in by_api]
        fight_actions.append({"group": group, "items": items})
    fight_actions[-1]["items"].append({"combo": "L2+Up", "label": "Get up"})
    pack("human_mimic/502_fight_library", 502, "mimic_playback",
         net("../policies/human_mimic/2025-12-25_22-03-39_punch_sz_mask_pos_4gpu_decoder.mnn"), "HumanMimic",
         f"guard-stance free walk (sticks) plus {len(fight_motions)} fight motions (stock scheduler blocks 502)", hm,
         aux={"free_walk": net("../policies/human_mimic/h2p_punch_free_walk_decoder.mnn")},
         files=fight_files, extra={"playback": {
             "stance": "stance",
             "idle_walk": {"net": "free_walk", "rot_deg": hm["twist_dir_offset"],
                           "bias": hm["init_lin_command_bias"] + [hm["init_ang_command_bias"]],
                           "max": [float(v) for v in hm["loco_params"][0][0]], "min_vx": hm["min_linx_v"],
                           "cutoff_hz": hm["remote_command_cut_off_frequency"], "step": hm["twist_decay_step"],
                           "min_v": list(hm["min_valid_lin_vel"]), "min_w": hm["min_valid_ang_vel"],
                           "offset": list(hm["joint_offset_at_adapt_walk"])},
             "getup": {"front": "getup_front", "back": "getup_back", "combo": "L2+Up", "fps": 50},
             # mask_wrist: true -> the firmware drops the clips' wrist columns (flat open palms = "claws" on this
             # model's open hands); the web follows them (a deliberate deviation, smoothed into the idle 0)
             "ref_wrists": True,
             "motions": fight_motions}},
         actions=fight_actions)

    # ---- 1100 Inbox: each stage is independently selectable, and box-up hands back to HybridWalk ----
    ic = yload(os.path.join(pol, "inbox", "fsm_inbox_config.yaml"))
    inbox_net = net("../policies/inbox/policy.mnn")
    march_net = net("../policies/inbox/policy_march.mnn")
    inbox_stages = [
        ("march_in_place", march_net, "../offline_trajectories/inbox/vq_h2_march_in_place.csv", 0, False,
         "one marching cycle, then hold the wide boxing stance"),
        ("box_down", inbox_net, "../offline_trajectories/inbox/vq_h2_box_down_ultra_high.csv", 7.82, False,
         "raise the arms and fold into the shipping-box squat; hold the final pose"),
        ("box_up", inbox_net, "../offline_trajectories/inbox/vq_h2_box_up_ultra_high.csv", 0, True,
         "rise from the shipping-box squat and return to HybridWalk"),
    ]
    for stage, stage_net, src, end, finish, note in inbox_stages:
        motion = {"file": "clip", "fps": 50, "mask_root_pos": True}
        if end: motion["end"] = end
        extra = {"playback": {"motions": [motion], "done_on_end": finish, "maneuver": stage != "march_in_place"}}
        if finish: extra["next_policy"] = "hybrid_walk/601_hybrid_walk"
        pack(f"inbox/1100_{stage}", 1100, "mimic_playback", stage_net, "Inbox", note, ic,
             files={"clip": traj(src)}, extra=extra)

    os.makedirs(os.path.join(REPO, REG), exist_ok=True)
    with open(os.path.join(REPO, REG, "index.json"), "w") as f:
        json.dump({"robot": "h2", "source": SRC_TAG, "policies": entries}, f, indent=2)
    print(f"registry: {sum(e['runnable'] for e in entries)} runnable, {sum(not e['runnable'] for e in entries)} obsolete")
    for rel, src in sorted(need.items()):
        dst = os.path.join(REPO, rel)
        if src.endswith(".onnx"):
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
                shutil.copyfile(src, dst)
        else:
            convert(src, dst)
    for rel, src in sorted(data.items()):
        dst = os.path.join(REPO, rel)
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        if not os.path.exists(dst) or os.path.getmtime(dst) < os.path.getmtime(src):
            shutil.copyfile(src, dst)


if __name__ == "__main__":
    main()
