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

    entries = []

    def pack(name, fsm, scheme, main_rel, label, note, cfg, aux=None, files=None, extra=None, actions=None,
             dof=None):
        h = {"firmware": True, "fsm_id": fsm, "obs_scheme": scheme, "cfg": cfg}
        if aux: h["aux_models"] = aux
        if files: h["aux_files"] = files
        if extra: h.update(extra)
        c = {"name": name, "robot": "h2", "family": "h2_fw", "source": SRC_TAG,
             # 1 kHz plant like the h2vm bench (the firmware's own stack on this model)
             "control": {"step_dt": 0.02, "sim_dt": 0.001},
             "policy": {"path": main_rel, "num_act": dof or 31}, "h2": h,
             "control_ui": {"actions": actions or []}}
        path = f"{REG}/{name}.yaml"
        os.makedirs(os.path.dirname(os.path.join(REPO, path)), exist_ok=True)
        with open(os.path.join(REPO, path), "w") as f:
            f.write(f"# H2 FSM {fsm} {label}: {note}\n")
            yaml.safe_dump(c, f, sort_keys=False, width=120, default_flow_style=None)
        entries.append({"name": name, "family": "h2_fw", "robot": "h2", "dof": 31, "policy": main_rel,
                        "runnable": True, "config": path, "note": f"{label} — {note}", "fsm_id": fsm})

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
            pack(f"phase_walk/703_{d[:10]}_{d.split('_', 2)[-1].rstrip('_')}", 703, "phase_walk", net(f), "PhaseWalk",
                 f"unreferenced checkpoint {d} under the shipped config", pw)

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
