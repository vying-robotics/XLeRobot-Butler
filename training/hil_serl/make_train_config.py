"""SAC train config (learner + actor) for first HIL-SERL task, from env config (kept in sync by regenerating).

configs/env_right_pink_eraser.json's env (robot, leader takeover, crops, bounds, reset) plus:
    dataset    offline buffer local/hil_offline_right_pink_eraser (build_offline_buffer.py)
    policy     gaussian_actor:
                head crop + right wrist (3 x 128 x 128) + observation.state (6 view joints) in,
                a 3-D end-effector delta out, gripper as 3 discrete actions (action's last value);
               frozen ResNet-10 encoder (the detector's backbone, in HF cache);
               normalization stats per feature
                (ImageNet for images, offline buffer's state range padded 10 deg, gripper closure 0-30, deltas -1..1)
    algorithm  SAC, LeRobot's defaults but temperature_init 0.01 (its guide's starting point)
    reward     env's classifier: detector v2 at --classifier (a path on robot: copy model there),
               behind the release gate (run_hil.py), threshold from env config (0.7)
    learner    --learner-host: actor (on robot) connects there; learner (on workstation with GPU) listens on it
    buffers    on CPU, online 30,000 transitions, offline 4,000:
                LeRobot preallocates each at capacity in float32
                (100,000 x 2 images x 3 x 128 x 128 = ~39 GB: CUDA out of memory in first learner smoke test)

    python3 training/hil_serl/make_train_config.py --classifier /data/hil/reward_pink_eraser_tray_v2
    -> training/hil_serl/configs/train_right_pink_eraser.json
"""
import argparse
import glob
import json
from pathlib import Path

HERE = Path(__file__).parent
L = Path.home() / ".cache/huggingface/lerobot/local"
IMAGENET = {"mean": [0.485, 0.456, 0.406], "std": [0.229, 0.224, 0.225]}


def state_range(repo: str, pad: float = 10.0) -> dict:
    """Offline buffer's observation.state min / max, joints padded by pad degrees, gripper closure 0..30."""
    import numpy as np
    import pandas as pd

    files = glob.glob(str(L / repo / "data" / "**" / "*.parquet"), recursive=True)
    s = np.stack(pd.concat(pd.read_parquet(f, columns=["observation.state"]) for f in files)["observation.state"].values)
    lo, hi = s.min(0) - pad, s.max(0) + pad
    lo[5], hi[5] = 0.0, 30.0
    return {"min": [round(float(v), 1) for v in lo], "max": [round(float(v), 1) for v in hi]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--env", default=str(HERE / "configs" / "env_right_pink_eraser.json"))
    parser.add_argument("--dataset", default="hil_offline_right_pink_eraser")
    parser.add_argument("--classifier", default="/data/hil/reward_pink_eraser_tray_v2",
                        help="detector folder on the robot (pretrained_model inside a run's checkpoint)")
    parser.add_argument("--learner-host", default="workstation.local")
    parser.add_argument("--out", default=str(HERE / "configs" / "train_right_pink_eraser.json"))
    args = parser.parse_args()

    env = json.loads(Path(args.env).read_text())["env"]
    env = {"type": "gym_manipulator", **env}   # a choice field in the train config (plain in GymManipulatorConfig)
    env["processor"]["reward_classifier"]["pretrained_path"] = args.classifier
    image = {"type": "VISUAL", "shape": [3, 128, 128]}
    cfg = {
        "job_name": "hil_right_pink_eraser",
        "seed": 1000,
        "batch_size": 256,
        "num_workers": 4,
        "steps": 100000,
        "log_freq": 100,
        "save_checkpoint": True,
        "save_freq": 2000,
        "dataset": {"repo_id": f"local/{args.dataset}", "root": None},
        "env": env,
        "policy": {
            "type": "gaussian_actor",
            "device": "cuda",
            "storage_device": "cpu",       # buffers are float32, preallocated: GPU storage ran out of memory
            "push_to_hub": False,
            "input_features": {"observation.images.head": image, "observation.images.right_wrist": image,
                               "observation.state": {"type": "STATE", "shape": [6]}},
            "output_features": {"action": {"type": "ACTION", "shape": [3]}},
            "num_discrete_actions": 3,
            "dataset_stats": {"observation.images.head": IMAGENET, "observation.images.right_wrist": IMAGENET,
                              "observation.state": state_range(args.dataset),
                              "action": {"min": [-1.0, -1.0, -1.0], "max": [1.0, 1.0, 1.0]}},
            "vision_encoder_name": "helper2424/resnet10",
            "freeze_vision_encoder": True,
            "image_encoder_hidden_dim": 32,
            "shared_encoder": True,
            "online_steps": 100000,
            "online_buffer_capacity": 30000,   # ~50 min at 10 Hz, ~11.8 GB RAM (2 images x 3 x 128 x 128 float32)
            "offline_buffer_capacity": 4000,   # >= offline buffer's 2,945 transitions, ~1.6 GB
            "online_step_before_learning": 100,
            "actor_learner_config": {"learner_host": args.learner_host, "learner_port": 50051,
                                     "policy_parameters_push_frequency": 4},
        },
        "algorithm": {"type": "sac", "temperature_init": 0.01},
        "trackio": {"enable": True, "project": "xlerobot"},
    }
    Path(args.out).write_text(json.dumps(cfg, indent=2) + "\n")
    print(args.out)


if __name__ == "__main__":
    main()
