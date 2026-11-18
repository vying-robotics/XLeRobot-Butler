# Training

LeRobot and GR00T training configs and scripts. This folder is not a ROS package (`COLCON_IGNORE`).
Datasets and checkpoints aren't in git

## Environment (workstation)

| Item | Value |
| --- | --- |
| Conda env | `lerobot` (Python 3.12) |
| LeRobot | 0.7.1, installed from source (`pip install -e ".[core_scripts,feetech,training]"`) |
| XLeRobot plugins | `xlerobot_model` and `lerobot_robot_xlerobot_2wheels` from `XLeRobot` |
| PyTorch | 2.15.0 (CUDA 13.2) on RTX 5090; needs NVIDIA driver ≥ 580.65 (installed: 595) |
| Video | ffmpeg from conda-forge (with `libsvtav1`), torchcodec 0.17 |

Conda is not initialized in `~/.bashrc` (it would put conda's Python ahead of ROS 2). Activate it per terminal:

```bash
source ~/anaconda3/etc/profile.d/conda.sh
conda activate lerobot
```

To recreate environment:

```bash
conda create -y -n lerobot -c conda-forge --override-channels python=3.12
conda install -y -n lerobot -c conda-forge --override-channels ffmpeg
conda activate lerobot
cd ./lerobot && pip install -e ".[core_scripts,feetech,training]"
cd ../XLeRobot && pip install -e software/plugins/xlerobot_model -e software/plugins/lerobot_robot_xlerobot_2wheels
```

## Hugging Face access

Log in once per machine with `hf auth login` (a Read token, or a fine-grained token with "read access to public gated repos"). GR00T N1.7 needs two gated models; accept their licenses on Hugging Face first:

- `nvidia/GR00T-N1.7-3B` (base checkpoint)
- `nvidia/Cosmos-Reason2-2B` (vision-language backbone, loaded by every GR00T checkpoint)

Check access: `hf download nvidia/Cosmos-Reason2-2B config.json`

## Train a policy

```bash
lerobot-train \
  --dataset.repo_id=<user>/<dataset> \
  --policy.type=act \
  --policy.device=cuda \
  --policy.push_to_hub=false \
  --output_dir=runs/<run_name> \
  --job_name=<run_name> \
  --steps=<steps> \
  --batch_size=8 \
  --log_freq=50 \
  --save_freq=<steps> \
  --num_workers=4 \
  --trackio.enable=true \
  --trackio.project=xlerobot \
  --trackio.run_name=<run_name>
```

Checkpoints are saved to `runs/<run_name>/checkpoints/<step>/pretrained_model/` (`last/` points at newest).

## Training graphs (Trackio)

LeRobot logs to Trackio, its built-in TensorBoard-style dashboard. It is local and needs no account. Runs with the same `--trackio.project` show up side by side.

```bash
trackio show --project xlerobot     # opens http://127.0.0.1:7860
```

## Reference run (setup check, 2026-11-17)

| Item | Value |
| --- | --- |
| Data | `lerobot/svla_so101_pickplace` (public SO-101 pick-and-place): 50 episodes, 11 939 frames, 2 cameras + joint state |
| Policy | ACT, 52 M parameters |
| Run | 2 000 steps, batch 8: 98 s on the RTX 5090 (~20 steps/s, 3.75 GB GPU memory) |
| Loss | 9.12 → 1.13 (L1 action error 0.79 → 0.29) |
| Output | `runs/act_so101_smoke_trackio` (Trackio run `act_so101_smoke`) |

