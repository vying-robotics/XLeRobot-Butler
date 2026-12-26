#!/usr/bin/env bash
# Separate Python env for HIL-SERL (placo for kinematics, grpcio for the actor / learner), leaving the live envs as
#   they are: the workstation's conda `lerobot` (policy servers, training) and the Jetson's system Python (skill
#   runner, DAgger). Pins are LeRobot 0.7.x's own extras (pyproject: placo-dep, grpcio-dep; gym-hil is sim only).
#   Run on both machines Dec 25 (user).
#
#   training/hil_serl/setup_hil_env.sh            # workstation: conda env lerobot-hil, a clone of lerobot
#   training/hil_serl/setup_hil_env.sh jetson     # Jetson: venv /data/venvs/lerobot-hil over the system Python
#                                                   (on /data: the eMMC root had 11 GB free, Dec 25; pip cache there too)
# Then: <env python> -c "import placo, grpc; print('ok')"
#       <env python> -m pytest training/hil_serl/tests -q          (placo cases then run too)
set -euo pipefail
PKGS=("placo>=0.9.6,<0.9.16" "cmeel-urdfdom>=4,<5" "cmeel-tinyxml2<11" "grpcio>=1.73.1,<2.0.0" "protobuf>=6.31.1,<8.0.0")

if [ "${1:-workstation}" = jetson ]; then
  # System Python keeps LeRobot 0.7.0 and our plugins (xlerobot_2wheels, xlerobot_leader): see them from the venv,
  #   install only the extras into it. placo on aarch64: check that pip finds a wheel before building from source.
  # No ensurepip on the Jetson (python3.12-venv isn't installed, needs sudo): a venv without pip, filled by the user
  #   pip (>= 22.3: --python). LeRobot and our editable plugins live in the user site, which venvs leave out:
  #   site.addsitedir adds it back with its .pth hooks (editable installs). Ubuntu's dist-packages (pandas' pytz and
  #   dateutil, urllib3) come in through --system-site-packages.
  V=/data/venvs/lerobot-hil
  python3 -m venv --without-pip --system-site-packages "$V"
  echo "import site; site.addsitedir(\"$HOME/.local/lib/python3.12/site-packages\")" \
    > "$V/lib/python3.12/site-packages/user_site.pth"
  PIP_CACHE_DIR=/data/pip-cache python3 -m pip --python "$V/bin/python" install "${PKGS[@]}" pytest   # aarch64 wheels
  echo "use: $V/bin/python training/hil_serl/run_hil.py ..."
else
  source ~/anaconda3/etc/profile.d/conda.sh
  conda env list | grep -q '^lerobot-hil ' || conda create -y -n lerobot-hil --clone lerobot
  conda run -n lerobot-hil pip install "${PKGS[@]}"
  echo "use: conda run -n lerobot-hil python training/hil_serl/run_hil.py ..."
fi
