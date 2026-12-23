# Vampire Survivors Trainer

A local, vision-based Python trainer for Vampire Survivors. It controls the visible game window, collects XP gems, avoids threats, chooses upgrades across the standard level-up menu, a six-card themed choice, and the four-column Weapon Selection screen, and learns movement with a small visual DQN. Training progress can be viewed from a LAN dashboard.

## Requirements

- Vampire Survivors installed through Steam and open in the same desktop session as the trainer
- Linux Mint or another X11 Linux desktop (Wayland is not supported by the Linux input bridge)
- Python 3.10 or newer

The Linux setup script installs system tools, Python packages, and CPU PyTorch:

```bash
bash setup_linux.sh
```

Keep the game visible at a stable resolution. Start from the title screen, or leave a run/upgrade choice open for the trainer to resume. For an unattended run:

```bash
bash run-local.sh --full-run --deep-learning
```

The trainer saves its DQN checkpoint and policy data under `data/`. Those runtime files are ignored by Git. The bundled chest sprite template is optional; without it, the trainer still handles chest reward screens but does not track unopened chests by sprite.

The DQN sees a color view of the area around the character, plus its health. While it explores, it holds each random direction for one to two seconds or follows the built-in dodge rules. A model saved by an older version has a different shape and is not loaded; training starts a new file and leaves the old one in `data/`.

Upgrade choices are learned too, separately from movement. After each run, every pick is scored by how much longer the run lasted than others that got that far, taking into account what was already owned. The first picks follow a rough ranking and the known weapon evolutions. Results are kept in `data/upgrade_history.jsonl`.

To check the learning code without the game, run `python check_learning.py` from the project environment.

## Windows

Install Python 3.12 and, for an NVIDIA card, a current NVIDIA driver. Then, from the project folder in PowerShell:

```powershell
powershell -ExecutionPolicy Bypass -File .\setup_windows.ps1 -WithDeepLearning
```

With an NVIDIA card this installs the CUDA build of PyTorch. Start a run in the game, then check detection and speed (click the game within five seconds; it sends no input):

```powershell
.\.venv\Scripts\python.exe -B .\check_setup.py
```

Train with:

```powershell
.\.venv\Scripts\python.exe -B -u .\train_agent.py --full-run --deep-learning
```

To watch from a phone or another computer on your network, start the dashboard and open `http://<this-pc-address>:8765/` there (allow it through Windows Firewall on private networks):

```powershell
.\.venv\Scripts\python.exe -B .\status_server.py
```

Clicking another window on the training PC takes focus from the game and ends the session, so watch from a second device. Use `--host 127.0.0.1` to keep the dashboard off the network.

To spare the disk, screenshots of a run stay in memory and only the last 30 seconds before each death are saved, in `run-evidence/`. Older run images are deleted automatically; the newest 20 runs are kept.

## LAN dashboard

Start the dashboard from the project directory:

```bash
.venv/bin/python status_server.py --host 0.0.0.0 --port 8765
```

Open `http://<vm-address>:8765/` from a device on the same network. The dashboard can launch the game through Steam, start training, stop and save, request a clean game close, and display live progress. It has no user authentication; use it only on a trusted private network and never expose it directly to the public internet.

**Run learning check** uses an existing checkpoint for 10 evaluation runs, 20 training runs, and 10 follow-up evaluation runs. Start from the title or Game Over screen. Both evaluations freeze learning and use the same upgrade policy. The dashboard reports the median and range of in-game survival times, plus the number of timers it could read. Checkpoints, phase reports, and evidence are saved under `data/learning-checks/`.

## Platform notes

The Linux bridge uses `xdotool`, `wmctrl`, `mss`, and Tesseract. Windows uses a separate bridge and the built-in Windows OCR; see [Windows](#windows).

## Project data and game assets

Model checkpoints, progress reports, run captures, and policy history are local runtime data and are not included. Template images are also omitted because they are crops from the game; chest tracking degrades gracefully when its local template is absent.

This repository does not include a license file.
