# QZ1 PHASE-1 — ONE-CELL GOOGLE COLAB TRAINER
# Run this entire cell once. It mounts Drive, installs/imports the Brain safely,
# runs tests, checks genuine data, trains/resumes, and saves checkpoints.

import os
os.environ.setdefault("OMP_NUM_THREADS", "2")
os.environ.setdefault("MKL_NUM_THREADS", "2")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import sys
import json
import time
import hashlib
import pathlib
import platform
import subprocess
import importlib
import shutil

print("=" * 78)
print("QZ1 PHASE-1 STANDALONE BRAIN — ONE-CELL SETUP")
print("=" * 78)

# ---------------------------------------------------------------------------
# 1) Google Drive mount
# ---------------------------------------------------------------------------
try:
    from google.colab import drive
except ImportError as exc:
    raise RuntimeError(
        "This program must run inside Google Colab. Open the notebook link "
        "and run this complete cell."
    ) from exc

drive.mount("/content/drive")

DRIVE_ROOT = pathlib.Path("/content/drive/MyDrive/QZ1-Brain-Phase1")
DATA_DIR = DRIVE_ROOT / "data"
RUN_DIR = DRIVE_ROOT / "runs" / "baseline-v1"
CHECKPOINT_DIR = RUN_DIR / "checkpoints"
EXPORT_DIR = RUN_DIR / "exports"
REPORT_DIR = RUN_DIR / "reports"

for folder in (DATA_DIR, CHECKPOINT_DIR, EXPORT_DIR, REPORT_DIR):
    folder.mkdir(parents=True, exist_ok=True)

# ---------------------------------------------------------------------------
# 2) Fetch the exact repository revision
# ---------------------------------------------------------------------------
REPO_URL = "https://github.com/lion36508/Q-mini_QPR.git"
SOURCE_COMMIT = "03f34d9979144e7d237bf15a95e36099f2de4259"
REPO_DIR = pathlib.Path("/content/Q-mini_QPR")

def run_live(command, *, cwd=None, env=None):
    command = [str(item) for item in command]
    print("\n$", " ".join(command), flush=True)
    process = subprocess.Popen(
        command,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    assert process.stdout is not None
    for line in process.stdout:
        print(line, end="", flush=True)
    code = process.wait()
    if code != 0:
        raise subprocess.CalledProcessError(code, command)

if not (REPO_DIR / ".git").is_dir():
    if REPO_DIR.exists() and any(REPO_DIR.iterdir()):
        raise RuntimeError(
            f"{REPO_DIR} exists but is not a Git checkout. "
            "Nothing was deleted; inspect that folder and rerun."
        )
    run_live(["git", "clone", REPO_URL, REPO_DIR])

run_live(["git", "fetch", "--depth", "1", "origin", "main"], cwd=REPO_DIR)
run_live(["git", "checkout", "--detach", SOURCE_COMMIT], cwd=REPO_DIR)

actual_revision = subprocess.check_output(
    ["git", "rev-parse", "HEAD"], cwd=REPO_DIR, text=True
).strip()
if actual_revision != SOURCE_COMMIT:
    raise RuntimeError(
        f"Wrong source revision: expected {SOURCE_COMMIT}, got {actual_revision}"
    )

# ---------------------------------------------------------------------------
# 3) Install dependencies AND explicitly expose src/ on Python's import path
#    This is the direct fix for: ModuleNotFoundError: No module named 'qmini'
# ---------------------------------------------------------------------------
SRC_DIR = REPO_DIR / "src"
QMINI_INIT = SRC_DIR / "qmini" / "__init__.py"
if not QMINI_INIT.is_file():
    raise FileNotFoundError(
        f"The QZ1 source checkout is incomplete: {QMINI_INIT} was not found."
    )

run_live(
    [
        sys.executable, "-m", "pip", "install",
        "--disable-pip-version-check", "--no-cache-dir", "-q",
        "-e", ".[training]",
    ],
    cwd=REPO_DIR,
)

# Editable installation is useful, but the explicit source path makes imports
# independent of notebook cell order or a restarted Colab kernel.
sys.path.insert(0, str(SRC_DIR))
importlib.invalidate_caches()

import torch
import numpy as np

import qmini
from qmini.core.interface import BrainConfig, SensoryPacket
from qmini.core.qz1_brain import QZ1CognitiveBrain
from qmini.training import BrainPredictiveTrainer

resolved_qmini = pathlib.Path(qmini.__file__).resolve()
expected_qmini = QMINI_INIT.resolve()
if resolved_qmini != expected_qmini:
    raise RuntimeError(
        "Python imported an unexpected qmini package. "
        f"Expected {expected_qmini}, got {resolved_qmini}"
    )

torch.set_num_threads(2)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("\nIMPORT FIX VERIFIED")
print("qmini module:", resolved_qmini)
print("Python:", platform.python_version())
print("PyTorch:", torch.__version__)
print("Source commit:", actual_revision)
print("Training device:", DEVICE)
if DEVICE.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("No CUDA GPU detected; CPU fallback selected.")

# ---------------------------------------------------------------------------
# 4) Run the repository's Phase-1 Brain tests before training
# ---------------------------------------------------------------------------
test_env = os.environ.copy()
existing_pythonpath = test_env.get("PYTHONPATH", "")
test_env["PYTHONPATH"] = str(SRC_DIR) + (
    os.pathsep + existing_pythonpath if existing_pythonpath else ""
)
run_live(
    [
        sys.executable, "-m", "unittest", "discover",
        "-s", "tests", "-p", "test_qz1_brain_standalone.py", "-v",
    ],
    cwd=REPO_DIR,
    env=test_env,
)

# ---------------------------------------------------------------------------
# 5) Small software smoke test — NOT a training dataset or saved checkpoint
# ---------------------------------------------------------------------------
print("\nRunning temporary software smoke test (not model training)...")
torch.manual_seed(20261201)

smoke_config = BrainConfig(
    d_obs=5,
    d_act=3,
    d_vit=4,
    d_alu=8,
    d_model=32,
    num_layers=1,
    num_heads=4,
    key_dim=8,
    value_dim=8,
    enable_multi_pole=False,
    enable_neuromod=True,
    enable_topological=False,
    enable_contact_loop=False,
    enable_language_bridge=False,
)
smoke_brain = QZ1CognitiveBrain(smoke_config).to(DEVICE)
smoke_packet = SensoryPacket(
    obs=torch.randn(2, 5, 5, device=DEVICE),
    prev_action=torch.randn(2, 5, 3, device=DEVICE),
    vitals=torch.randn(2, 5, 4, device=DEVICE),
    alu_feedback=torch.zeros(2, 5, 8, device=DEVICE),
    episode_reset=torch.tensor(
        [[True, False, False, False, False],
         [True, False, False, False, False]],
        dtype=torch.bool,
        device=DEVICE,
    ),
)
smoke_brain.train()
smoke_output = smoke_brain(smoke_packet)
smoke_loss = smoke_brain.compute_sequence_self_supervised_loss(
    smoke_output, smoke_packet
)
smoke_loss.backward()
if not bool(torch.isfinite(smoke_loss)):
    raise FloatingPointError("Phase-1 smoke-test loss is not finite.")
if not all(
    parameter.grad is None or bool(torch.isfinite(parameter.grad).all())
    for parameter in smoke_brain.parameters()
):
    raise FloatingPointError("Phase-1 smoke test produced non-finite gradients.")
print("Smoke test passed. Temporary parameter count:", smoke_brain.parameter_count())
print("Smoke loss:", float(smoke_loss.detach().cpu()))
del smoke_brain, smoke_packet, smoke_output, smoke_loss
if torch.cuda.is_available():
    torch.cuda.empty_cache()

# ---------------------------------------------------------------------------
# 6) Real experience data loader and strict validation
# ---------------------------------------------------------------------------
TRAIN_FILE = DATA_DIR / "train.npz"
VALID_FILE = DATA_DIR / "validation.npz"

def sha256_file(path):
    digest = hashlib.sha256()
    with pathlib.Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()

def load_experience_npz(path):
    path = pathlib.Path(path)
    if not path.is_file():
        raise FileNotFoundError(f"Experience file not found: {path}")

    with np.load(path, allow_pickle=False) as archive:
        data = {name: archive[name] for name in archive.files}

    for name in ("obs", "prev_action", "vitals"):
        if name not in data:
            raise ValueError(f"{path.name} is missing required array: {name}")
        value = np.asarray(data[name])
        if value.ndim != 3:
            raise ValueError(f"{name} must have shape [episodes,time,features]")
        if value.shape[0] < 1 or value.shape[1] < 2 or value.shape[2] < 1:
            raise ValueError(f"{name} has an empty or invalid dimension")
        if not np.issubdtype(value.dtype, np.number):
            raise TypeError(f"{name} must contain numeric values")
        value = value.astype(np.float32, copy=False)
        if not np.isfinite(value).all():
            raise ValueError(f"{name} contains NaN or Inf; clean data first")
        data[name] = value

    episode_count, time_length = data["obs"].shape[:2]
    for name in ("prev_action", "vitals"):
        if data[name].shape[:2] != (episode_count, time_length):
            raise ValueError(
                "obs, prev_action and vitals must share the same episode/time axes"
            )

    if "alu_feedback" in data:
        alu = np.asarray(data["alu_feedback"])
        if alu.ndim != 3 or alu.shape[:2] != (episode_count, time_length):
            raise ValueError("alu_feedback must have shape [episodes,time,d_alu]")
        alu = alu.astype(np.float32, copy=False)
        if alu.shape[2] < 1 or not np.isfinite(alu).all():
            raise ValueError("alu_feedback has invalid dimensions or non-finite values")
        data["alu_feedback"] = alu

    if "episode_reset" in data:
        reset = np.asarray(data["episode_reset"])
        if reset.shape != (episode_count, time_length) or reset.dtype != np.bool_:
            raise ValueError("episode_reset must be bool [episodes,time]")
        data["episode_reset"] = reset.copy()
    else:
        data["episode_reset"] = np.zeros(
            (episode_count, time_length), dtype=np.bool_
        )

    if "valid_mask" in data:
        valid = np.asarray(data["valid_mask"])
        if valid.shape != (episode_count, time_length) or valid.dtype != np.bool_:
            raise ValueError("valid_mask must be bool [episodes,time]")
        data["valid_mask"] = valid.copy()
    else:
        data["valid_mask"] = np.ones(
            (episode_count, time_length), dtype=np.bool_
        )

    # Each row is one independent episode. Force a memory reset at its start.
    data["episode_reset"][:, 0] = True

    # Variable-length episodes must be right-padded, not contain internal holes.
    for row in data["valid_mask"]:
        invalid_seen = np.maximum.accumulate(~row)
        if np.any(row & invalid_seen):
            raise ValueError(
                "valid_mask must use right padding: True values cannot appear "
                "after the first False within an episode."
            )

    transition_mask = (
        data["valid_mask"][:, :-1]
        & data["valid_mask"][:, 1:]
        & (~data["episode_reset"][:, 1:])
    )
    transition_count = int(transition_mask.sum())
    if transition_count < 1:
        raise ValueError(f"{path.name} has no valid next-state transitions.")

    data["_valid_transition_count"] = transition_count
    return data

print("\nChecking Drive experience files...")
DATA_READY = TRAIN_FILE.is_file() and VALID_FILE.is_file()
TRAIN_DATA = None
VALID_DATA = None
CONFIG_VALUES = None
DATASET_SHA256 = None

if not DATA_READY:
    print("REAL EXPERIENCE DATA NOT FOUND.")
    print("No random or placeholder data will be substituted.")
    print("\nUpload these two files to Google Drive:")
    print("  ", TRAIN_FILE)
    print("  ", VALID_FILE)
    print("\nRequired arrays in each NPZ:")
    print("  obs          float32 [episodes,time,d_obs]")
    print("  prev_action  float32 [episodes,time,d_act]")
    print("  vitals       float32 [episodes,time,d_vit]")
    print("Optional arrays:")
    print("  alu_feedback float32 [episodes,time,d_alu]")
    print("  episode_reset bool [episodes,time]")
    print("  valid_mask    bool [episodes,time]")
    print("\nThe software setup and import problem are fixed. Training is skipped "
          "until real train/validation experience data are supplied.")
else:
    TRAIN_DATA = load_experience_npz(TRAIN_FILE)
    VALID_DATA = load_experience_npz(VALID_FILE)

    for name in ("obs", "prev_action", "vitals"):
        if TRAIN_DATA[name].shape[-1] != VALID_DATA[name].shape[-1]:
            raise ValueError(f"Train/validation feature width mismatch for {name}")

    train_has_alu = "alu_feedback" in TRAIN_DATA
    valid_has_alu = "alu_feedback" in VALID_DATA
    if train_has_alu != valid_has_alu:
        raise ValueError(
            "alu_feedback must be present in both train and validation, or neither."
        )
    if train_has_alu and (
        TRAIN_DATA["alu_feedback"].shape[-1]
        != VALID_DATA["alu_feedback"].shape[-1]
    ):
        raise ValueError("Train/validation ALU-feedback widths do not match.")

    d_alu = TRAIN_DATA["alu_feedback"].shape[-1] if train_has_alu else 16
    CONFIG_VALUES = {
        "d_obs": int(TRAIN_DATA["obs"].shape[-1]),
        "d_act": int(TRAIN_DATA["prev_action"].shape[-1]),
        "d_vit": int(TRAIN_DATA["vitals"].shape[-1]),
        "d_alu": int(d_alu),
        "d_model": 128,
        "num_layers": 2,
        "num_heads": 4,
        "key_dim": 16,
        "value_dim": 16,
        "enable_multi_pole": False,
        "enable_neuromod": True,
        "enable_topological": False,
        "enable_contact_loop": False,
        "enable_language_bridge": False,
    }

    DATASET_SHA256 = hashlib.sha256(
        (sha256_file(TRAIN_FILE) + sha256_file(VALID_FILE)).encode("ascii")
    ).hexdigest()

    print("Real numeric train/validation data validated.")
    print("Train episodes:", TRAIN_DATA["obs"].shape[0])
    print("Train valid transitions:", TRAIN_DATA["_valid_transition_count"])
    print("Validation episodes:", VALID_DATA["obs"].shape[0])
    print("Validation valid transitions:", VALID_DATA["_valid_transition_count"])
    print("Feature dimensions:", {
        name: CONFIG_VALUES[name] for name in ("d_obs", "d_act", "d_vit", "d_alu")
    })
    print("Combined dataset SHA-256:", DATASET_SHA256)

# ---------------------------------------------------------------------------
# 7) Train or resume only when real data are present
# ---------------------------------------------------------------------------
if DATA_READY:
    import numpy as np

    CONFIG_PATH = RUN_DIR / "brain_config.json"
    if CONFIG_PATH.exists():
        previous_config = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
        if previous_config != CONFIG_VALUES:
            raise RuntimeError(
                "Saved Brain configuration differs from this dataset. "
                "Use a new run folder; the old run was not overwritten."
            )
    else:
        CONFIG_PATH.write_text(
            json.dumps(CONFIG_VALUES, indent=2, sort_keys=True),
            encoding="utf-8",
        )

    # Model construction starts on CPU. Gradient training uses CUDA if present.
    torch.manual_seed(20261201)
    np.random.seed(20261201)
    brain = QZ1CognitiveBrain(BrainConfig(**CONFIG_VALUES)).cpu()
    PARAMETER_COUNT = brain.parameter_count()
    brain = brain.to(DEVICE)
    trainer = BrainPredictiveTrainer(
        brain,
        learning_rate=1.0e-3,
        weight_decay=1.0e-2,
        max_grad_norm=1.0,
    )

    LATEST = CHECKPOINT_DIR / "latest.pt"
    BEST = CHECKPOINT_DIR / "best_validation.pt"

    # Safe starter defaults. Increase after checking validation and GPU/RAM usage.
    BATCH_SIZE = 2
    EPOCHS = 10

    def make_packet(bundle, indices):
        ids = np.asarray(indices, dtype=np.int64)
        alu_array = bundle.get("alu_feedback")
        packet = SensoryPacket(
            obs=torch.as_tensor(
                bundle["obs"][ids], dtype=torch.float32, device=DEVICE
            ),
            prev_action=torch.as_tensor(
                bundle["prev_action"][ids], dtype=torch.float32, device=DEVICE
            ),
            vitals=torch.as_tensor(
                bundle["vitals"][ids], dtype=torch.float32, device=DEVICE
            ),
            alu_feedback=(
                torch.as_tensor(
                    alu_array[ids], dtype=torch.float32, device=DEVICE
                )
                if alu_array is not None else None
            ),
            episode_reset=torch.as_tensor(
                bundle["episode_reset"][ids], dtype=torch.bool, device=DEVICE
            ),
        )
        valid = torch.as_tensor(
            bundle["valid_mask"][ids], dtype=torch.bool, device=DEVICE
        )
        return packet, valid

    def atomic_save(payload, destination):
        destination = pathlib.Path(destination)
        temporary = destination.with_name(destination.name + ".tmp")
        torch.save(payload, temporary)
        os.replace(temporary, destination)

    def evaluate(bundle):
        brain.eval()
        loss_values = []
        transition_counts = []
        with torch.no_grad():
            for start in range(0, bundle["obs"].shape[0], BATCH_SIZE):
                indices = np.arange(
                    start, min(start + BATCH_SIZE, bundle["obs"].shape[0])
                )
                packet, valid = make_packet(bundle, indices)
                transitions = (
                    valid[:, :-1]
                    & valid[:, 1:]
                    & (~packet.episode_reset[:, 1:])
                )
                count = int(transitions.sum().item())
                if count == 0:
                    continue
                output = brain(packet)
                loss = brain.compute_sequence_self_supervised_loss(
                    output, packet, valid_mask=valid
                )
                if not bool(torch.isfinite(loss)):
                    raise FloatingPointError("Validation loss became non-finite.")
                loss_values.append(float(loss.detach().cpu()))
                transition_counts.append(count)

        if not loss_values:
            raise RuntimeError("Validation set has no valid transitions.")
        return (
            float(np.average(loss_values, weights=transition_counts)),
            int(sum(transition_counts)),
        )

    start_epoch = 1
    best_validation = float("inf")

    if LATEST.is_file():
        print("\nFound previous Drive checkpoint. Checking strict resume identities...")
        saved = torch.load(LATEST, map_location=DEVICE, weights_only=False)
        expected = {
            "format": "qz1-phase1-brain-training-checkpoint-v1",
            "source_revision": SOURCE_COMMIT,
            "dataset_sha256": DATASET_SHA256,
            "config": CONFIG_VALUES,
        }
        for key, expected_value in expected.items():
            if saved.get(key) != expected_value:
                raise RuntimeError(
                    f"Resume rejected: checkpoint {key!r} does not match. "
                    "Existing checkpoint was preserved."
                )

        brain.load_state_dict(saved["model_state"], strict=True)
        trainer.optimizer.load_state_dict(saved["optimizer_state"])
        trainer.step_count = int(saved["step"])
        start_epoch = int(saved["epoch"]) + 1
        best_validation = float(saved["best_validation"])
        print(
            "Strict resume accepted:",
            "previous epoch =", start_epoch - 1,
            "| optimizer step =", trainer.step_count,
        )
    else:
        print("\nNo previous checkpoint: starting a fresh training run.")

    history_file = REPORT_DIR / "training_history.jsonl"
    for epoch in range(start_epoch, EPOCHS + 1):
        epoch_started = time.time()
        brain.train()
        order = np.random.permutation(TRAIN_DATA["obs"].shape[0])
        batch_losses = []
        batch_counts = []

        for start in range(0, len(order), BATCH_SIZE):
            indices = order[start:start + BATCH_SIZE]
            packet, valid = make_packet(TRAIN_DATA, indices)
            transitions = (
                valid[:, :-1]
                & valid[:, 1:]
                & (~packet.episode_reset[:, 1:])
            )
            if not bool(transitions.any()):
                continue

            metrics = trainer.train_step(packet, valid_mask=valid)
            batch_losses.append(metrics.loss)
            batch_counts.append(metrics.valid_transitions)

        if not batch_losses:
            raise RuntimeError("No valid training batches were produced.")

        validation_loss, validation_count = evaluate(VALID_DATA)
        train_loss = float(np.average(batch_losses, weights=batch_counts))
        improved = validation_loss < best_validation
        if improved:
            best_validation = validation_loss
            atomic_save(
                {
                    "format": "qz1-phase1-brain-weights-v1",
                    "trained": True,
                    "config": CONFIG_VALUES,
                    "model_state": brain.state_dict(),
                    "source_revision": SOURCE_COMMIT,
                    "dataset_sha256": DATASET_SHA256,
                    "epoch": epoch,
                    "step": trainer.step_count,
                    "best_validation_loss": best_validation,
                },
                BEST,
            )

        # Save latest model + optimizer after every epoch for restart recovery.
        atomic_save(
            {
                "format": "qz1-phase1-brain-training-checkpoint-v1",
                "source_revision": SOURCE_COMMIT,
                "dataset_sha256": DATASET_SHA256,
                "config": CONFIG_VALUES,
                "model_state": brain.state_dict(),
                "optimizer_state": trainer.optimizer.state_dict(),
                "epoch": epoch,
                "step": trainer.step_count,
                "best_validation": best_validation,
            },
            LATEST,
        )

        record = {
            "epoch": epoch,
            "step": trainer.step_count,
            "train_predictive_loss": train_loss,
            "validation_predictive_loss": validation_loss,
            "validation_transitions": validation_count,
            "best_validation_loss": best_validation,
            "best_improved": improved,
            "seconds": round(time.time() - epoch_started, 2),
            "device": str(DEVICE),
            "parameter_count": PARAMETER_COUNT,
        }
        with history_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(record, sort_keys=True) + "\n")

        print("\nEPOCH RESULT")
        print(json.dumps(record, indent=2), flush=True)

    if BEST.is_file():
        best_payload = torch.load(BEST, map_location="cpu", weights_only=False)
        if (
            best_payload.get("format") != "qz1-phase1-brain-weights-v1"
            or best_payload.get("trained") is not True
            or best_payload.get("dataset_sha256") != DATASET_SHA256
        ):
            raise RuntimeError("Best checkpoint failed its provenance checks.")

        EXPORT_PATH = EXPORT_DIR / "qz1_phase1_brain_best.pt"
        atomic_save(
            {
                "format": "qz1-phase1-brain-inference-v1",
                "trained": True,
                "config": best_payload["config"],
                "state_dict": best_payload["model_state"],
                "source_revision": best_payload["source_revision"],
                "dataset_sha256": best_payload["dataset_sha256"],
                "best_validation_loss": best_payload["best_validation_loss"],
                "epoch": best_payload["epoch"],
                "step": best_payload["step"],
            },
            EXPORT_PATH,
        )

        final_status = {
            "status": "trained_predictive_brain_checkpoint_exported",
            "model": "QZ1 Phase-1 Standalone Non-verbal Brain",
            "parameter_count": PARAMETER_COUNT,
            "source_revision": SOURCE_COMMIT,
            "dataset_sha256": DATASET_SHA256,
            "best_validation_loss": best_payload["best_validation_loss"],
            "best_epoch": best_payload["epoch"],
            "optimizer_step": best_payload["step"],
            "language_bridge": False,
            "environment_included": False,
            "motor_policy_supervision": False,
            "latest_checkpoint": str(LATEST),
            "best_checkpoint": str(BEST),
            "inference_export": str(EXPORT_PATH),
        }
        (REPORT_DIR / "training_status.json").write_text(
            json.dumps(final_status, indent=2),
            encoding="utf-8",
        )
        print("\nFINAL DRIVE TRAINING STATUS")
        print(json.dumps(final_status, indent=2))
else:
    print("\nSETUP FINISHED — TRAINING NOT STARTED.")
    print("The qmini import error is fixed in this one-cell program.")
    print("Add genuine train.npz and validation.npz experience files, then rerun.")
    print("The temporary smoke-test weights were not saved.")

print("\n" + "=" * 78)
print("QZ1 PHASE-1 ONE-CELL PROGRAM FINISHED")
print("Drive root:", DRIVE_ROOT)
print("Brain / Environment / Language separation: maintained")
print("=" * 78)
