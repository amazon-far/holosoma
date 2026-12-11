"""End-to-end training and evaluation tests.

The goal is to test the training and evaluation commands as closely as possible to how the user would run them.
"""

from __future__ import annotations

import io
import re
import subprocess
import sys
from pathlib import Path
from threading import Thread

import pytest
import torch

REPO_ROOT = Path(__file__).parent.parent.parent.absolute()


def extract_checkpoint_path(training_output: str) -> str | None:
    """Return the last checkpoint path the trainer logged, or None."""
    matches = re.findall(r"Saving checkpoint to\s+(.+\.pt)", training_output, re.IGNORECASE)
    return matches[-1] if matches else None


def tee(infile, *files):
    """Print `infile` to `files` in a separate thread."""

    def fanout(infile, *files):
        with infile:
            for line in iter(infile.readline, b""):
                for f in files:
                    f.write(line)
                    f.flush()

    t = Thread(target=fanout, args=(infile,) + files)
    t.daemon = True
    t.start()
    return t


def teed_call(cmd_args, stdout=None, stderr=None, **kwargs):
    p = subprocess.Popen(
        cmd_args,
        stdout=subprocess.PIPE if stdout is not None else None,
        stderr=subprocess.PIPE if stderr is not None else None,
        **kwargs,
    )
    threads = []
    if stdout is not None:
        threads.append(tee(p.stdout, stdout, sys.stdout.buffer))
    if stderr is not None:
        threads.append(tee(p.stderr, stderr, sys.stderr.buffer))
    for t in threads:
        t.join()  # wait for IO completion
    return p.wait()


def assert_training_and_eval_workflow(
    workflow_name: str, multi_gpu: bool = False, extra_config: list[str] | None = None
) -> None:
    """Run evaluation after training and assert whether return code is 0."""
    executable = (
        [sys.executable, "-m", "torch.distributed.run", f"--nproc_per_node={torch.cuda.device_count()}"]
        if multi_gpu
        else [sys.executable]
    )

    train_stdout = io.BytesIO()
    train_stderr = io.BytesIO()

    # Run training and capture output to get checkpoint

    train_cmd = [
        *executable,
        f"{REPO_ROOT}/src/holosoma/holosoma/train_agent.py",
        f"exp:{workflow_name}",
        "terrain:terrain-locomotion-plane",
        "--algo.config.num-learning-iterations=2",
        "--training.num-envs=128",
        "--logger.video.enabled=False",
    ]
    train_cmd.extend(extra_config or [])

    print("Train command: ", subprocess.list2cmdline(train_cmd))

    train_result = teed_call(train_cmd, stdout=train_stdout, stderr=train_stderr)

    assert train_result == 0

    train_stdout_content = train_stdout.getvalue().decode("utf-8")
    train_stderr_content = train_stderr.getvalue().decode("utf-8")

    # Extract checkpoint and run eval
    checkpoint_path = extract_checkpoint_path(train_stdout_content + train_stderr_content)
    assert checkpoint_path is not None, f"Could not extract checkpoint path for {workflow_name}"

    print(f"Using checkpoint for eval: {checkpoint_path}")

    eval_cmd = [
        sys.executable,
        f"{REPO_ROOT}/src/holosoma/holosoma/eval_agent.py",
        f"--checkpoint={checkpoint_path}",
        "--training.headless=True",
        "--training.max-eval-steps=4",
    ]
    print("Eval command: ", subprocess.list2cmdline(eval_cmd))
    subprocess.check_call(eval_cmd)


WORKFLOWS = [
    "t1-29dof",
    "g1-29dof",
    "t1-29dof-fast-sac",
    "g1-29dof-fast-sac",
]

ISAACSIM_ONLY_WORKFLOWS = [
    "g1-29dof-wbt",
    "g1-29dof-wbt-fast-sac",
    "g1-29dof-wbt-w-object",
    "g1-29dof-wbt-fast-sac-w-object",
]


@pytest.mark.isaacsim
@pytest.mark.parametrize(
    "workflow_name",
    WORKFLOWS + ISAACSIM_ONLY_WORKFLOWS,
)
def test_training_and_eval_workflow_isaacsim(workflow_name: str):
    assert_training_and_eval_workflow(workflow_name, extra_config=["simulator:isaacsim"])


# Distributed smoke test for the PR gate: one PPO and one FastSAC workflow under torch.distributed.run
# on every visible GPU. Nightly training covers the full multi-GPU matrix.
@pytest.mark.isaacsim
@pytest.mark.multi_gpu
@pytest.mark.parametrize("workflow_name", ["g1-29dof", "g1-29dof-fast-sac"])
def test_distributed_training_and_eval_workflow_isaacsim(workflow_name: str):
    assert_training_and_eval_workflow(workflow_name, multi_gpu=True, extra_config=["simulator:isaacsim"])
