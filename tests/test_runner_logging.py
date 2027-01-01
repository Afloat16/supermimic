from types import SimpleNamespace
from unittest.mock import MagicMock

import pytest

from supermimic.runners import supermimic_runner


@pytest.mark.parametrize(
  ("interval", "steps"),
  [(1, [10] * 5), (2, [10, 20, 20]), (3, [10, 30, 10]), (10, [10, 40])],
)
def test_log_windows_include_the_last_step_once(monkeypatch, tmp_path, interval, steps):
  clock = iter(range(100))
  monkeypatch.setattr(supermimic_runner, "time", SimpleNamespace(time=clock.__next__))
  monkeypatch.setattr(supermimic_runner, "wandb", MagicMock())
  monkeypatch.setattr(supermimic_runner, "log_model_artifact", MagicMock())
  monkeypatch.setattr(supermimic_runner.torch, "save", MagicMock())

  runner = MagicMock()
  runner.cfg = SimpleNamespace(
    max_iterations=5,
    log_interval=interval,
    save_interval=100,
    replay_ratio=2,
    wm=SimpleNamespace(horizon=2, num_batches=1, batch_size=1),
    policy=SimpleNamespace(num_batches=1),
  )
  runner._create_log_dir.return_value = tmp_path
  runner._representation.actor_obs_mode = "rep_state"
  runner.env.num_envs = 1
  runner.replay_buffer.num_transitions = 0

  def collect():
    runner.replay_buffer.num_transitions += 1
    return 10

  runner.step.side_effect = collect
  runner.world_model_learner.update.return_value = {}
  runner.policy_learner.update.return_value = {}
  supermimic_runner.SuperMimicRunner.run(runner)

  rows = [call.kwargs for call in runner.logger.log.call_args_list]
  assert [row["num_collected_steps"] for row in rows] == steps
  assert [row["it"] for row in rows] == list(range(len(steps)))
  assert all(row["total_it"] == len(steps) for row in rows)
  # The first step warms up the buffer. Only the other four train.
  assert sum(row["wm_learn_time"] for row in rows) == 4
  assert sum(row["policy_learn_time"] for row in rows) == 4
