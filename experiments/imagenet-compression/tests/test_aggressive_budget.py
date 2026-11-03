"""Whole-model TT budgeting, explicit joint queues, and parent grouping."""
from copy import deepcopy
from pathlib import Path

import optuna
import pytest
import torch
from torchvision import models
import yaml

from aggressive_budget import (DENSE_PARAMETERS, LAYERS, UNTOUCHED_PARAMETERS,
                               build_cases, total_parameters)
import optuna_controller as controller
import run_experiment as runner


def test_shape_only_budgets_match_torchvision_and_rendered_tt_ranks():
    with torch.device("meta"):
        model = models.wide_resnet101_2(weights=None)
    assert sum(p.numel() for p in model.parameters()) == DENSE_PARAMETERS
    selected = sum(model.get_submodule(name).weight.numel() for name in LAYERS)
    assert DENSE_PARAMETERS - selected == UNTOUCHED_PARAMETERS
    cases, summaries = build_cases()
    assert len(cases) == 10
    for case, summary in zip(cases[1:], summaries[1:]):
        layers = {name: {"factorization": "TT", "rank": fraction}
                  for name, fraction in case["weight_fractions"].items()}
        signature = controller.rank_signature(layers, "torchvision.wide_resnet101_2", {})
        actual = UNTOUCHED_PARAMETERS
        for name, entry in signature.items():
            out_channels, in_channels, height, width = entry["shape"]
            shape = (in_channels, height, width, out_channels)
            actual += sum(a * n * b for a, n, b in zip(entry["rank"], shape, entry["rank"][1:]))
        assert actual == summary["predicted_parameter_count"]
        factor = DENSE_PARAMETERS / actual
        assert 1.4 <= factor <= 2.0
        assert abs(factor / case["target_total_compression"] - 1) < 0.001
    for target in (1.4, 1.6, 1.8, 2.0):
        pair = [s for s in summaries if s["target_total_compression"] == target]
        assert len(pair) == 2
        assert abs(pair[0]["predicted_parameter_count"] / pair[1]["predicted_parameter_count"] - 1) < 0.001
    assert 1.48 < DENSE_PARAMETERS / total_parameters(.5, .5) < 1.49


@pytest.fixture
def joint_context(execution_repo, tmp_path, monkeypatch):
    source = runner.EXPERIMENT_DIR
    root, experiment = execution_repo
    definition = yaml.safe_load((source / "configs/studies/wide_resnet101_2_tt_aggressive.yaml").read_text())
    base = yaml.safe_load((source / "configs/wide_resnet101_2_tt_aggressive_dense.yaml").read_text())
    base["runtime"]["device"] = "cpu"
    base["data"] = {"raw_dir": "data/raw/imagenetv2", "manifest": "data/processed/imagenetv2/exploration.json"}
    definition.update(base_config="configs/base.yaml", state_dir=str(tmp_path / "state"))
    (experiment / "configs/base.yaml").write_text(yaml.safe_dump(base))
    path = experiment / "configs/study.yaml"
    path.write_text(yaml.safe_dump(definition))
    monkeypatch.setattr(runner, "REPOSITORY_ROOT", root)
    monkeypatch.setattr(runner, "EXPERIMENT_DIR", experiment)
    return controller.load_study(path)


def test_joint_queue_uses_exact_named_cases_and_keeps_parent_and_fractions(joint_context):
    definition = joint_context["definition"]
    study = optuna.create_study(directions=["maximize", "minimize"])
    for case in definition["joint_cases"]:
        study.enqueue_trial(controller.pilot_parameters(definition, case))
    for case in definition["joint_cases"]:
        trial = study.ask()
        layers = controller.suggest_layers(trial, definition)
        assert trial.params == {"case": case["name"]}
        assert {name: options["rank"] for name, options in layers.items()} == case["weight_fractions"]
        config = yaml.safe_load(controller.render_config(joint_context, layers, "test"))
        assert config["tracking"]["parent_run_id"] == joint_context["base"]["tracking"]["parent_run_id"]
        assert config["weights"] == "Wide_ResNet101_2_Weights.IMAGENET1K_V1"
        if layers:
            assert set(layers) == set(LAYERS)
            assert config["compression"]["layers"] == layers
            assert all(options["factorization"] == "TT" for options in layers.values())
        else:
            assert config["compression"] is None
        study.tell(trial, values=[66.1, 100])


@pytest.mark.parametrize("mutation,message", [
    ("missing_layer", "every enabled layer"),
    ("missing_target", "finite total-compression"),
    ("dense_compressed", "dense reference"),
    ("duplicate_name", "distinct nonempty"),
    ("wrong_attempts", "one attempt"),
])
def test_joint_validation_rejects_incomplete_or_ambiguous_cases(joint_context, mutation, message):
    definition = deepcopy(joint_context["definition"])
    cases = definition["joint_cases"]
    if mutation == "missing_layer":
        cases[1]["weight_fractions"].pop(LAYERS[0])
    elif mutation == "missing_target":
        cases[1].pop("target_total_compression")
    elif mutation == "dense_compressed":
        cases[0]["weight_fractions"] = cases[1]["weight_fractions"]
    elif mutation == "duplicate_name":
        cases[1]["name"] = cases[0]["name"]
    else:
        definition["limits"]["total_attempts"] += 1
    joint_context["path"].write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError, match=message):
        controller.load_study(joint_context["path"])
