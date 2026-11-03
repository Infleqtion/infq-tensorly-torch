"""Architecture selection, offline study validation, and bottleneck conversions."""

from copy import deepcopy
from pathlib import Path
import subprocess
import sys

import pytest
import torch
from torch import nn
from torchvision import models
import yaml

import run_experiment as runner
from tltorch import compress_model


WIDE = "torchvision.wide_resnet101_2"
WEIGHTS = "Wide_ResNet101_2_Weights.IMAGENET1K_V1"
SOURCE = Path(__file__).parents[1]


@pytest.mark.parametrize("name", list(runner.MODEL_SPECS))
def test_declared_geometry_matches_every_torchvision_layer(name):
    with torch.device("meta"):
        model = getattr(models, runner.model_spec(name)["constructor"])(weights=None)
    actual = {n: tuple(m.weight.shape) for n, m in model.named_modules()
              if isinstance(m, (nn.Conv2d, nn.Linear))}
    declared = runner.model_layer_shapes(name)
    assert list(declared.items()) == list(actual.items())
    assert all(m.groups == 1 for m in model.modules() if isinstance(m, nn.Conv2d))


@pytest.mark.parametrize("model,weights,message", [
    (WIDE, "ResNet18_Weights.IMAGENET1K_V1", "requires Wide_ResNet"),
    ("torchvision.resnet18", WEIGHTS, "requires ResNet18"),
    (WIDE, "Wide_ResNet101_2_Weights.DEFAULT", "requires Wide_ResNet"),
    ("torchvision.resnet152", WEIGHTS, "Unsupported model"),
    ([], WEIGHTS, "Unsupported model"),
])
def test_invalid_model_weight_pairs_fail_during_structural_validation(tmp_path, model, weights, message):
    config = yaml.safe_load((SOURCE / "configs/wide_resnet101_2_exploration_dense.yaml").read_text())
    config.update(model=model, weights=weights)
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(config))
    with pytest.raises(ValueError, match=message):
        runner.load_config(path)


def test_wide_cache_checks_selected_checkpoint_without_downloads(tmp_path, monkeypatch):
    config = {"model": WIDE, "weights": WEIGHTS}
    monkeypatch.setattr(torch.hub, "_hub_dir", str(tmp_path))
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url",
                        lambda *a, **k: pytest.fail("Execution must not download weights"))
    with pytest.raises(FileNotFoundError, match="wide_resnet101_2-32ee1156.pth"):
        runner.cached_weights(config)
    checkpoint = tmp_path / "checkpoints/wide_resnet101_2-32ee1156.pth"
    checkpoint.parent.mkdir()
    checkpoint.write_bytes(b"synthetic checkpoint")
    # A ResNet18 hash must never validate a Wide ResNet checkpoint.
    monkeypatch.setattr(runner, "file_sha256", lambda path: "f37072fd" + "0" * 56)
    with pytest.raises(ValueError, match="published checksum prefix 32ee1156"):
        runner.cached_weights(config)
    monkeypatch.setattr(runner, "file_sha256", lambda path: "32ee1156" + "0" * 56)
    path, provenance = runner.cached_weights(config)
    assert path == checkpoint and provenance["identifier"] == WEIGHTS
    assert provenance["url"] == models.Wide_ResNet101_2_Weights.IMAGENET1K_V1.url


def test_cached_loader_selects_constructor_and_weight_preprocessing(tmp_path, monkeypatch):
    config = {"model": WIDE, "weights": WEIGHTS}
    source = nn.Linear(4, 3)
    path = tmp_path / "checkpoint.pth"
    torch.save(source.state_dict(), path)
    constructors = []

    def wide(*, weights):
        constructors.append(weights)
        return nn.Linear(4, 3)

    monkeypatch.setattr(models, "wide_resnet101_2", wide)
    monkeypatch.setattr(models, "resnet18", lambda **k: pytest.fail("Wrong architecture"))
    monkeypatch.setattr(torch.hub, "load_state_dict_from_url", lambda *a, **k: pytest.fail("No downloads"))
    loaded, preprocessing = runner.load_cached_baseline(path, torch.device("cpu"), config)
    assert constructors == [None] and not loaded.training
    assert preprocessing.resize_size == [256] and preprocessing.crop_size == [224]
    for key, value in source.state_dict().items():
        torch.testing.assert_close(loaded.state_dict()[key], value)
    torch.save({"wrong_key": torch.zeros(1)}, path)
    with pytest.raises(RuntimeError, match="state_dict"):
        runner.load_cached_baseline(path, "cpu", config)


@pytest.fixture
def wide_context(execution_repo, tmp_path, monkeypatch):
    pytest.importorskip("optuna")
    import optuna_controller as controller

    root, experiment = execution_repo
    base = yaml.safe_load((SOURCE / "configs/wide_resnet101_2_exploration_dense.yaml").read_text())
    base["runtime"]["device"] = "cpu"
    definition = yaml.safe_load((SOURCE / "configs/studies/wide_resnet101_2_pilot.yaml").read_text())
    definition.update(base_config="configs/base.yaml", state_dir=str(tmp_path / "wide-state"))
    (experiment / "configs/base.yaml").write_text(yaml.safe_dump(base))
    study = experiment / "configs/study.yaml"
    study.write_text(yaml.safe_dump(definition))
    monkeypatch.setattr(runner, "REPOSITORY_ROOT", root)
    monkeypatch.setattr(runner, "EXPERIMENT_DIR", experiment)
    return controller.load_study(study)


def test_wide_queue_is_dense_then_24_independent_layer_cases(wide_context):
    import optuna_controller as controller

    context = wide_context
    definition = context["definition"]
    cases = definition["pilot_cases"]
    assert len(cases) == definition["limits"]["total_attempts"] == 25
    assert cases[0] == {"layer": None, "factorization": "Dense"}
    assert {(c["layer"], c["factorization"], c["storage_target"]) for c in cases[1:]} == {
        (f"layer{stage}.0.conv2", method, target)
        for stage in range(1, 5) for method in ("Tucker", "TT") for target in (.9, .75, .5)
    }

    class FixedTrial:
        def __init__(self, params):
            self.params = params

        def suggest_categorical(self, name, choices):
            assert self.params[name] in choices
            return self.params[name]

    for case in cases:
        layers = controller.suggest_layers(FixedTrial(controller.pilot_parameters(definition, case)), definition)
        config = yaml.safe_load(controller.render_config(context, layers, "wide-test"))
        assert config["model"] == WIDE and config["weights"] == WEIGHTS
        for key in ("data", "cache", "runtime", "timing"):
            assert config[key] == context["base_raw"][key]
        assert len(layers) == (0 if case["layer"] is None else 1)
        if layers:
            options = layers[case["layer"]]
            assert options["rank"] == case["storage_target"]
            assert ("fixed_rank_modes" in options) == (case["factorization"] == "Tucker")
            signature = controller.rank_signature(layers, WIDE, definition["classifier_tensorization"])
            assert signature[case["layer"]]["shape"] == list(runner.model_layer_shapes(WIDE)[case["layer"]])
        else:
            assert config["compression"] is None
    assert not context["state_dir"].exists() and not context["trial_dir"].exists()


@pytest.mark.parametrize("change,message", [
    ({"enabled_layers": ["layer3.23.conv2"]}, "supported torchvision"),
    ({"enabled_layers": ["layer4.2.conv4"]}, "supported torchvision"),
    ({"classifier_tensorization": {"in_tensorized_features": [8, 8, 8],
                                   "out_tensorized_features": [10, 10, 10]}}, "product 2048"),
    ({"classifier_tensorization": {"in_tensorized_features": [32, 64],
                                   "out_tensorized_features": [10, 10, 10]}}, "same number of modes"),
    ({"mode": "uniform_tucker_sweep", "sweep_cases": []}, "Historical uniform/subset"),
])
def test_wide_study_rejects_wrong_geometry(wide_context, change, message):
    import optuna_controller as controller

    definition = deepcopy(wide_context["definition"])
    if "mode" in change:
        definition.pop("pilot_cases")
    definition.update(change)
    wide_context["path"].write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError, match=message):
        controller.load_study(wide_context["path"])


def test_wide_bottleneck_names_and_classifier_tensorization_are_supported(wide_context):
    import optuna_controller as controller

    definition = deepcopy(wide_context["definition"])
    definition["enabled_layers"] = ["layer3.22.conv3", "layer4.2.conv2", "fc"]
    definition["pilot_cases"] = [{"layer": "fc", "factorization": "BlockTT", "storage_target": .75}]
    wide_context["path"].write_text(yaml.safe_dump(definition))
    controller.load_study(wide_context["path"])
    signature = controller.rank_signature({"fc": {"factorization": "BlockTT", "rank": .75}},
                                          WIDE, definition["classifier_tensorization"])
    assert signature["fc"]["shape"] == [10, 10, 10, 8, 16, 16]


def test_controller_compatibility_checks_the_configured_wide_weights(wide_context, monkeypatch):
    import optuna_controller as controller

    monkeypatch.setattr(torch.hub, "_hub_dir", torch.hub._hub_dir)
    previous = torch.hub._hub_dir
    monkeypatch.setattr(runner, "read_manifest", lambda *a: ({"examples": []}, b"synthetic manifest"))

    def check_weights(config):
        assert config["model"] == WIDE and config["weights"] == WEIGHTS
        return Path("unused.pth"), {"identifier": WEIGHTS, "sha256": "synthetic"}

    monkeypatch.setattr(runner, "cached_weights", check_weights)
    monkeypatch.setattr(runner, "load_cached_baseline", lambda *a: pytest.fail("No model loading"))
    contract = controller.compatibility(wide_context)
    assert contract["weights"]["identifier"] == WEIGHTS
    assert contract["fixed_config"]["model"] == WIDE
    assert torch.hub._hub_dir == previous


def test_wide_runner_and_controller_dry_runs_import_no_execution_modules(tmp_path):
    code = '''
import sys
sys.path.insert(0, sys.argv[1])
import run_experiment as runner
import optuna_controller as controller
from unittest.mock import patch
with patch("socket.socket.connect", side_effect=AssertionError("No network")):
    assert runner.main(["--config", sys.argv[2], "--dry-run"]) == 0
    assert controller.main(["--study", sys.argv[3], "--dry-run"]) == 0
assert not any(name in sys.modules for name in ("torch", "torchvision", "mlflow", "tltorch", "optuna"))
'''
    result = subprocess.run([sys.executable, "-B", "-c", code, str(SOURCE),
                             str(SOURCE / "configs/wide_resnet101_2_exploration_tt.yaml"),
                             str(SOURCE / "configs/studies/wide_resnet101_2_pilot.yaml")],
                            cwd=tmp_path, text=True, capture_output=True, check=True)
    assert "Wide ResNet101-2" in result.stdout and WEIGHTS in result.stdout


@pytest.mark.parametrize("method", ["Tucker", "TT"])
def test_wide_bottleneck_conversion_preserves_source_and_checkpoint_outputs(tmp_path, method):
    previous = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        # The actual torchvision bottleneck type and doubled internal width.
        block = models.resnet.Bottleneck(256, 64, base_width=128).eval()
        inputs = torch.randn(2, 256, 8, 8)
        original = runner.model_fingerprint(block)
        options = {"factorization": method, "rank": .75}
        if method == "Tucker":
            options.update(fixed_rank_modes="spatial", decomposition_kwargs={"n_iter_max": 2})
        converted, report = compress_model(block, {"conv2": options})
        assert runner.model_fingerprint(block) == original
        assert report["model"]["compressed"]["parameter_count"] < report["model"]["original"]["parameter_count"]
        reconstructed, _ = compress_model(block, {"conv2": options}, implementation="reconstructed")
        with torch.inference_mode():
            expected = converted(inputs)
            torch.testing.assert_close(expected, reconstructed(inputs), rtol=1e-4, atol=1e-5)
        path = tmp_path / "model.pt"
        torch.save(converted, path)
        loaded = runner.load_model(path)
        with torch.inference_mode():
            torch.testing.assert_close(loaded(inputs), expected)
    finally:
        torch.set_num_threads(previous)


@pytest.fixture
def tt_screen_context(wide_context):
    import optuna_controller as controller

    definition = yaml.safe_load((SOURCE / "configs/studies/wide_resnet101_2_tt_screen.yaml").read_text())
    definition.update(base_config="configs/base.yaml", state_dir=str(wide_context["state_dir"]))
    base_path = wide_context["base_path"]
    base = yaml.safe_load(base_path.read_text())
    base["tracking"]["parent_run_id"] = "a" * 32
    base_path.write_text(yaml.safe_dump(base))
    wide_context["path"].write_text(yaml.safe_dump(definition))
    return controller.load_study(wide_context["path"])


def test_tt_only_screen_queues_fresh_baseline_and_all_26_layers(tt_screen_context):
    import optuna_controller as controller

    context, expected_layers = tt_screen_context, [f"layer3.{i}.conv2" for i in range(23)] + [f"layer4.{i}.conv2" for i in range(3)]
    definition = context["definition"]
    assert definition["enabled_layers"] == expected_layers
    assert len(definition["pilot_cases"]) == definition["limits"]["total_attempts"] == 53
    assert definition["pilot_cases"][0] == {"layer": None, "factorization": "Dense"}
    assert definition["fitting"] == {}
    assert {(c["layer"], c["storage_target"]) for c in definition["pilot_cases"][1:]} == {
        (layer, target) for layer in expected_layers for target in (.5, .25)}

    class FixedTrial:
        def __init__(self, params):
            self.params = params

        def suggest_categorical(self, name, choices):
            assert self.params[name] in choices
            return self.params[name]

    for case in definition["pilot_cases"]:
        layers = controller.suggest_layers(FixedTrial(controller.pilot_parameters(definition, case)), definition)
        rendered = yaml.safe_load(controller.render_config(context, layers, "screen-test"))
        assert rendered["tracking"]["parent_run_id"] == "a" * 32
        assert rendered["model"] == WIDE and rendered["weights"] == WEIGHTS
        assert len(layers) == (0 if case["layer"] is None else 1)
        assert all(v == {"factorization": "TT", "rank": case["storage_target"]} for v in layers.values())
    assert not context["state_dir"].exists()


def test_configurable_tt_subsets_cover_four_selected_layers_without_repeating_dense(tt_screen_context):
    import optuna_controller as controller

    definition = deepcopy(tt_screen_context["definition"])
    definition.update(mode="tt_subset_sweep", include_dense=False,
                      enabled_layers=["layer3.0.conv2", "layer3.22.conv2", "layer4.0.conv2", "layer4.2.conv2"],
                      storage_targets=[.75, .5, .25])
    definition.pop("pilot_cases")
    definition["limits"]["total_attempts"] = 45
    tt_screen_context["path"].write_text(yaml.safe_dump(definition))
    context = controller.load_study(tt_screen_context["path"])
    cases = controller.subset_cases(definition)
    assert len(cases) == 45 and all(c["subset_mask"] != 0 for c in cases)
    assert {(c["subset_mask"], c["storage_target"]) for c in cases} == {
        (mask, target) for mask in range(1,16) for target in [.75, .5, .25]}

    class FixedTrial:
        def __init__(self, params):
            self.params = params

        def suggest_categorical(self, name, choices):
            assert self.params[name] in choices
            return self.params[name]

    for case in cases:
        layers = controller.suggest_layers(FixedTrial(controller.pilot_parameters(definition, case)), definition)
        assert list(layers) == [n for i,n in enumerate(definition["enabled_layers"]) if case["subset_mask"] & (1 << i)]
        rendered = yaml.safe_load(controller.render_config(context, layers, "subset-test"))
        assert rendered["tracking"]["parent_run_id"] == "a" * 32
        assert all(v == {"factorization": "TT", "rank": case["storage_target"]} for v in layers.values())


@pytest.mark.parametrize("problem,message", [
    ("mixed_method", "methods"), ("classifier", "only Conv2d"),
    ("budget", "one attempt per queued"), ("fitting", "fitting"),
    ("too_many_subset_layers", "at most six"), ("conflicting_parent", "same parent_run_id"),
])
def test_tt_only_study_guards(tt_screen_context, problem, message):
    import optuna_controller as controller

    definition = deepcopy(tt_screen_context["definition"])
    if problem == "mixed_method":
        definition["methods"]["convolution"].append("Tucker")
    elif problem == "classifier":
        definition["enabled_layers"].append("fc")
    elif problem == "budget":
        definition["limits"]["total_attempts"] += 1
    elif problem == "fitting":
        definition["fitting"] = {"TT": {"n_iter_max": 10}}
    else:
        definition.update(mode="tt_subset_sweep", include_dense=False)
        definition.pop("pilot_cases")
        if problem == "conflicting_parent":
            definition["enabled_layers"] = definition["enabled_layers"][:4]
            definition["parent_run_id"] = "b" * 32
            definition["limits"]["total_attempts"] = 30
    tt_screen_context["path"].write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError, match=message):
        controller.load_study(tt_screen_context["path"])
    assert not tt_screen_context["state_dir"].exists()


def test_tt_screen_requires_parent_before_creating_execution_state(tt_screen_context):
    import optuna_controller as controller

    tt_screen_context["base"]["tracking"].pop("parent_run_id")
    with pytest.raises(ValueError, match="shared MLflow parent_run_id"):
        controller.run_controller(tt_screen_context)
    assert not tt_screen_context["state_dir"].exists()
