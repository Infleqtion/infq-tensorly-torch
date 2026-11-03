# Experiment configurations

`studies/wide_resnet101_2_tt_screen.yaml` is phase 1 of the new TT-only study:
fresh dense baseline plus all 26 `conv2` layers in stages 3–4 individually at
0.50/0.25 weight-storage targets (53 cases). The base,
`wide_resnet101_2_tt_dense.yaml`, selects its separate parent
`e1aa8be0885542928028b3ac7d167825`. The later selected-layer subset stage uses that
same parent. See the experiment README for asynchronous tmux execution, logs,
limits, and the review between stages.

`studies/wide_resnet101_2_compression.yaml` continues the original Wide ResNet
pilot with only its 24 compression cases. Its base,
`wide_resnet101_2_grouped_dense.yaml`, sets MLflow parent run
`bcb76ec0773945b997d1992ba02bfeda` in workspace `quirc`, experiment `model-compression`.
The completed dense baseline `871701786afc440ca26c13116e81647d` is linked to that
same parent; its original measurement artifacts are retained. The continuation
state preserves the original October 29, 2026, 02:20 Central deadline. Resume
this continuation with `--resume`; the old individual-pilot state is explicitly
stopped to prevent duplicate ungrouped executions. The standalone TT example
also selects this parent. Use the grouped base for subsequent manual candidates.
The continuation completed all 24 cases successfully on October 28, 2026; the
parent and all 25 children (including the dense baseline) are FINISHED. Comparison
artifacts are logged on the parent under `comparison/`.

`wide_resnet101_2_exploration_dense.yaml` selects torchvision's ImageNet-1K V1
Wide ResNet101-2 checkpoint and the existing ImageNetV2 exploration manifest.
`wide_resnet101_2_exploration_tt.yaml` converts only `layer4.0.conv2` at TT target
0.75. `studies/wide_resnet101_2_pilot.yaml` queues a separate 25-case individual-layer
pilot: dense, then four stages' first `conv2` layers with Tucker/TT at 0.90, 0.75,
and 0.50. It uses independent study/state paths, one worker, a 12-hour deadline,
and 1,200-second attempt limits. See the experiment README for checkpoint
preparation, dry-run commands, the optional baseline-only launch, and resume.

`resnet18_exploration.yaml` describes one compressed-model evaluation. See [the experiment README](../README.md) for execution, path rules,
tracking, and the exact artifacts saved on each run.

The optional `cache.torch_home` setting selects an existing PyTorch cache, as the
parent of `hub/`. The maintained configuration uses
`~/.cache/tltorch-model-compression/torch`; change that value to use another
location. Home-relative paths expand for the executing user, and relative paths
resolve from the experiment directory. Explicit YAML takes precedence over
`TORCH_HOME`. Omitting the section retains PyTorch's previous cache selection.
The runner applies the setting only during real execution; dry-run reports the
resolved configuration without changing the global Hub directory or checking weights.

For an explicitly named study definition or base template, use the repeatable
runner CLI option `--provenance-config`. These are additional provenance inputs,
not extra settings merged into the execution YAML. Only named regular YAML files
under this `configs/` directory are snapshotted; nested paths and repeated references
are supported. See the experiment README for `--status-file`, completion semantics,
and the side-effect-free `--dry-run` behavior of both options.

`studies/resnet18_pilot.yaml` is a controller definition, not an execution YAML.
It references the unchanged dense template and queues the reviewed eight individual
cases. The controller writes ordinary execution YAMLs under `configs/optuna/`,
preserving template settings. Use `uv run --no-sync python
experiments/imagenet-compression/optuna_controller.py --study
experiments/imagenet-compression/configs/studies/resnet18_pilot.yaml --dry-run`
from the repository root to inspect the plan without creating state. See the
experiment README for persistent state, strict completion, budgets and resume.

`studies/resnet18_layer4_tt_subsets.yaml` prepares 121 fixed Optuna cases: a dense
baseline and each nonempty subset of the four main-path `layer4` convolutions at
one shared TT fraction from the eight listed targets. Its `parent_run_id` must be
filled with a reviewed run ID before real execution. See the experiment README
for the dry-run command and time budget.
