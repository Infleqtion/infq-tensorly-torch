from copy import deepcopy
from pathlib import Path
import random

import optuna
import pytest
import torch
from torch import nn
import yaml
from tltorch import compress_model
from tltorch.utils.model_compression import tensor_to_kernel
import run_experiment as runner
import optuna_controller as controller
from adaptive_compression import representation, resolve_budget, predict, suggest
from resnet50_tt_budget import LAYERS

SOURCE=Path(__file__).parents[1]

@pytest.fixture
def adaptive_context(execution_repo,tmp_path,monkeypatch):
    root,exp=execution_repo
    definition=yaml.safe_load((SOURCE/'configs/studies/resnet50_v2_adaptive.yaml').read_text())
    base=yaml.safe_load((SOURCE/'configs/resnet50_v2_adaptive_dense.yaml').read_text())
    base['runtime']['device']='cpu'
    base['data']={'raw_dir':'data/raw/imagenetv2','manifest':'data/processed/imagenetv2/exploration.json'}
    definition.update(base_config='configs/base.yaml',state_dir=str(tmp_path/'state'))
    (exp/'configs/base.yaml').write_text(yaml.safe_dump(base))
    path=exp/'configs/study.yaml';path.write_text(yaml.safe_dump(definition))
    monkeypatch.setattr(runner,'REPOSITORY_ROOT',root)
    monkeypatch.setattr(runner,'EXPERIMENT_DIR',exp)
    return controller.load_study(path)

@pytest.mark.parametrize('target',[1.2,1.4,1.6,1.8,2.])
def test_mixed_budgets_predict_exact_rank_storage(target):
    inventory=runner.model_layer_shapes('torchvision.resnet50')
    rng=random.Random(2026)
    methods={n:rng.choice(['TT','Tucker']) for n in LAYERS}
    priorities={n:rng.uniform(.3,3) for n in LAYERS}
    layers,count,fractions=resolve_budget(inventory,25557032,methods,priorities,target,{'Tucker':{'n_iter_max':2}})
    assert count==predict(layers,'torchvision.resnet50',25557032)
    assert abs(count/(25557032/target)-1)<.005
    assert all(options['factorization'] in ('TT','Tucker') for options in layers.values())
    assert all((n in layers)==(q<.98) for n,q in fractions.items())

@pytest.mark.parametrize('method',['TT','Tucker'])
@pytest.mark.parametrize('shape',[(64,16,1,1),(16,64,1,1),(16,16,3,3)])
def test_predicted_rank_count_matches_actual_decomposition_and_forward(method,shape):
    rank,count=representation(shape,method,.5)
    o,i,h,w=shape
    source=nn.Sequential(nn.Conv2d(i,o,(h,w),bias=False)).double().eval()
    settings={'factorization':method,'rank':list(rank)}
    if method=='Tucker':settings.update(fixed_rank_modes='spatial',decomposition_kwargs={'n_iter_max':2})
    compressed,_=compress_model(source,{'0':settings},implementation='factorized')
    assert sum(p.numel() for p in compressed.parameters())==count
    kernel=tensor_to_kernel(method,compressed[0].weight.to_tensor())
    x=torch.randn(2,i,7,7,dtype=torch.float64)
    torch.testing.assert_close(compressed(x),torch.nn.functional.conv2d(x,kernel),rtol=1e-9,atol=1e-9)

def test_screen_queue_then_joint_suggestions_use_feedback(adaptive_context):
    definition=adaptive_context['definition']
    study=optuna.create_study(directions=['maximize','minimize'],sampler=optuna.samplers.TPESampler(seed=2026))
    for case in definition['pilot_cases']:
        study.enqueue_trial(controller.pilot_parameters(definition,case))
    for index,case in enumerate(definition['pilot_cases']):
        trial=study.ask()
        layers=controller.suggest_layers(trial,definition)
        assert not layers if index==0 else set(layers)=={case['layer']}
        trial.set_user_attr('result',{'run_id':f'screen-{index}'})
        study.tell(trial,[70.2 if index==0 else 69-index*.01,25557032-index*1000])
    study.enqueue_trial({'target_compression':1.2})
    trial=study.ask();layers=controller.suggest_layers(trial,definition)
    assert 'adaptive.layer3.0.conv1.method' in trial.params
    assert trial.params['target_compression']==1.2
    allocation=trial.user_attrs['allocation']
    assert len(allocation['screening_runs'])==27
    assert allocation['predicted_parameter_count']==predict(layers,'torchvision.resnet50',25557032)
    study.tell(trial,[68.,allocation['predicted_parameter_count']])
    assert study.trials[-1].state==optuna.trial.TrialState.COMPLETE

def test_persistent_queue_includes_balanced_joint_seeds(adaptive_context):
    context=adaptive_context
    context['state_dir'].mkdir()
    study,metadata=controller.open_study(context,{'source_files_sha256':{}})
    assert len(study.trials)==205
    joint=study.trials[55:]
    assert all(sum(t.system_attrs['fixed_params']['target_compression']==target for t in joint)==30
               for target in (1.2,1.4,1.6,1.8,2.))
    assert joint[0].system_attrs['fixed_params']['adaptive.layer3.0.conv1.method']=='Tucker'
    assert joint[10].system_attrs['fixed_params']=={'target_compression':1.2}

def test_adaptive_validation_rejects_cp_and_missing_screen(adaptive_context):
    definition=deepcopy(adaptive_context['definition'])
    definition['methods']['convolution'].append('CP')
    adaptive_context['path'].write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError,match='methods must'):
        controller.load_study(adaptive_context['path'])
    definition=deepcopy(adaptive_context['definition'])
    definition['pilot_cases'].pop()
    definition['limits']['total_attempts']-=1
    adaptive_context['path'].write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError,match='screening must evaluate'):
        controller.load_study(adaptive_context['path'])
