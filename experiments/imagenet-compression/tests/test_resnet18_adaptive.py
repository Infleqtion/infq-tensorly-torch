from pathlib import Path
import random
import optuna
import pytest
import torch
from torchvision import models
import yaml
import run_experiment as runner
import optuna_controller as controller
from adaptive_compression import resolve_budget,predict

SOURCE=Path(__file__).parents[1]

@pytest.mark.parametrize('model,weights,family',[
    ('torchvision.resnet18','ResNet18_Weights.IMAGENET1K_V1','resnet18'),
    ('torchvision.resnet50','ResNet50_Weights.IMAGENET1K_V2','resnet50'),
    ('torchvision.wide_resnet101_2','Wide_ResNet101_2_Weights.IMAGENET1K_V2','wide_resnet101_2')])
def test_model_catalog_tags(model,weights,family):
    assert runner.model_run_tags({'model':model,'weights':weights})=={
        'model_family':family,'model_weights':weights.split('.')[-1],'train_dataset':'imagenet1k'}

@pytest.fixture
def context(execution_repo,tmp_path,monkeypatch):
    root,exp=execution_repo
    definition=yaml.safe_load((SOURCE/'configs/studies/resnet18_v1_adaptive.yaml').read_text())
    base=yaml.safe_load((SOURCE/'configs/resnet18_v1_adaptive_dense.yaml').read_text())
    base['runtime']['device']='cpu'
    base['data']={'raw_dir':'data/raw/imagenetv2','manifest':'data/processed/imagenetv2/exploration.json'}
    definition.update(base_config='configs/base.yaml',state_dir=str(tmp_path/'state'))
    (exp/'configs/base.yaml').write_text(yaml.safe_dump(base))
    path=exp/'configs/study.yaml';path.write_text(yaml.safe_dump(definition))
    monkeypatch.setattr(runner,'REPOSITORY_ROOT',root);monkeypatch.setattr(runner,'EXPERIMENT_DIR',exp)
    return controller.load_study(path)

def test_resnet18_scope_and_persistent_queue(context):
    definition=context['definition']
    assert len(definition['enabled_layers'])==8 and len(definition['pilot_cases'])==17
    assert context['base']['weights']=='ResNet18_Weights.IMAGENET1K_V1'
    with torch.device('meta'):model=models.resnet18(weights=None)
    assert sum(p.numel() for p in model.parameters())==11689512
    context['state_dir'].mkdir()
    study,_=controller.open_study(context,{'source_files_sha256':{}})
    assert len(study.trials)==167
    for target in (1.2,1.4,1.6,1.8,2.):
        assert sum(t.system_attrs['fixed_params'].get('target_compression')==target for t in study.trials)==30

@pytest.mark.parametrize('target',[1.2,1.4,1.6,1.8,2.])
def test_resnet18_budgets(context,target):
    definition=context['definition'];names=definition['enabled_layers']
    rng=random.Random(2026)
    methods={n:rng.choice(['TT','Tucker']) for n in names}
    priorities={n:rng.uniform(.3,3) for n in names}
    layers,count,_=resolve_budget(runner.model_layer_shapes('torchvision.resnet18'),11689512,methods,priorities,target,definition['fitting'])
    assert count==predict(layers,'torchvision.resnet18',11689512)
    assert abs(count/(11689512/target)-1)<.005

def test_resnet18_joint_suggestions_follow_screening(context):
    definition=context['definition']
    study=optuna.create_study(directions=['maximize','minimize'])
    for case in definition['pilot_cases']:
        study.enqueue_trial(controller.pilot_parameters(definition,case))
    for index,case in enumerate(definition['pilot_cases']):
        trial=study.ask();controller.suggest_layers(trial,definition)
        trial.set_user_attr('result',{'run_id':f'screen-{index}'})
        study.tell(trial,[56.8-index*.1,11689512-index*1000])
    study.enqueue_trial({'target_compression':2.})
    trial=study.ask();layers=controller.suggest_layers(trial,definition)
    assert trial.user_attrs['allocation']['predicted_parameter_count']==predict(layers,'torchvision.resnet18',11689512)
    assert set(layers).issubset(definition['enabled_layers'])
