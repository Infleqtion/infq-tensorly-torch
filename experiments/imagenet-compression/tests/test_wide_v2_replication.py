from pathlib import Path
import pytest
from torchvision import models
import yaml
import run_experiment as runner
import optuna_controller as controller

ROOT=Path(__file__).parents[1]

def test_v2_study_repeats_v1_layer_and_rank_space():
    old=yaml.safe_load((ROOT/'configs/studies/wide_resnet101_2_tt_aggressive.yaml').read_text())
    new=yaml.safe_load((ROOT/'configs/studies/wide_resnet101_2_v2_tt_aggressive.yaml').read_text())
    for key in ('enabled_layers','methods','storage_targets','joint_cases','limits','sampler','fitting'):
        assert new[key]==old[key]
    assert new['study_name']!=old['study_name']
    assert new['state_dir']!=old['state_dir']
    assert new['trial_config_dir']!=old['trial_config_dir']
    assert len(new['joint_cases'])==10
    base,_=runner.load_config(ROOT/'configs/wide_resnet101_2_v2_tt_aggressive_dense.yaml')
    assert base['weights']=='Wide_ResNet101_2_Weights.IMAGENET1K_V2'
    assert runner.selected_weights(base) is models.Wide_ResNet101_2_Weights.IMAGENET1K_V2
    assert runner.selected_weights(base).transforms().resize_size==[232]
    old_base,_=runner.load_config(ROOT/'configs/wide_resnet101_2_tt_aggressive_dense.yaml')
    assert runner.selected_weights(old_base).transforms().resize_size==[256]
    assert old_base['data']==base['data']
    controller.load_study(ROOT/'configs/studies/wide_resnet101_2_v2_tt_aggressive.yaml')

@pytest.mark.parametrize('identifier',['Wide_ResNet101_2_Weights.DEFAULT','ResNet50_Weights.IMAGENET1K_V2','ResNet18_Weights.IMAGENET1K_V1'])
def test_wrong_or_implicit_weights_are_still_rejected(identifier):
    with pytest.raises(ValueError,match='requires Wide_ResNet101_2'):
        runner.selected_weights({'model':'torchvision.wide_resnet101_2','weights':identifier})
