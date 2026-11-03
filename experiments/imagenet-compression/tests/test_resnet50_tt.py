import pytest
import torch
from torch import nn
from torchvision import models
from tltorch import compress_model
from tltorch.utils.model_compression import tensor_to_kernel
import run_experiment as runner
from resnet50_tt_budget import DENSE_PARAMETERS, LAYERS, build_cases, total
from test_aggressive_budget import joint_context
import optuna_controller as controller
import yaml

def test_budgets_and_scopes_match_real_model():
    with torch.device('meta'):
        model = models.resnet50(weights=None)
    assert sum(p.numel() for p in model.parameters()) == DENSE_PARAMETERS
    assert len(LAYERS) == 27
    cases, plan = build_cases()
    assert len(cases) == 13
    for case, expected in zip(cases, plan):
        assert total(case['weight_fractions']) == expected['predicted_parameter_count']
        assert abs(expected['predicted_total_compression']/expected['target_total_compression']-1) < .001
        if case['name'].startswith('focused') and case['target_total_compression'] <= 1.6:
            assert len(case['weight_fractions']) == 9
            assert all(n.endswith('conv2') for n in case['weight_fractions'])
    for target in (1.3,1.4,1.5,1.6,1.8,2.):
        pair=[p for p in plan if p['target_total_compression']==target]
        assert len(pair)==2
        assert abs(pair[0]['predicted_parameter_count']/pair[1]['predicted_parameter_count']-1)<.001
    assert runner.selected_weights({'model':'torchvision.resnet50','weights':'ResNet50_Weights.IMAGENET1K_V2'}).transforms().resize_size == [232]

@pytest.mark.parametrize('channels', [(32,8),(8,32)])
def test_pointwise_tt_forward_matches_independent_contraction(channels):
    i,o=channels
    source=nn.Sequential(nn.Conv2d(i,o,1,bias=False)).double().eval()
    compressed, report=compress_model(source, {'0':{'factorization':'TT','rank':.45}}, implementation='factorized')
    cores=compressed[0].weight.factors
    kernel=torch.einsum('ir,rhs,swt,to->oihw',cores[0][0],cores[1],cores[2],cores[3][...,0])
    x=torch.randn(2,i,5,5,dtype=torch.float64)
    torch.testing.assert_close(compressed(x),torch.nn.functional.conv2d(x,kernel),rtol=1e-10,atol=1e-10)
    assert sum(p.numel() for p in compressed.parameters()) < sum(p.numel() for p in source.parameters())

def test_partial_joint_cases_preserve_dense_omissions_and_reject_unknown_layers(joint_context):
    definition=joint_context['definition']
    definition['allow_partial_joint_cases']=True
    case=definition['joint_cases'][1]
    omitted=next(iter(case['weight_fractions']))
    case['weight_fractions'].pop(omitted)
    path=joint_context['path']
    path.write_text(yaml.safe_dump(definition))
    context=controller.load_study(path)
    class Trial:
        def suggest_categorical(self,key,values): return case['name']
    layers=controller.suggest_layers(Trial(),context['definition'])
    assert omitted not in layers
    assert set(layers)==set(case['weight_fractions'])
    case['weight_fractions']['unknown.conv']=.5
    path.write_text(yaml.safe_dump(definition))
    with pytest.raises(ValueError,match='nonempty subset'):
        controller.load_study(path)
