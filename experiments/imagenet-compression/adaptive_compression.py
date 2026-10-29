"""Sensitivity-guided, budget-normalized TT/Tucker allocation search.

Optuna chooses a method and relative retention priority per eligible layer.
A shared scale maps priorities to the requested whole-model parameter budget;
priorities that saturate at one leave that layer dense. Integer ranks are then
adjusted locally. All resolved choices and screening evidence are recorded.
"""
from functools import lru_cache
import math
import statistics

import run_experiment as runner
from tensorly.tucker_tensor import validate_tucker_rank
from tltorch.factorized_tensors.tt_rank import resolve_tt_rank, tt_parameter_count


@lru_cache(maxsize=200000)
def representation(shape, method, fraction):
    o, i, h, w = shape
    if fraction >= .98:
        return None, math.prod(shape)
    fraction = max(.01, fraction)
    if method == 'TT':
        physical = (i, h, w, o)
        rank = resolve_tt_rank(physical, float(fraction))
        return tuple(rank), tt_parameter_count(physical, rank)
    rank = validate_tucker_rank(shape, float(fraction), fixed_modes=[2, 3])
    rank = (min(rank[0], o, i*h*w), min(rank[1], i, o*h*w), h, w)
    return rank, math.prod(rank) + sum(a*b for a,b in zip(shape,rank))


def resolve_budget(inventory, dense_parameters, methods, priorities, target, fitting):
    names = tuple(methods)
    untouched = dense_parameters - sum(math.prod(inventory[n]) for n in names)
    desired = dense_parameters / target
    def resolve(scale):
        fractions = {n: round(max(.01, min(1., scale*priorities[n])), 7) for n in names}
        return fractions, untouched + sum(representation(tuple(inventory[n]), methods[n], q)[1] for n,q in fractions.items())
    low, high = 0., 1/min(priorities.values())
    for _ in range(32):
        middle = (low+high)/2
        if resolve(middle)[1] < desired:
            low=middle
        else:
            high=middle
    fractions, actual = min((resolve(low),resolve(high)),key=lambda pair:abs(pair[1]-desired))
    # Refine just enough to avoid rank quantization confounding matched budgets.
    for _ in range(4):
        best = (abs(actual-desired),None,None,None)
        for n,q in fractions.items():
            old=representation(tuple(inventory[n]),methods[n],q)[1]
            for offset in range(-30,31):
                candidate=round(max(.01,min(1.,q+offset*.001)),7)
                count=actual-old+representation(tuple(inventory[n]),methods[n],candidate)[1]
                if abs(count-desired)<best[0]:
                    best=(abs(count-desired),n,candidate,count)
        if best[1] is None: break
        _,n,q,actual=best
        fractions[n]=q
    if abs(actual/desired-1)>.005:
        raise ValueError(f'Cannot match parameter budget: {actual}, requested {desired}')
    layers={}
    for n,q in fractions.items():
        rank,count=representation(tuple(inventory[n]),methods[n],q)
        if rank is None: continue
        layers[n]={'factorization':methods[n],'rank':list(rank)}
        if methods[n]=='Tucker':
            layers[n].update(fixed_rank_modes='spatial',decomposition_kwargs=dict(fitting['Tucker']))
    return layers, actual, fractions


def screening_evidence(study, definition):
    count=len(definition['pilot_cases'])
    trials=study.get_trials(deepcopy=False)
    baseline=trials[0]
    if baseline.state.name!='COMPLETE':
        raise RuntimeError('Dense screening reference did not complete')
    result={}
    for trial,case in zip(trials[1:count],definition['pilot_cases'][1:]):
        if trial.state.name!='COMPLETE':
            raise RuntimeError('Sensitivity screening did not complete; review failed evidence')
        result[(case['layer'],case['factorization'])]={'loss_pp':baseline.values[0]-trial.values[0],
            'run_id':trial.user_attrs['result']['run_id'],'top1_percent':trial.values[0]}
    return result


def suggest(trial,definition):
    evidence=screening_evidence(trial.study,definition)
    settings=definition['adaptive']
    target=trial.suggest_categorical('target_compression',settings['targets'])
    methods={}
    sensitivity={}
    provenance={}
    for name in definition['enabled_layers']:
        method=trial.suggest_categorical(f'adaptive.{name}.method',['TT','Tucker'])
        methods[name]=method
        loss=max(0.,evidence[(name,method)]['loss_pp'])
        sensitivity[name]=math.sqrt(loss+.2)
        provenance[name]=evidence[(name,method)]['run_id']
    median=statistics.median(sensitivity.values())
    priorities={n:max(.5,min(3.,sensitivity[n]/median))*trial.suggest_float(
        f'adaptive.{n}.priority',.5,2.,log=True) for n in methods}
    inventory=runner.model_layer_shapes(settings['model'])
    layers,count,fractions=resolve_budget(inventory,settings['dense_parameters'],methods,priorities,target,definition['fitting'])
    trial.set_user_attr('allocation',{'target_compression':target,'predicted_parameter_count':count,
        'resolved_fractions':fractions,'screening_runs':provenance,'proposed_methods':methods,
        'dense_layers':[n for n in methods if n not in layers]})
    return layers


def predict(layers,model,dense_parameters):
    inventory=runner.model_layer_shapes(model)
    count=dense_parameters
    for name,options in layers.items():
        shape=inventory[name]
        rank=options['rank']
        if options['factorization']=='TT':
            physical=(shape[1],*shape[2:],shape[0])
            actual=resolve_tt_rank(physical,rank)
            compressed=tt_parameter_count(physical,actual)
        else:
            actual=validate_tucker_rank(shape,rank,fixed_modes=[2,3])
            compressed=math.prod(actual)+sum(a*b for a,b in zip(shape,actual))
        count+=compressed-math.prod(shape)
    return count
