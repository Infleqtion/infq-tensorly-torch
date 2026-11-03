"""Shape-only TT budgets for paired ResNet50-V2 stage-3/4 experiments."""
from functools import lru_cache
from run_experiment import model_layer_shapes
from tltorch.factorized_tensors.tt_rank import resolve_tt_rank, tt_parameter_count

DENSE_PARAMETERS = 25557032
INVENTORY = model_layer_shapes('torchvision.resnet50')
LAYERS = tuple(n for n in INVENTORY if n.startswith(('layer3.', 'layer4.'))
               and n.rsplit('.', 1)[-1] in ('conv1', 'conv2', 'conv3'))

def shape(name):
    out_channels, in_channels, h, w = INVENTORY[name]
    return (in_channels, h, w, out_channels)

def dense_count(name):
    from math import prod
    return prod(INVENTORY[name])

@lru_cache(None)
def count(name, fraction):
    return tt_parameter_count(shape(name), resolve_tt_rank(shape(name), fraction))

def total(fractions):
    return DENSE_PARAMETERS + sum(count(n, q) - dense_count(n) for n, q in fractions.items())

def calibrate(target, policy):
    selected = LAYERS if policy == 'spread' or target > 1.6 else tuple(n for n in LAYERS if n.endswith('conv2'))
    desired = DENSE_PARAMETERS / target
    def fractions(q):
        return {n: round(q * (1.5 if policy == 'focused' and target > 1.6 and not n.endswith('conv2') else 1), 10)
                for n in selected}
    low, high = .01, (2/3 if policy == 'focused' and target > 1.6 else .99)
    for _ in range(32):
        q = (low + high) / 2
        if total(fractions(q)) < desired:
            low = q
        else:
            high = q
    result = min((fractions(low), fractions(high)), key=lambda f: abs(total(f)-desired))
    # Integer ranks produce steps. Adjust a few individual budgets locally to
    # match the global count while keeping the allocation policies close.
    for _ in range(3):
        current = total(result)
        best = (abs(current-desired), None, None)
        for name, q in result.items():
            for step in range(-100, 101):
                candidate = round(q + step * .00005, 10)
                if not 0 < candidate <= 1:
                    continue
                predicted = current - count(name, q) + count(name, candidate)
                score = abs(predicted-desired)
                if score < best[0]:
                    best = (score, name, candidate)
        if best[1] is None:
            break
        result[best[1]] = best[2]
    actual = total(result)
    assert abs(actual/desired-1) < .001, (target, policy, actual, desired)
    return result

def build_cases():
    cases = [{'name': 'dense', 'weight_fractions': {}}]
    plan = [{'case': 'dense', 'target_total_compression': 1.,
             'predicted_parameter_count': DENSE_PARAMETERS,
             'predicted_total_compression': 1., 'compressed_layers': 0}]
    for target in (1.4, 2., 1.8, 1.6, 1.5, 1.3):
        for policy in ('focused', 'spread'):
            fractions = calibrate(target, policy)
            name = f'{policy}-{target:.1f}x'
            cases.append({'name': name, 'target_total_compression': target,
                          'weight_fractions': fractions})
            actual = total(fractions)
            plan.append({'case': name, 'target_total_compression': target,
                         'predicted_parameter_count': actual,
                         'predicted_total_compression': DENSE_PARAMETERS/actual,
                         'compressed_layers': len(fractions)})
    return cases, plan
