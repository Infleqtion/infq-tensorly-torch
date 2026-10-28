"""Deterministic, shape-only TT budgets for the Wide ResNet101-2 joint pilot.

Fractions refer to retained convolution weights, not whole-model compression.
The stage-4 multiplier is a hypothesis for comparison, not an optimal allocator.
"""
from functools import lru_cache

from tltorch.factorized_tensors.tt_rank import resolve_tt_rank, tt_parameter_count


DENSE_PARAMETERS = 126886696
STAGE3_LAYERS = tuple(f"layer3.{i}.conv2" for i in range(23))
STAGE4_LAYERS = tuple(f"layer4.{i}.conv2" for i in range(3))
LAYERS = (*STAGE3_LAYERS, *STAGE4_LAYERS)
STAGE3_WEIGHTS = 23 * 512 * 512 * 9
STAGE4_WEIGHTS = 3 * 1024 * 1024 * 9
UNTOUCHED_PARAMETERS = DENSE_PARAMETERS - STAGE3_WEIGHTS - STAGE4_WEIGHTS


@lru_cache(maxsize=None)
def retained_weight_parameters(stage, fraction):
    channels = {3: 512, 4: 1024}[stage]
    shape = (channels, 3, 3, channels)
    ranks = resolve_tt_rank(shape, fraction)
    return tt_parameter_count(shape, ranks)


def total_parameters(stage3_fraction, stage4_fraction):
    return (UNTOUCHED_PARAMETERS + 23 * retained_weight_parameters(3, stage3_fraction)
            + 3 * retained_weight_parameters(4, stage4_fraction))


def case_for(target, stage4_multiplier=1.0):
    """Choose nearby fractions using resolved core counts, without loading weights.

    Match the two policies to a common whole-model budget within 0.1%.
    Boundary targets stay inside [1.4, 2.0] after integer rank rounding.
    """
    ideal = DENSE_PARAMETERS / target
    fraction = ((ideal - UNTOUCHED_PARAMETERS)
                / (STAGE3_WEIGHTS + stage4_multiplier * STAGE4_WEIGHTS))
    candidates = []
    for step in range(-200, 201):
        q3 = round(fraction + step * 0.00001, 10)
        q4 = round(stage4_multiplier * q3, 10)
        if not 0 < q3 <= 1 or not 0 < q4 <= 1:
            continue
        count = total_parameters(q3, q4)
        factor = DENSE_PARAMETERS / count
        if not 1.4 <= factor <= 2.0:
            continue
        candidates.append((abs(count - ideal), q3, q4, count))
    if not candidates:
        raise ValueError(f"Cannot satisfy the total compression budget: {target}")
    _, q3, q4, count = min(candidates)
    policy = "uniform" if stage4_multiplier == 1.0 else "protect-stage4"
    fractions = {name: q3 for name in STAGE3_LAYERS}
    fractions.update({name: q4 for name in STAGE4_LAYERS})
    case = {"name": f"{policy}-{target:.1f}x", "target_total_compression": float(target),
            "weight_fractions": fractions}
    summary = {"case": case["name"], "target_total_compression": target,
               "stage3_retained_fraction_request": q3, "stage4_retained_fraction_request": q4,
               "predicted_parameter_count": count,
               "predicted_total_compression": DENSE_PARAMETERS / count}
    return case, summary


def build_cases():
    cases = [{"name": "dense", "weight_fractions": {}}]
    summaries = [{"case": "dense", "target_total_compression": 1.0,
                  "stage3_retained_fraction_request": 1.0,
                  "stage4_retained_fraction_request": 1.0,
                  "predicted_parameter_count": DENSE_PARAMETERS,
                  "predicted_total_compression": 1.0}]
    # Evaluate the endpoints first so the strongest compression appears early.
    for target in (1.4, 2.0, 1.6, 1.8):
        for multiplier in (1.0, 1.5):
            case, summary = case_for(target, multiplier)
            cases.append(case)
            summaries.append(summary)
        if target == 2.0:
            count = total_parameters(0.5, 0.5)
            cases.append({"name": "uniform-half-weights", "target_total_compression": DENSE_PARAMETERS / count,
                          "weight_fractions": dict.fromkeys(LAYERS, 0.5)})
            summaries.append({"case": "uniform-half-weights", "target_total_compression": DENSE_PARAMETERS / count,
                              "stage3_retained_fraction_request": 0.5,
                              "stage4_retained_fraction_request": 0.5,
                              "predicted_parameter_count": count,
                              "predicted_total_compression": DENSE_PARAMETERS / count})
    return cases, summaries
