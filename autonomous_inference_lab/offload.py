"""One-layer placement comparisons, with a separate cache control if needed."""

from dataclasses import replace


def fits(control, layer_mib, limits):
    # Maintain the usual admission threshold and allow for desktop memory drift.
    return control.min_free >= 1200 and limits.allows(control.peak_used, control.min_free, layer_mib + 128)


def sweep(base, target, steps, layer_mib, measure, record, verdict, limits):
    current = base
    control = measure(base, target, 'curve')
    if base.value == 'q8_0' and not fits(control, layer_mib, limits):
        # Narrowing V is a lossy hypothesis. Keep the CPU count fixed for this measurement.
        current = replace(base, value='q4_0')
        control = measure(current, target, 'cache-control')
    changed_cache = current != base
    best = base
    for step in range(min(steps, base.cpu)):
        if not fits(control, layer_mib, limits):
            print('Stop descent: insufficient headroom for another layer.', flush=True)
            break
        trial = replace(current, cpu=current.cpu-1)
        result = measure(trial, target, 'candidate')
        after = measure(current, target, 'control')
        decision = verdict(control, result, after)
        if decision == 'provisional improvement':
            repeat = measure(trial, target, 'confirmation')
            final = measure(current, target, 'control')
            decision = verdict(after, repeat, final)
            if decision == 'provisional improvement':
                best = trial
        record(trial, decision, best)
        if best != trial or step+1 == steps or not trial.cpu:
            break
        current = trial
        control = measure(current, target, 'new-control')
    if changed_cache:
        original = measure(base, target, 'original-control')
        if best != base:
            # A win relative to Q4 alone is insufficient. Verify against the original Q8 setup.
            trial = best
            for _ in range(2):
                result = measure(trial, target, 'combined')
                after = measure(base, target, 'original-control')
                decision = verdict(original, result, after)
                if decision != 'provisional improvement':
                    best = base
                    break
                original = after
            record(trial, decision, best)
    return best
