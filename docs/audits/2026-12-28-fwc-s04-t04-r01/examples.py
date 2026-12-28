"""Pass one of these policies to interact after constructing Batch under AppLauncher."""
from interface import original, np


def spc(view,trim):
    return original(view,trim)[1]


def independent(view,trim):
    # Minimal independent G action. No old control law, conversion or truth input.
    return trim.copy()


def interact(batch,policy,steps):
    trims = batch.trim.copy()
    observations = batch.reset()
    for _ in range(steps):
        actions = np.stack([policy(o,t.copy()) for o,t in zip(observations,trims)])
        observations,reasons = batch.step(actions)
        if any(reasons):
            return observations,reasons
    return observations,tuple(batch.reasons)
