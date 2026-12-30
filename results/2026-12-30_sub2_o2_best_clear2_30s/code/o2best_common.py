import os

ROOT = "/mnt/hdd/suhlee/o2-best-clear2-30s-20261230"
DATA = os.path.join(ROOT, "data")
RUNS = [
    {"run": "o2best_town15_s500", "map": "Town15", "spawn": 500,
     "traffic": 15, "seed": 43, "label": "Town15 spawn500"},
    {"run": "o2best_town12_s3000", "map": "Town12", "spawn": 3000,
     "traffic": 15, "seed": 48, "label": "Town12 spawn3000"},
]
N_FRAMES = 300
START_SAVED = 10  # saved-frame slice [10:310], as clear6 30s videos


def saved_indices(run):
    d = os.path.join(DATA, run)
    if not os.path.isdir(d):
        return []
    return sorted(int(x.split("_")[1]) for x in os.listdir(d)
                  if x.startswith("frame_"))


def target_indices(run):
    inds = saved_indices(run)
    if len(inds) < START_SAVED + N_FRAMES:
        raise RuntimeError(f"{run} saved={len(inds)} need>="
                           f"{START_SAVED + N_FRAMES}")
    return inds[START_SAVED:START_SAVED + N_FRAMES]
