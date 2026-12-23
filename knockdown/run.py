"""Run the whole pipeline: cross-validation of every stage, final fit on all training data, prediction file.

    python -m knockdown.run            reuse the stages already saved in knockdown/artifacts
    python -m knockdown.run --fresh    recompute everything
"""
import argparse
import time

import numpy as np

from . import baseline, blend, config as cfg, gaussian, kernel, net, stack, stage2
from .data import Dataset, write_predictions
from .validation import Scorer, cross_fit, make_folds


def cached(name, compute, fresh):
    """(oof, test) predictions of a stage, loaded from disk when available, otherwise computed and saved."""
    path = cfg.ARTIFACT_DIR / f"{name}.npz"
    if path.exists() and not fresh:
        saved = np.load(path)
        models = [key[4:] for key in saved.files if key.startswith("oof/")]
        return {m: saved[f"oof/{m}"] for m in models}, {m: saved[f"test/{m}"] for m in models}
    start = time.time()
    oof, test = compute()
    cfg.ARTIFACT_DIR.mkdir(exist_ok=True)
    np.savez(path, **{f"oof/{m}": p for m, p in oof.items()}, **{f"test/{m}": p for m, p in test.items()})
    print(f"[{name}] computed in {(time.time() - start) / 60:.1f} min", flush=True)
    return oof, test


def main(fresh=False):
    ds = Dataset()
    folds = make_folds(ds)
    scorer = Scorer(ds)

    # stage 1: three families of entry-level models, cross-fitted on the same folds
    families = {
        "kernel": lambda visible, target: kernel.fit_predict(ds, visible, target, cfg.KERNEL_MODELS),
        "gaussian": lambda visible, target: gaussian.fit_predict(ds, visible, target, **cfg.GAUSSIAN),
        "pcnet": lambda visible, target: net.fit_predict(ds, visible, target),
    }
    oof1, test1 = {}, {}
    for name, fit_predict in families.items():
        oof, test = cached(name, lambda: cross_fit(fit_predict, ds, folds), fresh)
        oof1.update(oof)
        test1.update(test)
    oof1["stack"], test1["stack"], stack_weights = stack.cross_fit(ds, folds, oof1, test1)

    # stage 2: pair-level models fed with the stack (first: it is the base of the residual connection) and the
    # individual stage-1 models. Each entry carries the stage-1 prediction made without its own response:
    # out-of-fold for a training entry, full fit for a test entry.
    is_test = ds.test[: cfg.N_SCORED, :, None]
    stage1 = {m: np.where(is_test, test1[m], oof1[m]) for m in ["stack"] + [m for m in oof1 if m != "stack"]}

    def fit_stage2(visible, target):
        return stage2.fit_predict(ds, visible, target, stage1)

    oof2, test2 = cached("stage2", lambda: cross_fit(fit_stage2, ds, folds), fresh)
    final_oof, final_test, blend_weights = blend.cross_fit(ds, folds, scorer, oof2, test2)

    print("\nCross-validated score (mean row-wise Pearson, weighted to the test distribution)")
    scorer.report("baseline", baseline.predict(ds))
    for name, pred in {**oof1, **oof2}.items():
        scorer.report(name, pred)
    scorer.report("final blend", final_oof)
    print("\nstack weights:", stack_weights)
    print("blend weights:", blend_weights)
    write_predictions(ds, final_test)
    print(f"\npredictions written to {cfg.PREDICTION_PATH}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fresh", action="store_true", help="ignore saved stages and recompute everything")
    main(parser.parse_args().fresh)
