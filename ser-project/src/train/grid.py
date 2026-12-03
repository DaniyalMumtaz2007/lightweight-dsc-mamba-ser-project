import time

from src import config as C
from src.train import trainer


def run_grid(models=('dsc_pool', 'dsc_mamba_t4'),
             splits=('speaker_5fold',),
             folds=range(5),
             corpus='ravdess',
             tag='',
             loss_type='ce',
             **kwargs):
    print(f"=== Starting Grid Execution on {corpus.upper()} ===")
    print(f"Models: {list(models)} | Splits: {list(splits)} | Folds: {list(folds)}")

    for model_name in models:
        for split in splits:
            for fold in folds:
                run_name = f"v1_{model_name}_{corpus}_{split}-f{fold}{('_' + tag) if tag else ''}"
                exp_dir = C.EXPERIMENTS_DIR / run_name

                if (exp_dir / 'metrics.json').exists():
                    print(f"Skipping completed run: {run_name}")
                    continue

                print(f"\n--- Launching {run_name} ---")
                start_t = time.time()
                trainer.fit(
                    model_name=model_name,
                    split=split,
                    fold=fold,
                    corpus=corpus,
                    name=run_name,
                    tag=tag,
                    loss_type=loss_type,
                    **kwargs,
                )
                print(f"Run elapsed time: {time.time() - start_t:.1f}s")

    print(f"\n=== Grid Execution on {corpus.upper()} Finished! ===")
