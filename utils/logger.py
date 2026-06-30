from functools import wraps
from time import perf_counter
import wandb
import pandas as pd


def logger(func):
    @wraps(func)
    def _decorated(*args, **kwargs):
        start = perf_counter()
        res = func(*args, **kwargs)
        end = perf_counter()
        time_elapsed = round(end - start)
        mins = time_elapsed // 60
        secs = time_elapsed % 60
        print(f"{func.__name__}: {mins} min {secs} sec.")

        return res

    return _decorated

def _log_metrics(results_train, results_val):
    metrics = {"train": results_train, "val": results_val}
    metrics = pd.DataFrame(metrics)
    print(metrics)



def _log_wandb(epoch,
               results_train,
               results_val=None,
               results_pred=None,
               results_test=None,
               res_test_best=None):

    log_dict = {}
    # train
    for k, v in results_train.items():
        log_dict[k] = v
    # val
    if results_val is not None:
        for k, v in results_val.items():
            log_dict[k] = v
    # pred dice
    if results_pred is not None:
        for k, v in results_pred.items():
            log_dict[f'Dice_pred/{k}'] = v
    # test dice
    if results_test is not None:
        for k, v in results_test.items():
            log_dict[f'Dice_test/{k}'] = v
    # best test dice
    if res_test_best is not None:
        for k, v in res_test_best.items():
            log_dict[f'Dice_test_best/{k}'] = v
    wandb.log(log_dict, step=epoch, commit=True)