import torch
from utils.trainer import MyTrainer
import torch
import os

import fire
from configs.training import train_config as TRAIN_CONFIG
from utils.train_utils import init_config, _set_rng_seed


from dataclasses import asdict
import json
import wandb
from datetime import datetime



def main(**kwargs):
    train_cfg = TRAIN_CONFIG()
    init_config(train_cfg, **kwargs)
    print(asdict(train_cfg))

    torch.cuda.set_device(train_cfg.gpu[0])
    if train_cfg.seed > -1:
        _set_rng_seed(train_cfg.seed)
    os.environ["CUDA_VISIBLE_DEVICES"] = ','.join([str(i) for i in train_cfg.gpu])


    cur_time = datetime.now().strftime("%Y%m%d-%H%M%S")
    train_cfg.save_root = os.path.join(train_cfg.log_dir, train_cfg.task, train_cfg.run_name, cur_time)
    if train_cfg.json_name == '':
        train_cfg.json_name = '_'.join(train_cfg.save_root.split('/')[-3:])


    os.makedirs(train_cfg.save_root, exist_ok=True)

    with open(os.path.join(train_cfg.save_root, "configs.json"), "w") as json_file:
        cfg_dict = asdict(train_cfg)
        print(cfg_dict)
        json.dump(cfg_dict, json_file)


    run = None
    if train_cfg.wandb:
        run = wandb.init(
            project=train_cfg.project_name,
            name=f"{train_cfg.run_name}_{train_cfg.task}",
            dir=train_cfg.save_root
        )
    train_cfg.run = run
    if train_cfg.wandb:
        train_cfg.wandb_name = run.name

        wandb.config.update(asdict(train_cfg))

    trainer = MyTrainer(train_cfg)
    trainer.train()
    _, avg_out = trainer.pred_best()
    if train_cfg.wandb:
        for metric, values in avg_out.items():
            for k, v in values.items():
                wandb.run.summary[f"best/{metric}_{k}"] = v


    if train_cfg.wandb:
        wandb.finish()

if __name__ == '__main__':
    fire.Fire(main)
