from configs.training import train_config as TRAIN_CONFIG
from utils.train_utils import init_config
import fire, os, json
from utils.trainer import MyTrainer
import json
from dataclasses import asdict




def main(**kwargs):
   
    model_root = kwargs['model_root']
    with open(f'{model_root}/configs.json', 'r', encoding='utf-8') as file:
        model_kwargs = json.load(file)
    kwargs['weight_path'] = os.path.join(model_root, f'model_val_best.pth')
    model_kwargs.update(kwargs)
    
    model_cfg = TRAIN_CONFIG()
    init_config(model_cfg, **model_kwargs)

    os.makedirs(model_cfg.output_dir, exist_ok=True)

    with open(os.path.join(model_cfg.output_dir, "configs.json"), "w") as json_file:
        cfg_dict = asdict(model_cfg)
        print(cfg_dict)
        json.dump(cfg_dict, json_file)

    model_trainer = MyTrainer(model_cfg) 
    out_df = model_trainer.evaluate(dl_pred=model_trainer.dl_test)

    avg_out = out_df.groupby('tag')[out_df.columns.difference(['code', 'tag'])].mean()

    out_df.to_csv(os.path.join(model_cfg.output_dir, f'measure{"_".join(model_cfg.cls_name)}.csv'))
    avg_out.to_csv(os.path.join(model_cfg.output_dir, f'avg_measure{"_".join(model_cfg.cls_name)}.csv'))


if __name__ == '__main__':
    fire.Fire(main)
