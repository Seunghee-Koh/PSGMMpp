from configs.training import train_config


def update_config(config, **kwargs):
    if isinstance(config, (tuple, list)):
        for c in config:
            update_config(c, **kwargs)
    else:
        for k, v in kwargs.items():
            if hasattr(config, k):
                setattr(config, k, v)
            elif "." in k:
                # allow --some_config.some_param=True
                config_name, param_name = k.split(".")
                if type(config).__name__ == config_name:
                    if hasattr(config, param_name):
                        setattr(config, param_name, v)
                    else:
                        print(f"Warning: {config_name} does not accept parameter: {k}")
            elif isinstance(config, train_config):
                print(f"Warning: unknown parameter {k}")

TASK_DICT={
    'LLL': ('LS10', 'LS6', 'LS78', 'LS9'),
    'LUL': ('LS12', 'LS3', 'LS4', 'LS5'),
    'RLL': ('RS6', 'RS7', 'RS8', 'RS9', 'RS10'),
    'RML': ('RS4', 'RS5'),
    'RUL': ('RS1', 'RS2', 'RS3'),
}


def get_data_specification(task):
    if task not in TASK_DICT.keys():
        raise NotImplementedError(f"config.task must be in {TASK_DICT.keys()}")
    else: 
        cls_name = TASK_DICT[task]
        return {"cls_name": cls_name, "num_class": len(cls_name)}
