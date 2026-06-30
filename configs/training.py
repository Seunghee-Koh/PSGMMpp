from dataclasses import dataclass

@dataclass
class train_config:
    gpu: tuple = (0,1,2,3)
    task: str = "TEST"
    run_name: str = "main_baseline"

    # dataloader
    cloud_name: tuple = ('Bronchus', 'Artery')
    data_dir: str = ""
    skel_dir: str = '' 
    num_samples: int = 20000
    save_root: str = ''
    num_cloud_samples: int = -1

    json_name: str =''
    cls_name: tuple = ()


    seed: int = -1 # Acviated when seed > -1

    ### Loss
    cls_weighted_loss: bool = False
    dsc_loss_weight:float = 1
    em_weight: float=2

    #evaluation
    eval_freq: int = 5
    eval_min: int = -1

    # Dataloader
    batch_size: int = 1
    num_workers: int = 8 



    ## Model

    # Architecture
    num_class: int = 0
    fps_mu: bool = True

    # Embedding
    dim_embed: int = 4 # activated when dim_embed > 0

    # DGCNN param
    knn_neighbor: int = 20
    dropout : float = 0.5
    num_blocks: int = 5
    dim_z: int = 256
    dim_feat : int=1024 
    norm: str = 'batch' # batch / group / none

    # Decoder scheme
    n_gmm: int = 128    

    ## Training

    #optimizer
    max_lr: float = 1e-4
    min_lr: float = 5e-5
    warmup: int = 0

    #epoch
    epochs: int = 1000
    
    # logger
    wandb: bool = False
    log_dir:str = "../stor/logdir"
    project_name = "TEST"

    weight_path: str = "" # Resume (training) or Weight path (inference)

    ## Prediction
    output_dir: str="" # Prediction output dir
    inf_batch_size: int = 100000 # the number of points
    inf_worker: int = 2