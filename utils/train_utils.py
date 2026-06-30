
import random
import numpy as np
import torch
from torch import nn

from utils.config_util import update_config, get_data_specification

from model.dgcnn import DGCNN
from model.gmmclassifier import GMMClassifier
from model.psgmmpp import (PSGMMPP, GMMDecoder)



def _load_weights(weight_path, map_location=None):
    model_weights = torch.load(weight_path, map_location=map_location)
    return model_weights

def init_config(train_cfg, **kwargs):
    update_config(train_cfg, **kwargs)

    data_spec = get_data_specification(train_cfg.task)
    update_config(train_cfg, **data_spec)

def _set_rng_seed(random_seed):
    torch.manual_seed(random_seed)
    torch.cuda.manual_seed(random_seed)
    torch.cuda.manual_seed_all(random_seed) 
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    np.random.seed(random_seed)
    random.seed(random_seed)

def weights_init(m):
    classname = m.__class__.__name__
    if isinstance(m, nn.Linear):
        nn.init.xavier_normal_(m.weight, gain=np.sqrt(2.0))
    elif classname.find('Conv') != -1:
        nn.init.xavier_normal_(m.weight, gain=np.sqrt(2.0))
    elif classname.find('Linear') != -1:
        nn.init.xavier_normal_(m.weight, gain=np.sqrt(2.0))
    elif classname.find('Embe') != -1:
        nn.init.normal_(m.weight, mean=0, std=1)


def _init_model(args):
    if args.dim_embed > 0:
        inc = 3 + args.dim_embed
    else:
        inc = 3 + len(args.cloud_name)
    encoder = DGCNN(args, inc=inc)

    decoder = GMMDecoder(args.dim_z, args.num_class, args.n_gmm)
    classifier = GMMClassifier(args.num_class, classwise_phi=True)
    model = PSGMMPP(encoder, decoder)

    if args.weight_path:
        model.load_state_dict(_load_weights(args.weight_path, map_location='cpu'))

    if len(args.gpu) > 1:
        model = torch.nn.DataParallel(model)
        classifier = torch.nn.DataParallel(classifier)

    model = model.cuda()
    classifier = classifier.cuda()

    return model, classifier
