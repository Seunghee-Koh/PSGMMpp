
from data.dataset import (PointCloudDataset, PointCloudInferDataset, PointEvaluateDataset)
from utils.logger import _log_wandb
from monai.metrics import compute_hausdorff_distance

import torch
from torch import nn
import os
import pandas as pd
from tqdm import tqdm
import numpy as np
import torchvision

from utils.loss import em_loss

from utils.metrics import (voxelwise_measure,
                            record_rows,
                            )

from utils.train_utils import _init_model

from utils.logger import logger
from monai.transforms import (
    AsDiscrete,
    Compose,
    KeepLargestConnectedComponent,
    Lambda,
    ToTensor,
)
from time import time
import data.transforms as tr

from monai.losses.dice import DiceLoss

from utils.utils import make_pc_to_volume

import copy
import json

from torch.cuda.amp import GradScaler

class MyTrainer:
    def __init__(self, args, multi_iter=True):
        self.args = args
        self.model, self.classifier = _init_model(args)
        self.scaler = GradScaler()

        ds_train = PointCloudDataset(args.data_dir, args.cls_name, 
                                          args.cloud_name, 'train', num_samples=args.num_samples,
                                          classwise_sample=True,
                                          num_cloud_samples=args.num_cloud_samples,
                                          skel_dir = args.skel_dir,
                                          json_file_name=args.json_name,
                                          transform = self._get_transform(),
                                          fps_mu = self.args.fps_mu,

                                          )
        self.dl_train = ds_train.get_dataloader(ds_train, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, collate_fn=self.sample_input_cloud)

        with open(os.path.join(args.data_dir,f"{args.json_name}.json"), 'r') as f:
            file_names = json.load(f)['valid']

        if len(file_names)>0:
            ds_val = PointCloudInferDataset(args.data_dir, args.cls_name, 
                                          args.cloud_name, 'valid', num_samples=-1,
                                          json_file_name=args.json_name,
                                          skel_dir = args.skel_dir,
                                          num_cloud_samples=args.num_cloud_samples,
                                          transform = self._get_pred_transform(),
                                          fps_mu = self.args.fps_mu,
        )

            self.dl_val = ds_val.get_dataloader(ds_val, batch_size=1, shuffle=False, num_workers=2, multi_iter=multi_iter)
        else:
            self.dl_val = None


        ds_test = PointCloudInferDataset(args.data_dir, args.cls_name, 
                                          args.cloud_name, 'test', num_samples=-1,
                                          json_file_name=args.json_name,
                                          skel_dir = args.skel_dir,
                                          num_cloud_samples=args.num_cloud_samples,
                                          transform = self._get_pred_transform(),
                                          fps_mu = self.args.fps_mu,
        )

        self.dl_test = ds_test.get_dataloader(ds_test, batch_size=1, shuffle=False, num_workers=2, multi_iter=multi_iter)


        self.optim = torch.optim.AdamW(**{'params': self.model.parameters(),
                                        'lr': args.max_lr,
                                        #'betas': (0.9, 0.95),
                                        'betas': (0.9, 0.999),
                                        'weight_decay': 0.0001})


        scheduler_warmup = torch.optim.lr_scheduler.LinearLR(
            self.optim,
            start_factor=1e-3,  
            end_factor=1.0,     
            total_iters=self.args.warmup,
        )

        scheduler_cosine = torch.optim.lr_scheduler.CosineAnnealingLR(
            self.optim,
            self.args.epochs-self.args.warmup,
            self.args.min_lr
        )

        self.scheduler = torch.optim.lr_scheduler.SequentialLR(
            self.optim,
            schedulers=[scheduler_warmup, scheduler_cosine],
            milestones=[self.args.warmup],
        )


    def _get_transform(self, keys=None):
        if keys is None:
            keys = [*self.args.cls_name, *self.args.cloud_name, 'target']
        
        transform = [
            tr.RandomRotation(rotation_range=(-5, 5), keys=keys),
            tr.AxisScaling(scaling_range=(0.95, 1.05), keys=keys),
            tr.Normalize(range=(-0.5, 0.5), keys=keys)
        ]
        transform.append(tr.EncodeModality(list(self.args.cloud_name), out_key="input"))
        if self.args.fps_mu:
            transform.append(tr.ConcatBifurcation("mu_loc",
                                                  self.args.cloud_name,
                                                  out_key="mu_idx"))
        transform = torchvision.transforms.Compose(transform)
        return transform

    def _get_pred_transform(self):
        transform = []
        if self.args.fps_mu :
            transform.append(tr.ConcatBifurcation("mu_loc",
                                                  self.args.cloud_name,
                                                  out_key="mu_idx"))
        transform.append(tr.EncodeModality(list(self.args.cloud_name), out_key="input"))
        return torchvision.transforms.Compose(transform)


    def sample_input_cloud(self, batch):
        keys = ['input'] + list(self.args.cls_name) + list(self.args.cloud_name) 
        assert(self.args.batch_size == 1)
        for k in keys:
            if k not in batch[0].keys():
                continue
            min_input = min([b[k].shape[0] for b in batch])
            for b in batch:
                input_idx = np.random.choice(len(b[k]), min_input, replace=False)
                b[k] = b[k][input_idx]
         
        return torch.utils.data.default_collate(batch)


    def train(self):
        args = self.args
        train_best = 1000.0 # Best loss
        pred_best = 0.0 # Best dice score
        res_test_best = None
        if self.dl_val is not None:
            dl_pred = self.dl_val
            print("validation set for epoch eval")
        else:
            dl_pred = self.dl_test
            print("test set for epoch evaluation")
        for epoch in range(args.epochs):
            torch.cuda.empty_cache()
            res_train = self.train_epoch(epoch)
            self.scheduler.step()
            torch.cuda.empty_cache()
            res_val = self.eval_epoch(epoch, dl_pred)

            if not((epoch + 1) % args.eval_freq) and (epoch > args.eval_min):
                torch.cuda.empty_cache()
                out_df = self.evaluate(dl_pred=dl_pred, structural=False)
                res_pred = out_df.groupby('tag')['dice'].mean().to_dict()

                if self.dl_val is not None:
                    out_df_test = self.evaluate(dl_pred=self.dl_test, structural=False)
                    res_test = out_df_test.groupby('tag')['dice'].mean().to_dict()
                else:
                    res_test = None

            else:
                res_pred = None
                res_test = None
            if (self.args.eval_freq > 0) and ((epoch + 1) % self.args.eval_freq == 0) and (epoch > args.eval_min):
                if res_pred['AVG'] > pred_best:
                        res_test_best = copy.deepcopy(res_test)
                res_test_best_tb = res_test_best
            else:
                res_test_best_tb = None
            if args.wandb:
                _log_wandb(epoch, res_train, results_val=res_val, results_pred=res_pred, results_test=res_test, res_test_best=res_test_best_tb)


            model = self.model
            log_dir = self.args.save_root
            avg_train_loss = sum(res_train.values())/len(res_train)
            if avg_train_loss < train_best:
                train_best = avg_train_loss
                print(f"Train best is updated: Epoch {epoch}, avg loss: {train_best:.4f}")
                torch.save(model.state_dict(), os.path.join(log_dir, f"model_train_best.pth"))
            if (self.args.eval_freq > 0) and ((epoch + 1) % self.args.eval_freq == 0) and (epoch > args.eval_min):
                if res_pred['AVG'] > pred_best:
                    pred_best = res_pred['AVG']
                    torch.save(model.state_dict(), os.path.join(log_dir, f"model_val_best.pth"))
                    print(f"Val best is updated: Epoch {epoch}, fg_dice {pred_best:.4f}")
                
            
    def save_model(self, epoch):
        path = os.path.join(self.args.save_root, 'model', f"model_{str(epoch).zfill(4)}.pth")
        torch.save(self.model.state_dict(), path)

    @logger
    def train_epoch(self, epoch):
        self.model.train()
        torch.cuda.empty_cache()
        res_train = None
        for i, data in enumerate(self.dl_train):
            gm, y_list, loss_dict = self.train_iter(data, epoch)
            if res_train is None:
                res_train = loss_dict
            else:
                res_train = {name: value + loss_dict[name] for name, value in res_train.items()}
        res_train = {name: value/len(self.dl_train) for name, value in res_train.items()}

        return res_train

    @torch.no_grad()
    def eval_epoch(self, epoch=None, dl_pred=None):
        self.model.eval()

        res_val = None
        for i, data in enumerate(dl_pred):
            _, _, loss_dict = self.eval_iter(data, epoch)
            if res_val is None:
                res_val = loss_dict
            else:
                res_val = {name: value + loss_dict[name] for name, value in res_val.items()}
        res_val = {name: value/len(dl_pred) for name, value in res_val.items()}

        return res_val



    def eval_iter(self, data, epoch=-1):
        start = time()

        encoder_inp = data['input'].to(torch.float32).cuda()
        target = data['target'].to(torch.float32)

        label = data['label_pc'].to(torch.long)

        cls_idx = torch.tensor(np.random.choice(target.shape[1],
                                   np.min([self.args.num_samples * self.args.num_class, target.shape[1]])))
        
        target = target[:, cls_idx]
        label = label[:, cls_idx].cuda()




        cls_phi_gt = data['cls_phi'].to(torch.float32).cuda()

        if self.args.cls_weighted_loss:

            cls_weight = 1/cls_phi_gt
            cls_weight = (cls_weight/(cls_weight.sum(dim=-1)) * self.args.num_class).mean(dim=0)
        else:
            cls_weight = None


        if (self.args.fps_mu):
            mu_idx = data['mu_idx'].squeeze(0)
        else:
            mu_idx = None

        gm = self.model(encoder_inp, mu_idx)


        if len(gm) == 3:
            mu, phi, eig = gm
        else:
            raise NotImplementedError()
        if self.args.inf_batch_size > 0:
            pred_list = []
            prob_mix_list = []
            tgt_ds = PointEvaluateDataset(None,
                                            target.squeeze(0), self.args.inf_batch_size)


            for x in tgt_ds:
                pred, probmix = self.classifier(x = x.unsqueeze(0).cuda(),
                                        mu = mu,
                                        phi = phi,
                                        eigen = eig,
                                        logprob=False,
                                        return_probmix=True
                                        )
                pred_list.append(pred)
                prob_mix_list.append(probmix)

            pred = torch.concatenate(pred_list, dim=1)

            probmix = torch.concatenate(prob_mix_list, dim=1)

            pred = pred[:, :target.shape[1]]
            prob_mix = probmix[:, :target.shape[1]]
        else:
            raise NotImplementedError()

        target = target.cuda()


        if (self.args.em_weight > 0):
            pi_gt, eig_gt = em_loss(prob_mix, phi, mu, target, label, self.args.num_class)

            eig_weight = pi_gt/pi_gt.sum(1).unsqueeze(1)
            eig_gt = (eig_weight.unsqueeze(3)*eig_gt).sum(dim=1).unsqueeze(1)

            em_loss_pi = (nn.L1Loss(reduction="none")(pi_gt, phi.softmax(-1)) * pi_gt).sum(-1).mean()
            em_loss_eig = (nn.L1Loss(reduction="none")(eig_gt, eig).mean(-1) * pi_gt).sum(-1).mean()
        else:
            em_loss_pi = torch.tensor([0]).cuda()
            em_loss_eig = torch.tensor([0]).cuda()


        if self.args.dsc_loss_weight == 0:
            dsc_loss = torch.tensor([0]).cuda()
        else:
            dsc_loss = DiceLoss(include_background=True, to_onehot_y=True, softmax=True, weight=cls_weight)(pred.permute(0,2,1), label.unsqueeze(1))


        with torch.no_grad():
            loss_dict = {
                            "Val_loss/DiceLoss": dsc_loss.item(),
                            "Val_loss/em_loss_phi": em_loss_pi.item(),
                            "Val_loss/em_loss_eig": em_loss_eig.item(),
                            }

        with torch.no_grad():
            pred_cls = pred.view(-1, self.args.num_class).argmax(dim=1)
            acc = (pred_cls == label.view(-1)).sum()/len(label.view(-1))
            loss_dict.update({"Val_loss/acc": acc.item()})
            for i, c_name in enumerate(self.args.cls_name):
                cls_acc = ((pred_cls == (i)) * (pred_cls == label.view(-1))).sum() / (label == (i)).sum()
                loss_dict.update({f"Val_acc/{c_name}": cls_acc.item()})
        y_list = [data[c_name] for c_name in self.args.cls_name] 

        return gm, y_list, loss_dict





    @torch.no_grad()
    def eval_a_sample(self, data):
        encoder_inp = data['input'].to(torch.float32).cuda()
        target = data['target'].to(torch.float32)


        if (self.args.fps_mu):
                mu_idx = data['mu_idx'].squeeze(0)
        else:
            mu_idx = None

        gm = self.model(encoder_inp, mu_idx)
        assert (len(gm) == 3)
        mu, phi, eigen = gm


        if self.args.inf_batch_size > 0:
            pred_list = []
            tgt_ds = PointEvaluateDataset(None,
                                            target.squeeze(0), self.args.inf_batch_size)


            for x in tgt_ds:
                pred = self.classifier(x = x.unsqueeze(0).cuda(),
                                        mu = mu,
                                        phi = phi,
                                        eigen = eigen,
                                        logprob=False
                                        )
                pred_list.append(pred)
            pred = torch.concatenate(pred_list, dim=1)
            pred = pred[:, :target.shape[1]]
        else:
            raise NotImplementedError()
        return pred

    @torch.no_grad()
    def evaluate(self, dl_pred, structural=True):
        columns = ['code', 'tag',
        'dice', 'sen', 'prc', 'fpr']
        if structural:
            columns.append('hd95')
        out_df = pd.DataFrame(columns=columns)

        discrete_label = Compose([
            AsDiscrete(to_onehot=self.args.num_class+1, dim=1),
            ToTensor(dtype=torch.bool),    
            ])
        discrete_pred = Compose([
            AsDiscrete(argmax=True, to_onehot=self.args.num_class+1, dim=1), 
            ToTensor(dtype=torch.bool),
            ])
        make_connected = Compose([
            Lambda(lambda x: x.permute(1,0,2,3,4)),
            KeepLargestConnectedComponent(is_onehot=True, connectivity=3, num_components=1),
            Lambda(lambda x: x.permute(1,0,2,3,4)),
            ])
        self.model.eval()


        cnt = 0
        for i, data in enumerate(tqdm(dl_pred)):
            fname = dl_pred.dataset.file_names[i].split('.')[0]

            pred = self.eval_a_sample(data)


            pred = discrete_pred(make_pc_to_volume(pred[0], data['target_unnorm'][0], data['label'].shape[1:]).unsqueeze(0)) 
            label = discrete_label(data['label'].unsqueeze(1).to(torch.long).cuda()) 


            metric_raw = voxelwise_measure(label, pred) 

            if structural:
                connected_label = make_connected(label) 
                connected_pred = make_connected(pred) 

                hd95 = compute_hausdorff_distance(connected_pred, connected_label,
                                        include_background=False,
                                        percentile=95)  # B * C_out
                
                metric_overall = torch.cat([metric_raw, hd95],
                                        dim=-1).cpu() # B * Cls * N_measure
            else:
                metric_overall = metric_raw.cpu() # B * Cls * N_measure
            cnt = record_rows(fname, metric_overall, out_df, cnt, cls_names=self.args.cls_name)

        return out_df

    def train_iter(self, data, epoch=-1):

        encoder_inp = data['input'].to(torch.float32).cuda()
        target = data['target'].to(torch.float32).cuda()

        label = data['label'].to(torch.long).cuda()
        cls_phi_gt = data['cls_phi'].to(torch.float32).cuda()


        if self.args.cls_weighted_loss:
            cls_weight = 1/cls_phi_gt
            cls_weight = (cls_weight/(cls_weight.sum(dim=-1)) * self.args.num_class).mean(dim=0) 
        else:
            cls_weight = None


        if self.args.fps_mu:
                mu_idx = data['mu_idx'].squeeze(0)
        else:
            mu_idx = None

        gm = self.model(encoder_inp, mu_idx)


        
        self.optim.zero_grad()

        mu, phi, eig = gm
        pred, prob_mix = self.classifier(x=target, mu=mu, phi=phi, eigen=eig, logprob=True, return_probmix=True)
        

        if (self.args.em_weight > 0) :
            pi_gt, eig_gt = em_loss(prob_mix, phi, mu, target, label, self.args.num_class)

            eig_weight = pi_gt/pi_gt.sum(1).unsqueeze(1)
            eig_gt = (eig_weight.unsqueeze(3)*eig_gt).sum(dim=1).unsqueeze(1)

            em_loss_pi = (nn.L1Loss(reduction="none")(pi_gt, phi.softmax(-1)) * pi_gt).sum(-1).mean()

            em_loss_eig = (nn.L1Loss(reduction="none")(eig_gt, eig).mean(-1) * pi_gt).sum(-1).mean()
        else:
            em_loss_pi = torch.tensor([0]).cuda()
            em_loss_eig = torch.tensor([0]).cuda()



        if self.args.dsc_loss_weight == 0:
            dsc_loss = torch.tensor([0]).cuda()
        else:
            dsc_loss = DiceLoss(include_background=True, to_onehot_y=True, softmax=True, weight=cls_weight)(pred.permute(0,2,1), label.unsqueeze(1))

        losses = self.args.dsc_loss_weight * dsc_loss + \
                self.args.em_weight * (em_loss_eig + em_loss_pi)

        losses.backward()
        self.optim.step()


        with torch.no_grad():
            loss_dict = {
                            "Train_loss/DiceLoss": dsc_loss.item(),
                            "Train_loss/em_loss_phi": em_loss_pi.item(),
                            "Train_loss/em_loss_eig": em_loss_eig.item(),
                            }

        with torch.no_grad():
            pred_cls = pred.view(-1, self.args.num_class).argmax(dim=1)
            acc = (pred_cls == label.view(-1)).sum()/len(label.view(-1))
            loss_dict.update({"Train_loss/acc": acc.item()})
            for i, c_name in enumerate(self.args.cls_name):
                cls_acc = ((pred_cls == (i)) * (pred_cls == label.view(-1))).sum() / (label == (i)).sum()
                loss_dict.update({f"Train_acc/{c_name}": cls_acc.item()})
        y_list = [data[c_name] for c_name in self.args.cls_name]

        return gm, y_list, loss_dict

    def pred_best(self):
        train_cfg = self.args
        log_dir = self.args.save_root
        assert(train_cfg.weight_path == "")
        train_cfg.weight_path = os.path.join(log_dir, "model_val_best.pth")
        print(f"Predict best model : {train_cfg.weight_path}")

        self.model, self.classifier = _init_model(train_cfg)

        torch.cuda.empty_cache()
        out_df = self.evaluate(dl_pred=self.dl_test)
        out_df.to_csv(os.path.join(log_dir, f'stats_pred_best.csv'))
        torch.cuda.empty_cache()
        avg_out = out_df.groupby('tag')[out_df.columns.difference(['code', 'tag'])].mean()
        avg_out.to_csv(os.path.join(log_dir, f'stats_avg_pred_best.csv'))
        train_cfg.weight_path = ""

        return out_df, avg_out

