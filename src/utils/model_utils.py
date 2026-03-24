import torch
from src.utils.loss import CoxLoss, SurvRankingLoss, NLLSurvLoss
import numpy as np

def get_optimizer(args,model):
    opt = args.optimizer
    if opt == 'adam':
       lr = args.lr
       weight_decay = args.weight_decay
       optimizer = torch.optim.Adam(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
       return optimizer,lr
    elif opt == 'adamw':
       lr = args.lr
       weight_decay = args.weight_decay
       optimizer = torch.optim.AdamW(filter(lambda p: p.requires_grad, model.parameters()), lr=lr, weight_decay=weight_decay)
       return optimizer,lr
    
def build_loss_function(loss_name, **kwargs):
    if loss_name == 'cox':
        return CoxLoss(**kwargs)
    elif loss_name == 'surv_ranking':
        return SurvRankingLoss(**kwargs)
    elif loss_name == 'nll':
        return NLLSurvLoss(**kwargs)
    else:
        raise ValueError(f"Unknown loss function: {loss_name}")
    

def get_scheduler(args,optimizer):
    sch = args.scheduler
    if sch == 'step':
        step_size = args.Model.scheduler.step_config.step_size
        gamma = args.Model.scheduler.step_config.gamma
        scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=step_size, gamma=gamma)
        return scheduler
    elif sch == 'multi_step':
        milestones = args.Model.scheduler.multi_step_config.milestones
        gamma = args.Model.scheduler.multi_step_config.gamma
        scheduler = torch.optim.lr_scheduler.MultiStepLR(optimizer, milestones=milestones, gamma=gamma)
        return scheduler
    elif sch == 'exponential':
        gamma = args.Model.scheduler.exponential_config.gamma
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=gamma)
        return scheduler
    elif sch == 'cosine':
        T_max = args.T_max
        eta_min = args.eta_min
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=T_max, eta_min=eta_min)
        return scheduler
    elif sch == 'none':
        return None


class EarlyStopping:
    """Early stops the training if validation loss doesn't improve after a given patience."""
    def __init__(self, warmup=5, patience=15, stop_epoch=20, verbose=False, metric='auc'):
        """
        Args:
            patience (int): How long to wait after last time validation loss improved.
                            Default: 20
            stop_epoch (int): Earliest epoch possible for stopping
            verbose (bool): If True, prints a message for each validation loss improvement. 
                            Default: False
        """
        self.warmup = warmup
        self.patience = patience
        self.stop_epoch = stop_epoch
        self.verbose = verbose
        self.counter = 0
        self.best_score = None
        self.early_stop = False
        self.auc_max = np.inf
        self.metric = metric

    def __call__(self, epoch, auc, model, ckpt_name = 'checkpoint.pt'):

        if self.metric == 'c_index' or self.metric == 'auc':
            score = auc

            if self.best_score is None:
                self.best_score = score
                self.save_checkpoint(auc, model, ckpt_name)
            elif score <= self.best_score:
                self.counter += 1
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
                if self.counter >= self.patience and epoch > self.stop_epoch:
                    self.early_stop = True
            else:
                self.best_score = score
                self.save_checkpoint(auc, model, ckpt_name)
                self.counter = 0
        elif self.metric == 'loss':
            score = -auc

            if epoch < self.warmup:
                pass
            elif self.best_score is None:
                self.best_score = score
                self.save_checkpoint(auc, model, ckpt_name)
            elif score <= self.best_score:
                self.counter += 1
                print(f'EarlyStopping counter: {self.counter} out of {self.patience}')
                if self.counter >= self.patience and epoch > self.stop_epoch:
                    self.early_stop = True
            else:
                self.best_score = score
                self.save_checkpoint(auc, model, ckpt_name)
                self.counter = 0

    def save_checkpoint(self, auc, model, ckpt_name):
        '''Saves model when validation loss decrease.'''
        if self.verbose:
            if self.metric == 'c_index':
                print(f'c_index increased ({self.auc_max:.6f} --> {auc:.6f}).  Saving model ...')
            elif self.metric == 'loss':
                print(f'val_loss decreased ({self.auc_max:.6f} --> {auc:.6f}).  Saving model ...')

        torch.save(model.state_dict(), ckpt_name)
        self.auc_max = auc
