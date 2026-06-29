import os, os.path as osp
from time import strftime
import tqdm
import argparse
import numpy as np
import matplotlib.pyplot as plt

import torch
from torch_geometric.data import DataLoader
import torch.nn.functional as F

from torch_cmspepr.gravnet_model import GravnetModelWithNoiseFilter
import torch_cmspepr.objectcondensation as oc

from datasets import tau_dataset
from lrscheduler import CyclicLRWithRestarts
from torch.optim.lr_scheduler import LinearLR, SequentialLR, OneCycleLR #try to do some warmup LR

from torch.utils.tensorboard import SummaryWriter

torch.manual_seed(1009)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('-d', '--dry', action='store_true', help='Turn off checkpoint saving and run limited number of events')
    parser.add_argument('-v', '--verbose', action='store_true', help='Print more output')
    parser.add_argument('--ckptdir', type=str)
    args = parser.parse_args()
    if args.verbose: oc.DEBUG = True

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print('Using device', device)

    n_epochs = 400
    batch_size = 4

    shuffle = True
    dataset = tau_dataset()
    if args.dry:
        keep = .005
        # keep = .2
        print(f'Keeping only {100.*keep:.1f}% of events for debugging')
        dataset, _ = dataset.split(keep)
    train_dataset, test_dataset = dataset.split(.8)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=shuffle)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=shuffle)
    #keep 10 events for debugging
    # test_loader.dataset.npzs = test_loader.dataset.npzs[:10]
    # train_loader.dataset.npzs = train_loader.dataset.npzs[:10]

    gravNum=8
    denseNum=4
    model = GravnetModelWithNoiseFilter(
        input_dim=9, output_dim=6, k=50, signal_threshold=.05, n_gravnet_blocks=gravNum, n_postgn_dense_blocks=denseNum
        ).to(device) #signal threshold was 0.05

    epoch_size = len(train_loader.dataset)
    lr626=2e-5  # Reduced from 2e-4 to be more conservative with clipping  
    weightDecay626=1e-4
    #1e-4
    restart626=400  
    warmup_epochs=-1 #warmup didnt work so I turned it off
    #the three variables I am requested to study on 6/26

    #try to do decouple weight decay
    decay=[]
    no_decay=[]
    checkLossGrad=False
    for name, param in model.named_parameters():
        # print(name)
        if not param.requires_grad:
            continue
        if name.endswith('bias'):
            no_decay.append(param)
        else:
            decay.append(param)
    #its not working...

    #try to treate backbone and head differently but it didnt work either
    backbone_names=['gravnet.batchnorm1','gravnet.input','gravnet.gravnet_blocks','gravnet.postgn_dense']
    head_names=['gravnet.output','noise_filter.network']
    backbone_params, head_params, other = [], [], []
    for name, param in model.named_parameters():
        if any(k in name for k in backbone_names):
            backbone_params.append(param)
        elif any(k in name for k in head_names):
            head_params.append(param)
        else:
            other.append(param)
    
    # optimizer = torch.optim.AdamW([
    #     {"params": backbone_params, "lr": 2e-5, "weight_decay": 3e-4},
    #     {"params": head_params,     "lr": 6e-5, "weight_decay": 1e-4},
    #     {"params": other,           "lr": 2e-5, "weight_decay": 3e-4},
    # ])#optimizer with different lr and weight decay for backbone and head (didnt work)

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr626, weight_decay=weightDecay626)#regular optimizer
    # optimizer = torch.optim.SGD(model.parameters(), lr=lr626, momentum=0.9, weight_decay=weightDecay626)
    # optimizer = torch.optim.AdamW(
    #     [{'params': decay, 'weight_decay': weightDecay626},
    #      {'params': no_decay, 'weight_decay': 0.}],
    #     lr=lr626
    # )#optimizer with decoupled weight decay (didnt work)
    originalScheduler=True
    if originalScheduler:
        scheduler = CyclicLRWithRestarts(optimizer, batch_size, epoch_size, restart_period=restart626, t_mult=1.1, policy="cosine")
    else:
        scheduler = OneCycleLR(optimizer, max_lr=4e-5, epochs=n_epochs, steps_per_epoch=len(train_loader))
    # *** SET UP WARMUP SCHEDULER (didnt work)
    warmup_scheduler = LinearLR(
        optimizer,
        start_factor=1e-3,  # start from zero lr
        end_factor=1.0,    # reach full lr
        total_iters=warmup_epochs
    )
 
    #im gonna scale some loss component (didnt work)
    w_V = 1.0
    w_beta = 1.0
    w_noise_filter = 1.0

    n_noise_filter_epochs = 5
    n_only_clustering_epochs = 10

    # n_head_only_epochs = n_only_clustering_epochs + 15
    # head_lr=4e-5
    # head_weight_decay=1e-4
    # optimizer_heads = torch.optim.AdamW(head_params, lr=head_lr, weight_decay=head_weight_decay)

    loss_offset = 1. # To prevent a negative loss from ever occuring, dont remove it because its cheating

    logs_dir = strftime('logs_gravnet_%b%d_%H%M,'+str(n_epochs)+','+str(batch_size)+','+str(n_noise_filter_epochs)+','+str(n_only_clustering_epochs)+','+str(lr626)+','+str(weightDecay626)+','+str(restart626)+','+str(gravNum)+','+str(denseNum)) if args.ckptdir is None else os.path.join(args.ckptdir, "logs")
    os.makedirs(logs_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=logs_dir)

    def only_noise_loss(result, data):
        return F.nll_loss(result, (data.y != 0).long())

    def loss_fn(out, data, i_epoch=None, return_components=False):
        out_noise_filter, pass_noise_filter, out_gravnet = out
        device = out_gravnet.device
        pred_betas = torch.sigmoid(out_gravnet[:,0])
        pred_cluster_space_coords = out_gravnet[:,1:]
        assert all(t.device == device for t in [
            pred_betas, pred_cluster_space_coords, data.y, data.batch,
            ])
        y = data.y.long()[pass_noise_filter]
        batch = data.batch[pass_noise_filter]
        y = oc.reincrementalize(y, batch)
        if torch.all(y == 0):
            print('Problem: All signal hits filtered out by noise filter')
            print(f'n passing noise filter: {pass_noise_filter.sum()} of {pass_noise_filter.size(0)}')
            print(f'n signal hits: {(data.y > 0).sum()}')
            raise Exception()
        oc_loss = oc.calc_LV_Lbeta(
            pred_betas,
            pred_cluster_space_coords,
            y,
            batch,
            return_components=return_components,
            beta_term_option='short-range-potential',
            )
        L_noise_filter = only_noise_loss(out_noise_filter, data)
        if return_components:
            oc_loss['L_noise_filter'] = L_noise_filter
            return oc_loss
        else:
            LV, Lbeta = oc_loss
            if i_epoch <= n_only_clustering_epochs:
                total_loss = w_noise_filter * L_noise_filter + w_V * LV + loss_offset
                #to check gradNorm of each loss component, I changed returned value from total loss to a dict
                return {'total': total_loss, 'L_noise_filter': L_noise_filter, 'L_V': LV}
            else:
                total_loss = w_noise_filter * L_noise_filter + w_V * LV + w_beta * Lbeta + loss_offset
                #to check gradNorm of each loss component, I changed returned value from total loss to a dict
                return {'total': total_loss, 'L_noise_filter': L_noise_filter, 'L_V': LV, 'L_beta': Lbeta}

    def train(epoch):
        print('Training epoch', epoch)
        if epoch <= n_noise_filter_epochs:
            print(f'(only using L_V; L_beta is ignored until epoch {n_only_clustering_epochs+1})')
        
        #start of new effort to do warmup
        if originalScheduler==False: #epoch<warmup_epochs:
            model.train()
            
            pbar = tqdm.tqdm(train_loader, total=len(train_loader))
            pbar.set_postfix({'loss': '?'})
            total_loss = 0.
            num_batches = len(train_loader)
            for i, data in enumerate(pbar):
                data = data.to(device)
                optimizer.zero_grad()
                result = model(data.x, data.batch)
                loss = loss_fn(result, data, i_epoch=epoch)['total']
                total_loss += float(loss)
                loss.backward()
                optimizer.step()
                scheduler.step()
                pbar.set_postfix({'loss': float(loss)})
                avg_loss = total_loss / num_batches
                writer.add_scalar('Loss/train', avg_loss, epoch)
        else:
            #end of new effort to do warmup
            model.train()
            # if epoch > n_head_only_epochs or epoch <= n_only_clustering_epochs:
            scheduler.step()
                #no scheduler for head-only epochs because I am lazy to think about a good one
            try:
                pbar = tqdm.tqdm(train_loader, total=len(train_loader))
                pbar.set_postfix({'loss': '?'})
                total_loss = 0.
                num_batches = len(train_loader)
                for i, data in enumerate(pbar):
                    data = data.to(device)
                    # if epoch > n_head_only_epochs or epoch <= n_only_clustering_epochs:
                    optimizer.zero_grad()
                    # else:
                    #     optimizer_heads.zero_grad()
                    result = model(data.x, data.batch)
                    #revised loss because new returned value is a dict
                    losses = loss_fn(result, data, i_epoch=epoch)
                    loss = losses['total']
                    L_V=losses['L_V']
                    L_noise_filter=losses['L_noise_filter']
                    L_beta=losses.get('L_beta')
                    total_loss += float(loss)
                    writer.add_scalar('Loss/train_batch', float(loss), epoch * len(train_loader) + i) # Log loss per batch to tensorboard
                    # loss.backward()
                    #check grad
                    def grad_norm(params):
                        norm_total = 0.
                        for p in params:
                            if p.grad is not None:
                                param_norm = p.grad.data.norm(2)
                                norm_total += param_norm.item() ** 2
                        norm_total = norm_total ** (1. / 2)
                        return norm_total
                    total_norm = 0.
                    global_step = epoch * num_batches + i
                    if checkLossGrad and (i%100 == 0):
                        #L_V
                        optimizer.zero_grad()
                        # optimizer_heads.zero_grad() if n_only_clustering_epochs < epoch <= n_head_only_epochs else optimizer.zero_grad()
                        (w_V * L_V).backward(retain_graph=True)
                        gn_LV= grad_norm(model.parameters())
                        writer.add_scalar('Gradient/norm_L_V', gn_LV, global_step)

                        #L_beta
                        if L_beta is not None:
                            optimizer.zero_grad()
                            # optimizer_heads.zero_grad() if n_only_clustering_epochs < epoch <= n_head_only_epochs else optimizer.zero_grad()
                            (w_beta * L_beta).backward(retain_graph=True)
                            gn_LB= grad_norm(model.parameters())
                            writer.add_scalar('Gradient/norm_L_beta', gn_LB, global_step)

                        #L_noise_filter
                        optimizer.zero_grad()
                        # optimizer_heads.zero_grad() if n_only_clustering_epochs < epoch <= n_head_only_epochs else optimizer.zero_grad()
                        (w_noise_filter * L_noise_filter).backward(retain_graph=True)
                        gn_LNF= grad_norm(model.parameters())
                        writer.add_scalar('Gradient/norm_L_noise_filter', gn_LNF, global_step)

                        #clear grads and do real backward
                        optimizer.zero_grad()
                        # optimizer_heads.zero_grad() if n_only_clustering_epochs < epoch <= n_head_only_epochs else optimizer.zero_grad()
                        loss.backward()
                    else:
                        loss.backward()

                    # Calculate pre-clipping gradient norm
                    total_norm = 0.
                    for p in model.parameters():
                        if p.grad is not None:
                            param_norm = p.grad.data.norm(2)
                            total_norm += param_norm.item() ** 2
                    total_norm = total_norm ** (1. / 2)

                    # Apply gradient clipping and get the actual norm used
                    # clipped_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=50.0)
                    
                    # Log both pre- and post-clipping norms
                    writer.add_scalar('Gradient/total_norm', total_norm, global_step)
                    # writer.add_scalar('Gradient/total_norm_post_clip', clipped_norm, global_step)
                    
                    # Log if clipping occurred
                    # clipping_occurred = total_norm_pre > 50.0
                    # writer.add_scalar('Gradient/clipping_occurred', float(clipping_occurred), global_step)
                    # if epoch > n_head_only_epochs or epoch <= n_only_clustering_epochs:
                    optimizer.step()
                    scheduler.batch_step()
                    # else:
                    #     optimizer_heads.step()
                    pbar.set_postfix({'loss': float(loss)})
                    # if i == 2: raise Exception
                avg_loss = total_loss / num_batches
                writer.add_scalar('Loss/train', avg_loss, epoch)
            except Exception:
                print('Exception encountered:', data, ', npzs:')
                print('  ' + '\n  '.join([train_dataset.npzs[int(i)] for i in data.inpz]))
                raise

    def test(epoch):
        N_test = len(test_loader)
        loss_components = {}
        def update(components):
            for key, value in components.items():
                if not key in loss_components: loss_components[key] = 0.
                loss_components[key] += value
        conf_mat = np.zeros((2,2))
        with torch.no_grad():
            model.eval()
            for data in tqdm.tqdm(test_loader, total=len(test_loader)):
                data = data.to(device)
                result = model(data.x, data.batch)
                update(loss_fn(result, data, return_components=True))
                pass_noise_filter = result[1]
                conf_mat[0,0] += (pass_noise_filter[data.y == 0] == 0).sum()  # true noise predicted as noise
                conf_mat[1,1] += (pass_noise_filter[data.y != 0] == 1).sum()  # true signal predicted as signal  
                conf_mat[0,1] += (pass_noise_filter[data.y == 0] == 1).sum()  # true noise predicted as signal
                conf_mat[1,0] += (pass_noise_filter[data.y != 0] == 0).sum()  # true signal predicted as noise
        # Divide by number of entries
        for key in loss_components:
            loss_components[key] /= N_test
        # Compute total loss and do printout
        print(f'test losses epoch {epoch}:')
        print(oc.formatted_loss_components_string(loss_components))
        test_loss = loss_offset + loss_components['L_V'] + loss_components['L_noise_filter']
        if epoch > n_only_clustering_epochs:
            test_loss += loss_components['L_beta']
        writer.add_scalar('Loss/test', test_loss, epoch)
        writer.add_scalar('Loss/test_L_V', loss_components['L_V'], epoch)
        writer.add_scalar('Loss/test_L_beta', loss_components['L_beta'], epoch)
        writer.add_scalar('Loss/test_L_noise_filter', loss_components['L_noise_filter'], epoch)
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar("LearningRate", current_lr, epoch)
        print(f'Returning {test_loss}')
        print('Noise filter confusion matrix:')
        print(conf_mat / np.expand_dims(conf_mat.sum(axis=1), axis=1))
        return test_loss

    ckpt_dir = strftime('models/ckpts_gravnet_%b%d_%H%M') if args.ckptdir is None else args.ckptdir
    def write_checkpoint(checkpoint_number=None, best=False):
        ckpt = 'ckpt_best.pth.tar' if best else 'ckpt_{0}.pth.tar'.format(checkpoint_number)
        ckpt = osp.join(ckpt_dir, ckpt)
        if best: print('Saving epoch {0} as new best'.format(checkpoint_number))
        if not args.dry:
            os.makedirs(ckpt_dir, exist_ok=True)
            torch.save(dict(model=model.state_dict()), ckpt)



    only_noise_optimizer = torch.optim.AdamW(model.noise_filter.parameters(), lr=1e-3, weight_decay=1e-4)

    def train_only_noise_filter(epoch):
        print('Training epoch', epoch)
        model.train()
        pbar = tqdm.tqdm(train_loader, total=len(train_loader))
        pbar.set_postfix({'loss': '?'})
        for i, data in enumerate(pbar):
            data = data.to(device)
            only_noise_optimizer.zero_grad()
            result = model.noise_filter(data.x)
            loss = only_noise_loss(result, data)
            loss.backward()
            only_noise_optimizer.step()
            pbar.set_postfix({'loss': float(loss)})

    def test_only_noise_filter(epoch):
        n_batches = len(test_loader)
        avg_loss = 0.
        conf_mat = np.zeros((2,2))
        with torch.no_grad():
            model.eval()
            for data in tqdm.tqdm(test_loader, total=len(test_loader)):
                data = data.to(device)
                result = model.noise_filter(data.x)
                loss_value = only_noise_loss(result, data)
                avg_loss += loss_value
                pred = result.argmax(dim=1)
                conf_mat[0,0] += (pred[data.y == 0] == 0).sum() #true noise predicted as noise
                conf_mat[1,1] += (pred[data.y != 0] == 1).sum() #true signal predicted as signal
                conf_mat[0,1] += (pred[data.y == 0] == 1).sum() #true noise predicted as signal
                conf_mat[1,0] += (pred[data.y != 0] == 0).sum() #true signal predicted as noise
        avg_loss /= n_batches
        print(f'avg test loss: {avg_loss}; conf mat:')
        print(conf_mat)
        print(conf_mat / np.expand_dims(conf_mat.sum(axis=1), axis=1))
        efficiency = conf_mat[0,0]/(conf_mat[0,0] + conf_mat[0,1]) #the fraction of noise hits that are correctly filtered as noise
        purity = conf_mat[0,1]/(conf_mat[0,1]+conf_mat[1,1]) #the ratio between the number of signal hits passing the noise filter and the number of hits passing the filter
        writer.add_scalar('avg_test_loss/only_noise_filter', avg_loss, epoch)
        writer.add_scalar('efficiency/only_noise_filter', efficiency, epoch)
        writer.add_scalar('purity/only_noise_filter', purity, epoch)
        return avg_loss

    print(f'TRAINING ONLY THE NOISE FILTER FIRST FOR {n_noise_filter_epochs} EPOCHS')
    for i_epoch in range(n_noise_filter_epochs):
        train_only_noise_filter(i_epoch)
        test_only_noise_filter(i_epoch)
        
    print(f'NOW STARTING FULL TRAINING')
    min_loss = 1e9
    # x=[]
    # y=[]
    #plot of loss vs. n_epochs
    for i_epoch in range(n_epochs):
        # if n_only_clustering_epochs < i_epoch <= n_head_only_epochs:
        #     for name, p in model.named_parameters():
        #         if any(p is bp for bp in backbone_params):
        #             p.requires_grad = False
        # elif i_epoch > n_head_only_epochs:
        #     for name, p in model.named_parameters():
        #         p.requires_grad = True
        train(i_epoch)
        write_checkpoint(i_epoch)
        test_loss = test(i_epoch)
        # print(f'type i_epoch:{type(i_epoch)}')
        # print(f'type test_loss:{type(test_loss)}')
        # x.append(i_epoch)
        # y.append(test_loss.item())
        # print(f'type x:{type(x)}')
        # print(f'type y:{type(y)}')
        if test_loss < min_loss:
            min_loss = test_loss
            write_checkpoint(i_epoch, best=True)

    # Close the TensorBoard writer
    writer.close()

    # plt.scatter(x,y,color="blue", marker='o')
    # plt.xlabel('number epochs')
    # plt.ylabel('loss')
    # plt.title(f'batch{batch_size},nfilter{n_noise_filter_epochs},ncluster{n_only_clustering_epochs},lr{lr626},decay{weightDecay626},restart{restart626}')
    # plt.grid(True)
    # plt.savefig(f'{n_epochs},{batch_size},{n_noise_filter_epochs},{n_only_clustering_epochs},{lr626},{weightDecay626},{restart626}.png')
    # plt.show()


if __name__ == '__main__':
    main()
