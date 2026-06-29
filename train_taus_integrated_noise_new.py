import os, os.path as osp
from time import strftime
import tqdm
import argparse
import numpy as np
import torch
from torch_geometric.data import DataLoader
import torch.nn.functional as F
from torch_cmspepr.gravnet_model import GravnetModelWithNoiseFilter
import torch_cmspepr.objectcondensation as oc
from datasets import tau_dataset_2025
from lrscheduler import CyclicLRWithRestarts
import torch.profiler
##added tensorboard to supervise loss
from torch.utils.tensorboard import SummaryWriter
##
##added matplotlib for plotting memory usage
import matplotlib.pyplot as plt
from fastgraphcompute.object_condensation import ObjectCondensation

##
reserved_mem=[]
allocated_mem=[]
#these two mem lists are for epochs
epochs = []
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
    dataset = tau_dataset_2025()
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

    gravNum=4
    denseNum=4
    model = GravnetModelWithNoiseFilter(
        input_dim=9, output_dim=6, k=50, signal_threshold=.05, n_gravnet_blocks=gravNum, n_postgn_dense_blocks=denseNum, use_checkpoint=True , max_passed_hits_per_event=12000
        ).to(device)
    
    use_amp = (device.type == "cuda")
    amp_dtype = torch.bfloat16
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    epoch_size = len(train_loader.dataset)
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-5, weight_decay=1e-4)
    scheduler = CyclicLRWithRestarts(optimizer, batch_size, epoch_size, restart_period=400, t_mult=1.1, policy="cosine")

##added for tensorboard
    logs_dir = strftime('logs_gravnet_%b%d_%H%M') if args.ckptdir is None else os.path.join(args.ckptdir, "logs")
    # logs_dir = strftime('logs_gravnet_%b%d_%H%M,'+str(n_epochs)+','+str(batch_size)+','+str(n_noise_filter_epochs)+','+str(n_only_clustering_epochs)+','+str(lr626)+','+str(weightDecay626)+','+str(restart626)+','+str(gravNum)+','+str(denseNum)) if args.ckptdir is None else os.path.join(args.ckptdir, "logs")

    os.makedirs(logs_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=logs_dir)
##added for tensorboard

    n_noise_filter_epochs = 5
    n_only_clustering_epochs = 10
    loss_offset = 1. # To prevent a negative loss from ever occuring

    oc_new = ObjectCondensation(q_min=1.0, s_B=0.1).to(device)

    def build_row_splits(batch_idx: torch.Tensor) -> torch.Tensor:
        # batch_idx must be contiguous 0..B-1
        if batch_idx.numel() == 0:
            return torch.tensor([0], device=batch_idx.device, dtype=torch.long)
        n_events = int(batch_idx.max().item()) + 1
        counts = torch.bincount(batch_idx, minlength=n_events)
        return torch.cat(
            [torch.zeros(1, device=batch_idx.device, dtype=torch.long), counts.cumsum(0)],
            dim=0,
        )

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
            # Added by Claude: Handle case where all signal hits are filtered out
            L_noise_filter = only_noise_loss(out_noise_filter, data)
            if return_components:
                return {'L_V': torch.tensor(0.0, device=device), 
                        'L_beta': torch.tensor(0.0, device=device),
                        'L_noise_filter': L_noise_filter}
            else:
                return L_noise_filter + loss_offset
        
        # Added by Claude: Filter out objects that have no signal hits
        unique_batches = torch.unique(batch)
        objects_to_keep = []
        for obj_idx in unique_batches:
            obj_mask = batch == obj_idx
            obj_labels = y[obj_mask]
            has_signal = torch.any(obj_labels > 0)
            if has_signal:
                objects_to_keep.append(obj_idx)
        
        if len(objects_to_keep) == 0:
            # Added by Claude: All objects have no signal hits, return only noise filter loss
            L_noise_filter = only_noise_loss(out_noise_filter, data)
            if return_components:
                return {'L_V': torch.tensor(0.0, device=device), 
                        'L_beta': torch.tensor(0.0, device=device),
                        'L_noise_filter': L_noise_filter}
            else:
                return L_noise_filter + loss_offset
        
        # Added by Claude: Create mask for hits belonging to objects with signal hits
        keep_mask = torch.zeros_like(batch, dtype=torch.bool)
        for obj_idx in objects_to_keep:
            keep_mask |= (batch == obj_idx)
        
        # Added by Claude: Filter the data to only include hits from objects with signal hits
        pred_betas_filtered = pred_betas[keep_mask]
        pred_cluster_space_coords_filtered = pred_cluster_space_coords[keep_mask]
        y_filtered = y[keep_mask]
        batch_filtered = batch[keep_mask]
        
        # Added by Claude: Reincrementalize the batch indices to be contiguous
        unique_filtered_batches = torch.unique(batch_filtered)
        batch_mapping = {old_idx.item(): new_idx for new_idx, old_idx in enumerate(unique_filtered_batches)}
        batch_filtered_reindexed = torch.zeros_like(batch_filtered)
        for old_idx, new_idx in batch_mapping.items():
            batch_filtered_reindexed[batch_filtered == old_idx] = new_idx

        asso_idx = torch.where(y_filtered == 0, torch.full_like(y_filtered, -1), y_filtered - 1).view(-1, 1)
        #asso_idx = (y_filtered - 1).view(-1, 1) #this also work I guess
        beta_in = pred_betas_filtered.view(-1, 1)
        row_splits = build_row_splits(batch_filtered_reindexed)
        
        # oc_loss = oc.calc_LV_Lbeta(
        #     pred_betas_filtered,
        #     pred_cluster_space_coords_filtered,
        #     y_filtered,
        #     batch_filtered_reindexed,
        #     return_components=return_components,
        #     beta_term_option='short-range-potential',
        #     )
        L_att, L_rep, L_b, _, _ = oc_new(beta_in, pred_cluster_space_coords_filtered, asso_idx, row_splits)
        L_V = L_att + L_rep  
        L_noise_filter = only_noise_loss(out_noise_filter, data)
        
        if return_components:
            return {
                "L_V": L_V,
                "L_V_attractive": L_att,
                "L_V_repulsive": L_rep,
                "L_beta": L_b,
                "L_beta_noise": torch.tensor(0.0, device=device),  # optional placeholder
                "L_beta_sig": L_b,  # optional placeholder
                "L_noise_filter": L_noise_filter,
            }
            # oc_loss['L_noise_filter'] = L_noise_filter
            # return oc_loss
        else:
            # LV, Lbeta = oc_loss
            if i_epoch <= n_only_clustering_epochs:
                return L_noise_filter + L_V + loss_offset
            else:
                return L_noise_filter + L_V + L_b + loss_offset

    def train(epoch):
        print('Training epoch', epoch)
        if epoch <= n_noise_filter_epochs:
            print(f'(only using L_V; L_beta is ignored until epoch {n_only_clustering_epochs+1})')
        model.train()
        scheduler.step()

        #try alternative memory tracking way since profiler is huge
        record_epoch1=2
        record_epoch2=200
        track_mem=(epoch==record_epoch1) or (epoch==record_epoch2)
        if track_mem:
            torch.cuda.reset_peak_memory_stats(device)

        try:
            pbar = tqdm.tqdm(train_loader, total=len(train_loader))
            pbar.set_postfix({'loss': '?'})
#added for tensorboard
            total_loss = 0.
            num_batches = len(train_loader)
##added for tensorboard
            for i, data in enumerate(pbar):
                # if i >= 100:
                #     break

                data = data.to(device)
                # optimizer.zero_grad()
                # result = model(data.x, data.batch)
                # loss = loss_fn(result, data, i_epoch=epoch)
                #try to implement torch.cuda.amp (start)
                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    result = model(data.x, data.batch)
                    loss = loss_fn(result, data, i_epoch=epoch)
                #try to implement torch.cuda.amp (end)
#added for tensorboard
                total_loss += float(loss)
                writer.add_scalar('Loss/train_batch', float(loss), epoch * len(train_loader) + i) # Log loss per batch to tensorboard
#added for tensorboard
                # loss.backward()
                # optimizer.step()
                #try to implement torch.cuda.amp (start)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()
                #try to implement torch.cuda.amp (end)
                scheduler.batch_step()
                pbar.set_postfix({'loss': float(loss)})

                #memory logging
                if epoch==record_epoch1:
                    torch.cuda.synchronize(device)
                    allocated = torch.cuda.memory_allocated(device) / 1024**2
                    reserved = torch.cuda.memory_reserved(device) / 1024**2

                    writer.add_scalar(f'GPU/allocated_MB_epoch{record_epoch1}', allocated, i)
                    writer.add_scalar(f'GPU/reserved_MB_epoch{record_epoch1}', reserved, i)

                if epoch==record_epoch2:
                    torch.cuda.synchronize(device)
                    allocated = torch.cuda.memory_allocated(device) / 1024**2
                    reserved = torch.cuda.memory_reserved(device) / 1024**2

                    writer.add_scalar(f'GPU/allocated_MB_epoch{record_epoch2}', allocated, i)
                    writer.add_scalar(f'GPU/reserved_MB_epoch{record_epoch2}', reserved, i)

                #profiler step per batch

                # if profiler is not None and epoch==200:
                #     profiler.step()

            #profiler step per epoch to check memory usage across epochs
            #no profiler is not designed to check memory usage per epoch, this doesnt work
            # if profiler is not None:
            #     profiler.step()
#added for tensorboard
            avg_loss = total_loss / num_batches
            writer.add_scalar('Loss/train', avg_loss, epoch)
#added for tensorboard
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
        sig_kept = 0
        sig_tot = 0
        bkg_kept = 0
        bkg_tot = 0
        with torch.no_grad():
            model.eval()
            for data in tqdm.tqdm(test_loader, total=len(test_loader)):
                data = data.to(device)
                # result = model(data.x, data.batch)
                # update(loss_fn(result, data, return_components=True))
                #try to implement torch.cuda.amp (start)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    result = model(data.x, data.batch)
                    components = loss_fn(result, data, return_components=True)
                update(components)
                #try to implement torch.cuda.amp (end)

                #try to see how many signal and noise hits are filtered out by the new noise filter (start)
                bool_pass_noise_filter = result[1].bool()
                sig_mask=(data.y!=0)
                bkg_mask=~sig_mask
                sig_kept += int((bool_pass_noise_filter & sig_mask).sum().item())
                sig_tot  += int(sig_mask.sum().item())
                bkg_kept += int((bool_pass_noise_filter & bkg_mask).sum().item())
                bkg_tot  += int(bkg_mask.sum().item())
                #try to see how many signal and noise hits are filtered out by the new noise filter (end)

                pass_noise_filter = result[1]
                conf_mat[0,0] += (pass_noise_filter[data.y == 0] == 0).sum()
                conf_mat[1,1] += (pass_noise_filter[data.y == 1] == 1).sum()
                conf_mat[0,1] += (pass_noise_filter[data.y == 0] == 1).sum()
                conf_mat[1,0] += (pass_noise_filter[data.y == 1] == 0).sum()

        #try to see how many signal and noise hits are filtered out by the new noise filter (start)
        signal_survived=sig_kept/sig_tot
        background_survived=bkg_kept/bkg_tot
        print(f"Filter metrics epoch {epoch}: signal_survived={signal_survived:.4f}, "
            f"background_survived={background_survived:.4f}")

        writer.add_scalar("Filter/signal_survived", signal_survived, epoch)
        writer.add_scalar("Filter/background_survived", background_survived, epoch)
        #try to see how many signal and noise hits are filtered out by the new noise filter (end)

        # Divide by number of entries
        for key in loss_components:
           loss_components[key] /= N_test
        # Compute total loss and do printout
        print(f'test losses epoch {epoch}:')
        print(oc.formatted_loss_components_string(loss_components))
        test_loss = loss_offset + loss_components['L_V'] + loss_components['L_noise_filter']
        if epoch > n_only_clustering_epochs:
            test_loss += loss_components['L_beta']
        writer.add_scalar('Loss/test', test_loss, epoch)  #added for tensorboard
        writer.add_scalar('Loss/test_L_V', loss_components['L_V'], epoch)
        writer.add_scalar('Loss/test_L_beta', loss_components['L_beta'], epoch)
        writer.add_scalar('Loss/test_L_noise_filter', loss_components['L_noise_filter'], epoch)
        current_lr = optimizer.param_groups[0]['lr']
        writer.add_scalar("LearningRate", current_lr, epoch)
        print(f'Returning {test_loss}')
        print('Noise filter confusion matrix:')
        print(conf_mat / np.expand_dims(conf_mat.sum(axis=1), axis=1))
        return test_loss
    ckpt_dir = strftime('ckpts_gravnet_%b%d_%H%M') if args.ckptdir is None else args.ckptdir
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
            # only_noise_optimizer.zero_grad()
            # result = model.noise_filter(data.x)
            # loss = only_noise_loss(result, data)
            # loss.backward()
            # only_noise_optimizer.step()
            #try to implement torch.cuda.amp (start)
            only_noise_optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                result = model.noise_filter(data.x)
                loss = only_noise_loss(result, data)

            scaler.scale(loss).backward()
            scaler.step(only_noise_optimizer)
            scaler.update()
            #try to implement torch.cuda.amp (end)
            pbar.set_postfix({'loss': float(loss)})
    def test_only_noise_filter(epoch):
        n_batches = len(test_loader)
        avg_loss = 0.
        conf_mat = np.zeros((2,2))
        with torch.no_grad():
            model.eval()
            for data in tqdm.tqdm(test_loader, total=len(test_loader)):
                data = data.to(device)
                # result = model.noise_filter(data.x)
                # loss_value = only_noise_loss(result, data)
                #try to implement torch.cuda.amp (start)
                with torch.amp.autocast("cuda", dtype=amp_dtype, enabled=use_amp):
                    result = model.noise_filter(data.x)
                    loss_value = only_noise_loss(result, data)
                #try to implement torch.cuda.amp (end)
                avg_loss += loss_value
                pred = result.argmax(dim=1)
                conf_mat[0,0] += (pred[data.y == 0] == 0).sum()
                conf_mat[1,1] += (pred[data.y == 1] == 1).sum()
                conf_mat[0,1] += (pred[data.y == 0] == 1).sum()
                conf_mat[1,0] += (pred[data.y == 1] == 0).sum()
        avg_loss /= n_batches
        print(f'avg test loss: {avg_loss}; conf mat:')
        print(conf_mat)
        print(conf_mat / np.expand_dims(conf_mat.sum(axis=1), axis=1))
        return avg_loss
    print(f'TRAINING ONLY THE NOISE FILTER FIRST FOR {n_noise_filter_epochs} EPOCHS')
    for i_epoch in range(n_noise_filter_epochs):
        train_only_noise_filter(i_epoch)
        test_only_noise_filter(i_epoch)
    print(f'NOW STARTING FULL TRAINING')
    min_loss = 1e9
    #use profiler to monitor the memory usage
    # with torch.profiler.profile(
    #     activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
    #     schedule=torch.profiler.schedule(wait=1, warmup=1, active=350),
    #     on_trace_ready=torch.profiler.tensorboard_trace_handler(logs_dir),  
    #     record_shapes=False,
    #     profile_memory=True,
    #     with_stack=False
    # ) as profiler:
    for i_epoch in range(n_epochs):
        train(i_epoch)
        #check memory usage after each epoch
        torch.cuda.synchronize()
        print(f"Epoch {i_epoch}: "
                f"allocated={torch.cuda.memory_allocated()/1e6:.1f} MB, "
                f"reserved={torch.cuda.memory_reserved()/1e6:.1f} MB")
        #check memory usage after each epoch
        reserved_mem.append(torch.cuda.memory_reserved()/1e6)
        allocated_mem.append(torch.cuda.memory_allocated()/1e6)
        epochs.append(i_epoch)
        plt.figure()
        plt.plot(epochs, reserved_mem, marker='o', label='Reserved Memory')
        plt.plot(epochs, allocated_mem, marker='s', label='Allocated Memory')
        plt.xlabel('Epoch')
        plt.ylabel('Memory (MB)')
        plt.title('GPU Reserved and Allocated Memory Over Epochs')
        plt.grid(True)
        plt.legend()
        plt.savefig(os.path.join(logs_dir, 'memory_epoch.png'))
        plt.close()
        write_checkpoint(i_epoch)
        test_loss = test(i_epoch)
        if test_loss < min_loss:
            min_loss = test_loss
            write_checkpoint(i_epoch, best=True)
            # profiler.step()
    # print(profiler.key_averages().table(sort_by="cuda_time_total", row_limit=10))

    # Close the TensorBoard writer
    writer.close() #added for tensorboard
if __name__ == '__main__':
    main()
