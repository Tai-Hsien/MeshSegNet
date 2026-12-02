'''
Trains iMeshSegNet. Settings: section "train" of configs/default.yaml.

Usage:
    python train.py [--config my.yaml] [train.epochs=50 ...]                       # single GPU
    torchrun --nproc_per_node=<num_gpus> train.py [--config my.yaml] [...]         # one process per GPU

Outputs (in work_dir = runs/<name>): latest.tar, best.tar, log.csv, config.yaml and the
TensorBoard curves. Running the same command again resumes from latest.tar.
'''
import os
import torch
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel
import torch.optim as optim
import torch.nn as nn
from torch.utils.tensorboard import SummaryWriter
from omegaconf import OmegaConf
import pandas as pd
from meshsegnet.data import Npz_Mesh_Dataset
from meshsegnet.imeshsegnet import iMeshSegNet
from meshsegnet.losses import Generalized_Dice_Loss, weighting_DSC, weighting_SEN, weighting_PPV
from meshsegnet import utils

METRICS = ('loss', 'DSC', 'SEN', 'PPV')

if __name__ == '__main__':

    cfg = utils.load_config('Train iMeshSegNet')
    args = cfg.train
    num_classes = cfg.model.num_classes

    distributed = 'LOCAL_RANK' in os.environ  # set by torchrun
    if distributed:
        dist.init_process_group()
        if torch.cuda.is_available():
            torch.cuda.set_device(int(os.environ['LOCAL_RANK']))
    elif torch.cuda.is_available():
        torch.cuda.set_device(utils.get_avail_gpu())
    is_main = not distributed or dist.get_rank() == 0  # only this process logs, validates and saves

    if is_main:
        os.makedirs(cfg.work_dir, exist_ok=True)
        OmegaConf.save(cfg, os.path.join(cfg.work_dir, 'config.yaml'), resolve=True)
        writer = SummaryWriter(log_dir=os.path.join(cfg.work_dir, 'tensorboard'))

    training_dataset = Npz_Mesh_Dataset(data_list_path=args.train_list, patch_size=args.patch_size, augment=True)
    val_dataset = Npz_Mesh_Dataset(data_list_path=args.val_list, patch_size=args.patch_size)

    train_sampler = DistributedSampler(training_dataset) if distributed else None
    train_loader = DataLoader(dataset=training_dataset,
                              batch_size=args.batch_size,
                              shuffle=train_sampler is None,
                              sampler=train_sampler,
                              num_workers=args.num_workers,
                              pin_memory=True,
                              drop_last=True,  # BatchNorm cannot train on a batch of one sample
                              persistent_workers=args.num_workers > 0)
    if len(train_loader) == 0:
        raise ValueError('The training set is smaller than one batch (train.batch_size = {}).'.format(args.batch_size))
    val_loader = DataLoader(dataset=val_dataset,
                            batch_size=args.val_batch_size,
                            shuffle=False,
                            num_workers=args.num_workers if is_main else 0,
                            pin_memory=True,
                            persistent_workers=is_main and args.num_workers > 0)

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = iMeshSegNet(num_classes=num_classes, num_channels=cfg.model.num_channels,
                        with_dropout=True, dropout_p=0.5).to(device, dtype=torch.float)
    opt = optim.Adam(model.parameters(), lr=args.lr, amsgrad=True)

    # history[k] and history['val_' + k]: one value per finished epoch
    history = {prefix + k: [] for prefix in ('', 'val_') for k in METRICS}
    epoch_init = 0

    checkpoint_path = os.path.join(cfg.work_dir, 'latest.tar')
    if os.path.exists(checkpoint_path):
        print('Resuming from checkpoint: {}'.format(checkpoint_path))
        checkpoint = torch.load(checkpoint_path, map_location='cpu', weights_only=True)
        model.load_state_dict(checkpoint['model_state_dict'])
        opt.load_state_dict(checkpoint['optimizer_state_dict'])
        epoch_init = checkpoint['epoch']
        history = checkpoint['history']
        del checkpoint

        # replay history into TensorBoard so curves are continuous
        for i_epoch in range(epoch_init if is_main else 0):
            for k in METRICS:
                writer.add_scalars(k, {'train': history[k][i_epoch], 'val': history['val_' + k][i_epoch]}, i_epoch+1)
    else:
        print('No checkpoint found, starting from scratch.')
    best_val_dsc = max(history['val_DSC'], default=0.0)

    # train_model syncs gradients across GPUs; model keeps the plain weights for validation/saving
    train_model = model
    if distributed:
        train_model = DistributedDataParallel(model, device_ids=[device.index] if device.type == 'cuda' else None)
    # mixed precision (AMP): the model runs in half precision on GPU, the loss stays in float32
    use_amp = args.amp and device.type == 'cuda'
    scaler = torch.amp.GradScaler(enabled=use_amp)
    torch.backends.cudnn.benchmark = True
    torch.backends.cudnn.enabled = True

    class_weights = torch.ones(num_classes).to(device, dtype=torch.float)

    def forward(net, batch):
        '''loss, DSC, SEN and PPV (tensors) of one batch'''
        inputs = batch['cells'].to(device, dtype=torch.float, non_blocking=True)
        labels = batch['labels'].to(device, dtype=torch.long, non_blocking=True)
        one_hot_labels = nn.functional.one_hot(labels[:, 0, :], num_classes=num_classes)
        with torch.autocast(device.type, enabled=use_amp):
            outputs = net(inputs)
        outputs = outputs.float()
        return (Generalized_Dice_Loss(outputs, one_hot_labels, class_weights),
                weighting_DSC(outputs, one_hot_labels, class_weights),
                weighting_SEN(outputs, one_hot_labels, class_weights),
                weighting_PPV(outputs, one_hot_labels, class_weights))

    print('Training model...')
    for epoch in range(epoch_init, args.epochs):

        # training
        if distributed:
            train_sampler.set_epoch(epoch)
        model.train()
        running = torch.zeros(len(METRICS))  # sums since the last print
        sums = torch.zeros(len(METRICS))     # sums of the epoch
        for i_batch, batch in enumerate(train_loader):

            opt.zero_grad()
            values = forward(train_model, batch)
            scaler.scale(values[0]).backward()
            scaler.step(opt)
            scaler.update()

            values = torch.tensor([v.item() for v in values])
            running += values
            sums += values

            if is_main and i_batch % args.print_every == args.print_every - 1:
                running /= args.print_every
                print('[Epoch: {}/{}, Batch: {}/{}] '.format(epoch+1, args.epochs, i_batch+1, len(train_loader)) +
                      ', '.join('{}: {}'.format(k, v) for k, v in zip(METRICS, running.tolist())))
                global_step = epoch * len(train_loader) + i_batch + 1
                for k, v in zip(METRICS, running.tolist()):
                    writer.add_scalar('{}/train_batch'.format(k), v, global_step)
                running.zero_()

        if distributed:  # average the epoch sums over all GPUs
            sums = sums.to(device)
            dist.all_reduce(sums)
            sums = sums.cpu() / dist.get_world_size()
        if not is_main:
            continue
        for k, v in zip(METRICS, (sums / len(train_loader)).tolist()):
            history[k].append(v)

        # validation
        model.eval()
        sums = torch.zeros(len(METRICS))
        with torch.no_grad():
            for batch in val_loader:
                sums += torch.tensor([v.item() for v in forward(model, batch)])
        for k, v in zip(METRICS, (sums / len(val_loader)).tolist()):
            history['val_' + k].append(v)

        print('*****\nEpoch: {}/{}, '.format(epoch+1, args.epochs) +
              ', '.join('{}: {}'.format(k, history[k][-1]) for k in METRICS) + '\n         ' +
              ', '.join('val_{}: {}'.format(k, history['val_' + k][-1]) for k in METRICS) + '\n*****')
        for k in METRICS:
            writer.add_scalars(k, {'train': history[k][-1], 'val': history['val_' + k][-1]}, epoch+1)

        checkpoint = {'epoch': epoch+1,
                      'model_state_dict': model.state_dict(),
                      'optimizer_state_dict': opt.state_dict(),
                      'history': history}
        torch.save(checkpoint, checkpoint_path)
        if best_val_dsc < history['val_DSC'][-1]:
            best_val_dsc = history['val_DSC'][-1]
            torch.save(checkpoint, os.path.join(cfg.work_dir, 'best.tar'))

        pd.DataFrame(history).to_csv(os.path.join(cfg.work_dir, 'log.csv'))

    if is_main:
        writer.close()
