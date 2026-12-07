import numpy as np
import os


class AverageMeter(object):
    """Computes and stores the average and current value"""
    def __init__(self):
        self.reset()

    def reset(self):
        self.val = 0
        self.avg = 0
        self.sum = 0
        self.count = 0

    def update(self, val, n=1):
        self.val = val
        self.sum += val * n
        self.count += n
        self.avg = self.sum / self.count


def get_avail_gpu():
    '''
    works for linux
    '''
    result = os.popen("nvidia-smi").readlines()

    try:
        for i in range(len(result)):
            if 'Processes' in result[i]:
                process_idx = i

        num_gpu = 0
        for i in range(process_idx + 1):
            if 'MiB' in result[i]:
                num_gpu += 1
        gpu_list = list(range(num_gpu))

        for i in range(process_idx, len(result)):
            if result[i][22] == 'C':
                gpu_list.remove(int(result[i][5]))

        return gpu_list[0]
    except:
        print('no gpu available, return 0')
        return 0


def load_config(description=None):
    '''
    configs/default.yaml <- the yaml file given by --config <- key=value command-line overrides
    '''
    import argparse
    from omegaconf import OmegaConf
    default = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'configs', 'default.yaml')
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument('--config', default=default, help='yaml file; its values replace those of configs/default.yaml')
    parser.add_argument('overrides', nargs='*', help='single values, e.g. train.epochs=50')
    args = parser.parse_args()
    return OmegaConf.merge(OmegaConf.load(default), OmegaConf.load(args.config),
                           OmegaConf.from_dotlist(args.overrides))


def load_model(cfg, checkpoint, device):
    '''
    iMeshSegNet with the weights of a checkpoint, in evaluation mode
    '''
    import torch
    from .imeshsegnet import iMeshSegNet
    model = iMeshSegNet(num_classes=cfg.model.num_classes, num_channels=cfg.model.num_channels)
    model.load_state_dict(torch.load(checkpoint, map_location='cpu', weights_only=True)['model_state_dict'])
    return model.to(device, dtype=torch.float).eval()
