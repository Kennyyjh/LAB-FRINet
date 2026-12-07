import argparse


def _str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ('1', 'true', 'yes', 'y', 't')


def option():
    parser = argparse.ArgumentParser(description='DPNet')

    parser.add_argument('--batchSize', type=int, default=8, help='training batch size')
    parser.add_argument('--cropSize', type=int, default=256, help='image crop size (patch size)')
    parser.add_argument('--nEpochs', type=int, default=1000, help='number of epochs to train for end')
    parser.add_argument('--start_epoch', type=int, default=0, help='number of epochs to start, >0 is retrained a pre-trained pth')
    parser.add_argument('--snapshots', type=int, default=10, help='Snapshots for save checkpoints pth')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning Rate')
    parser.add_argument('--gpu_mode', type=_str2bool, default=True)
    parser.add_argument('--shuffle', type=_str2bool, default=True)
    parser.add_argument('--threads', type=int, default=16, help='number of threads for dataloader to use')

    parser.add_argument('--cos_restart_cyclic', type=_str2bool, default=False)
    parser.add_argument('--cos_restart', type=_str2bool, default=True)

    parser.add_argument('--warmup_epochs', type=int, default=3, help='warmup_epochs')
    parser.add_argument('--start_warmup', type=_str2bool, default=True, help='turn False to train without warmup')

    parser.add_argument('--data_train_lol_v1', type=str, default='./datasets/LOLv1/our485')
    parser.add_argument('--data_train_lolv2_real', type=str, default='./datasets/LOLv2/Real_captured/Train')
    parser.add_argument('--data_train_lolv2_syn', type=str, default='./datasets/LOLv2/Synthetic/Train')

    parser.add_argument('--LAB_weight', type=float, default=1.0)
    parser.add_argument('--L1_weight', type=float, default=1.0)
    parser.add_argument('--D_weight', type=float, default=0.5)
    parser.add_argument('--E_weight', type=float, default=50.0)
    parser.add_argument('--P_weight', type=float, default=1e-2)

    parser.add_argument('--gamma', type=_str2bool, default=False)
    parser.add_argument('--start_gamma', type=int, default=60)
    parser.add_argument('--end_gamma', type=int, default=120)

    parser.add_argument('--grad_detect', type=_str2bool, default=False, help='if gradient explosion occurs, turn-on it')
    parser.add_argument('--grad_clip', type=_str2bool, default=True, help='if gradient fluctuates too much, turn-on it')

    parser.add_argument('--lol_v1', type=_str2bool, default=True)
    parser.add_argument('--lolv2_real', type=_str2bool, default=False)
    parser.add_argument('--lolv2_syn', type=_str2bool, default=False)

    parser.add_argument('--lol', action='store_true', default=False)
    parser.add_argument('--data_lol_root', type=str, default='./datasets/LOL')

    parser.add_argument('--use_iam', type=int, default=1, choices=[0, 1], help='IAM at bottleneck')
    parser.add_argument('--use_sem', type=int, default=1, choices=[0, 1], help='SEM on skip connections')
    parser.add_argument('--use_refine', type=int, default=1, choices=[0, 1], help='RefineHead residual head')
    parser.add_argument('--use_igfr', type=int, default=1, choices=[0, 1], help='IGFR before cross-attention')
    parser.add_argument('--use_mssi', type=int, default=1, choices=[0, 1], help='MSSI after cross-attention')
    parser.add_argument('--use_cross_attn', type=int, default=1, choices=[0, 1], help='cross-attention in RICA')
    parser.add_argument('--ablation_tag', type=str, default='', help='optional tag appended to weight/result folders')
    return parser
