import os
import torch
import random
from torchvision import transforms
import torch.optim as optim
import torch.backends.cudnn as cudnn
import numpy as np
from torch.utils.data import DataLoader
from net.DPNet import DPNet
from data.options import option
from data.data import *
from loss.losses import *
from data.scheduler import *
from tqdm import tqdm
from datetime import datetime

opt = option().parse_args()

def seed_torch():
    seed = random.randint(1, 1000000)
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

def train_init():
    seed_torch()
    cudnn.benchmark = True
    os.environ['CUDA_VISIBLE_DEVICES'] = '0'
    cuda = opt.gpu_mode
    if cuda and not torch.cuda.is_available():
        raise Exception("No GPU found, please run without --cuda")

def train(epoch):
    model.train()
    loss_print = 0
    pic_cnt = 0
    loss_last_10 = 0
    pic_last_10 = 0
    train_len = len(training_data_loader)
    iter = 0
    torch.autograd.set_detect_anomaly(opt.grad_detect)
    for batch in tqdm(training_data_loader):
        im1, im2, path1, path2 = batch[0], batch[1], batch[2], batch[3]
        im1 = im1.cuda()
        im2 = im2.cuda()


        if opt.gamma:
            gamma = random.randint(opt.start_gamma,opt.end_gamma) / 100.0
            output_rgb = model(im1 ** gamma)
        else:
            output_rgb = model(im1)

        gt_rgb = im2
        output_lab = model.RGB2LAB(output_rgb)
        gt_lab = model.RGB2LAB(gt_rgb)
        loss_lab = L1_loss(output_lab, gt_lab) + D_loss(output_lab, gt_lab) + E_loss(output_lab, gt_lab) + opt.P_weight * P_loss(output_lab, gt_lab)[0]
        loss_rgb = L1_loss(output_rgb, gt_rgb) + D_loss(output_rgb, gt_rgb) + E_loss(output_rgb, gt_rgb) + opt.P_weight * P_loss(output_rgb, gt_rgb)[0]
        loss = loss_rgb + opt.LAB_weight * loss_lab
        iter += 1

        if opt.grad_clip:
            torch.nn.utils.clip_grad_norm_(model.parameters(), 0.01, norm_type=2)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        loss_print = loss_print + loss.item()
        loss_last_10 = loss_last_10 + loss.item()
        pic_cnt += 1
        pic_last_10 += 1
        if iter == train_len:
            print("===> Epoch[{}]: Loss: {:.4f} || Learning rate: lr={}.".format(epoch,
                loss_last_10/pic_last_10, optimizer.param_groups[0]['lr']))
            loss_last_10 = 0
            pic_last_10 = 0
            preview_dir = './results/preview'
            os.makedirs(preview_dir, exist_ok=True)
            transforms.ToPILImage()(output_rgb[0].squeeze(0)).save(preview_dir + '/predict.png')
            transforms.ToPILImage()(gt_rgb[0].squeeze(0)).save(preview_dir + '/gt.png')
    return loss_print, pic_cnt


def ablation_suffix():
    tag = (opt.ablation_tag or "").strip()
    return f"_{tag}" if tag else ""


def checkpoint(epoch):
    weight_dir = f"./weights/train{ablation_suffix()}"
    os.makedirs(weight_dir, exist_ok=True)
    model_out_path = f"{weight_dir}/epoch_{epoch}.pth"
    torch.save(model.state_dict(), model_out_path)
    print("Checkpoint saved to {}".format(model_out_path))
    return model_out_path

def load_datasets():
    print('===> Loading datasets')
    if opt.lol:
        train_set = get_lol_custom_training(opt.data_lol_root, size=opt.cropSize)
    elif opt.lol_v1:
        train_set = get_lol_training_set(opt.data_train_lol_v1, size=opt.cropSize)
    elif opt.lolv2_real:
        train_set = get_lol_v2_training_set(opt.data_train_lolv2_real, size=opt.cropSize)
    elif opt.lolv2_syn:
        train_set = get_lol_v2_syn_training_set(opt.data_train_lolv2_syn, size=opt.cropSize)
    else:
        raise Exception("should choose a dataset")
    training_data_loader = DataLoader(dataset=train_set, num_workers=opt.threads,
                                      batch_size=opt.batchSize, shuffle=opt.shuffle)
    return training_data_loader


def build_model():
    print('===> Building model ')
    model = DPNet(
        use_iam=bool(opt.use_iam),
        use_sem=bool(opt.use_sem),
        use_refine=bool(opt.use_refine),
        use_igfr=bool(opt.use_igfr),
        use_mssi=bool(opt.use_mssi),
        use_cross_attn=bool(opt.use_cross_attn),
    ).cuda()
    print('===> Ablation flags: '
          f'IAM={opt.use_iam} SEM={opt.use_sem} Refine={opt.use_refine} | '
          f'IGFR={opt.use_igfr} MSSI={opt.use_mssi} CrossAttn={opt.use_cross_attn}')
    if opt.start_epoch > 0:
        pth = f"./weights/train/epoch_{opt.start_epoch}.pth"
        model.load_state_dict(torch.load(pth, map_location=lambda storage, loc: storage))
    return model

def make_scheduler():
    optimizer = optim.Adam(model.parameters(), lr=opt.lr)
    if opt.cos_restart_cyclic:
        if opt.start_warmup:
            scheduler_step = CosineAnnealingRestartCyclicLR(optimizer=optimizer, periods=[(opt.nEpochs//4)-opt.warmup_epochs, (opt.nEpochs*3)//4], restart_weights=[1,1],eta_mins=[0.0002,0.0000001])
            scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=opt.warmup_epochs, after_scheduler=scheduler_step)
        else:
            scheduler = CosineAnnealingRestartCyclicLR(optimizer=optimizer, periods=[opt.nEpochs//4, (opt.nEpochs*3)//4], restart_weights=[1,1],eta_mins=[0.0002,0.0000001])
    elif opt.cos_restart:
        if opt.start_warmup:
            scheduler_step = CosineAnnealingRestartLR(optimizer=optimizer, periods=[opt.nEpochs - opt.warmup_epochs - opt.start_epoch], restart_weights=[1],eta_min=1e-7)
            scheduler = GradualWarmupScheduler(optimizer, multiplier=1, total_epoch=opt.warmup_epochs, after_scheduler=scheduler_step)
        else:
            scheduler = CosineAnnealingRestartLR(optimizer=optimizer, periods=[opt.nEpochs - opt.start_epoch], restart_weights=[1],eta_min=1e-7)
    else:
        raise Exception("should choose a scheduler")
    return optimizer,scheduler

def init_loss():
    L1_weight   = opt.L1_weight
    D_weight    = opt.D_weight
    E_weight    = opt.E_weight

    L1_loss= L1Loss(loss_weight=L1_weight, reduction='mean').cuda()
    D_loss = SSIM(weight=D_weight).cuda()
    E_loss = EdgeLoss(loss_weight=E_weight).cuda()
    P_loss = PerceptualLoss({'conv1_2': 1, 'conv2_2': 1,'conv3_4': 1,'conv4_4': 1}, perceptual_weight = 1.0, criterion='mse').cuda()
    return L1_loss,P_loss,E_loss,D_loss

if __name__ == '__main__':

    train_init()
    training_data_loader = load_datasets()
    model = build_model()
    optimizer, scheduler = make_scheduler()
    L1_loss, P_loss, E_loss, D_loss = init_loss()

    start_epoch = opt.start_epoch
    now = datetime.now().strftime("%Y-%m-%d-%H%M%S")
    os.makedirs("./results/training", exist_ok=True)
    log_name = f"./results/training/loss{ablation_suffix()}_{now}.md"

    data_desc = opt.data_lol_root if opt.lol else opt.data_train_lol_v1
    with open(log_name, "w") as f:
        f.write(f"dataset: {data_desc}\n")
        f.write(f"ablation_tag: {opt.ablation_tag}\n")
        f.write(f"IAM={opt.use_iam} SEM={opt.use_sem} Refine={opt.use_refine} "
                f"IGFR={opt.use_igfr} MSSI={opt.use_mssi} CrossAttn={opt.use_cross_attn}\n")
        f.write(f"lr: {opt.lr}  batch: {opt.batchSize}  crop: {opt.cropSize}  epochs: {opt.nEpochs}\n")
        f.write(f"LAB_weight: {opt.LAB_weight}  L1_weight: {opt.L1_weight}  "
                f"D_weight: {opt.D_weight}  E_weight: {opt.E_weight}  P_weight: {opt.P_weight}\n\n")
        f.write("| Epoch | Loss | LR |\n|---|---|---|\n")

    for epoch in range(start_epoch + 1, opt.nEpochs + start_epoch + 1):
        epoch_loss, pic_num = train(epoch)
        scheduler.step()

        avg_loss = epoch_loss / max(pic_num, 1)
        with open(log_name, "a") as f:
            f.write(f"| {epoch} | {avg_loss:.6f} | {optimizer.param_groups[0]['lr']:.3e} |\n")
        print(f"===> Epoch[{epoch}] avg loss: {avg_loss:.6f}")

        if epoch % opt.snapshots == 0:
            checkpoint(epoch)
        torch.cuda.empty_cache()

    last_epoch = opt.nEpochs + start_epoch
    if last_epoch % opt.snapshots != 0:
        checkpoint(last_epoch)
    print(f"Loss log saved to {log_name}")
