import argparse
import copy
import json
import logging
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader
import yaml

from dataset import ColposcopyDataset, load_split, check_splits, strong_augment
from models import UNet
from utils.ema import update_ema
from utils.lpm import mix_regions, foreground_discrepancy
from utils.losses import supervised_loss, unsupervised_loss
from utils.metrics import image_metrics, summarize


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def load_config(path, overrides):
    with open(path) as f:
        cfg = yaml.safe_load(f)
    for item in overrides:
        key, value = item.split('=', 1)
        if key not in cfg:
            raise ValueError('Unknown config key: '+key)
        cfg[key] = yaml.safe_load(value)
    if cfg['num_classes'] != 4 or cfg['image_size'] < 32 or cfg['patch_size'] < 1 or cfg['image_size'] % cfg['patch_size']:
        raise ValueError('Four classes and compatible image/patch dimensions required')
    if not 0 <= cfg['gamma_bg'] <= cfg['gamma_fg'] <= 1 or cfg['temperature'] <= 0:
        raise ValueError('Invalid RPR settings')
    return cfg


def make_loader(root, rows, cfg, labeled, train, batch, device):
    ds = ColposcopyDataset(root, rows, cfg['image_size'], labeled, train)
    if train and len(ds) < batch:
        raise ValueError('Training split smaller than batch size')
    return DataLoader(ds, batch_size=batch, shuffle=train, drop_last=train,
                      num_workers=cfg['workers'], pin_memory=device.type=='cuda')


def repeat(loader):
    while True:
        yield from loader


@torch.no_grad()
def evaluate(model, loader, device):
    model.eval()
    records = []
    for batch in loader:
        pred = model(batch['image'].to(device)).argmax(1).cpu().numpy()
        for p, y, patient in zip(pred, batch['mask'].numpy(), batch['patient_id']):
            records.append((patient, image_metrics(p,y)))
    return records


def train_epoch(student, teacher, labeled, unlabeled, optimizer, scaler, cfg, epoch, device):
    student.train()
    teacher.eval()
    steps = max(len(labeled), len(unlabeled))
    labeled_iter = repeat(labeled)
    unlabeled_iter = repeat(unlabeled)
    total = np.zeros(3)
    counts = dict(easy=0,hard=0,mixed=0,total=0)
    amp = cfg['amp'] and device.type == 'cuda'
    for _ in range(steps):
        batch = next(labeled_iter)
        x = batch['image'].to(device)
        y = batch['mask'].to(device)
        optimizer.zero_grad(set_to_none=True)
        weak = next(unlabeled_iter)['image'].to(device)
        with torch.no_grad():
            p = teacher(weak).float().softmax(1)
            d = torch.zeros(len(weak), device=device)
            if epoch >= cfg['warmup']:
                student.eval()
                d = foreground_discrepancy(student(weak), p)
                student.train()
            mixed, p, stats = mix_regions(weak, p, d, epoch, cfg)
            strong = strong_augment(mixed)
            for k in counts:
                counts[k] += stats[k]
        with torch.autocast(device_type=device.type, enabled=amp):
            pred_l, pred_u = student(torch.cat((x,strong))).split([len(x),len(strong)])
            loss_l = supervised_loss(pred_l,y,cfg['beta_l'])
            loss_u = unsupervised_loss(pred_u,p,cfg)
            loss = loss_l + cfg['lambda_u'] * loss_u
        scale = scaler.get_scale()
        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()
        if scaler.get_scale() >= scale:
            update_ema(student,teacher,cfg['ema'])
        total += [loss.item(),loss_l.item(),loss_u.item()]
    return total/steps, counts


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', required=True)
    parser.add_argument('--labeled', required=True)
    parser.add_argument('--unlabeled', required=True)
    parser.add_argument('--val', required=True)
    parser.add_argument('--config', default='config.yaml')
    parser.add_argument('--output', default='runs/cssf')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    parser.add_argument('--set', nargs='*', default=[], metavar='KEY=VALUE')
    args = parser.parse_args()
    cfg = load_config(args.config,args.set)
    device = torch.device(args.device)
    set_seed(cfg['seed'])
    splits = dict(labeled=load_split(args.labeled),val=load_split(args.val))
    splits['unlabeled'] = load_split(args.unlabeled)
    check_splits(splits)
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    if (out/'best.pth').exists():
        raise FileExistsError('Use a new output directory for each run')
    logging.basicConfig(level=logging.INFO,format='%(asctime)s %(message)s',handlers=[logging.StreamHandler(),logging.FileHandler(out/'train.log')])
    (out/'config.yaml').write_text(yaml.safe_dump(cfg,sort_keys=False))
    (out/'data_paths.json').write_text(json.dumps(dict(root=args.root,labeled=args.labeled,unlabeled=args.unlabeled,val=args.val),indent=2))
    labeled = make_loader(args.root,splits['labeled'],cfg,True,True,cfg['batch_l'],device)
    unlabeled = make_loader(args.root,splits['unlabeled'],cfg,False,True,cfg['batch_u'],device)
    val = make_loader(args.root,splits['val'],cfg,True,False,1,device)
    student = UNet(num_classes=cfg['num_classes'],base_channels=cfg['base_channels']).to(device)
    teacher = copy.deepcopy(student).eval().requires_grad_(False)
    optimizer = torch.optim.AdamW(student.parameters(),lr=cfg['lr'],weight_decay=cfg['weight_decay'])
    scaler = torch.cuda.amp.GradScaler(enabled=cfg['amp'] and device.type=='cuda')
    best, stale = -1., 0
    for epoch in range(cfg['epochs']):
        losses, counts = train_epoch(student,teacher,labeled,unlabeled,optimizer,scaler,cfg,epoch,device)
        metrics = summarize(evaluate(student,val,device),bootstrap=0)
        logging.info('epoch %d | loss %.4f sup %.4f unsup %.4f | val dice %.4f | %s',epoch+1,*losses,metrics['dice'],counts)
        state = dict(student=student.state_dict(),teacher=teacher.state_dict(),config=cfg,epoch=epoch+1,metrics=metrics)
        if metrics['dice'] > best:
            best, stale = metrics['dice'], 0
            torch.save(state,out/'best.pth')
        else:
            stale += 1
        torch.save(state,out/'last.pth')
        if stale >= cfg['patience']:
            break


if __name__ == '__main__':
    main()
