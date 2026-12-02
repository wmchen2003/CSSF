import argparse
import csv
import json
from pathlib import Path

import cv2
import torch

from dataset import load_split, check_splits
from models import UNet
from train import make_loader
from utils.metrics import image_metrics, summarize


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--root', required=True)
    p.add_argument('--test', required=True)
    p.add_argument('--checkpoint', required=True)
    p.add_argument('--output', default='runs/evaluation')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--bootstrap', type=int, default=1000)
    p.add_argument('--save-masks', action='store_true')
    args = p.parse_args()
    device = torch.device(args.device)
    ckpt = torch.load(args.checkpoint,map_location=device,weights_only=True)
    cfg = ckpt['config']
    rows = load_split(args.test)
    paths_file = Path(args.checkpoint).parent/'data_paths.json'
    if paths_file.exists():
        paths = json.loads(paths_file.read_text())
        splits = {k:load_split(paths[k]) for k in ('labeled','unlabeled','val') if paths.get(k)}
        check_splits(dict(splits,test=rows))
    model = UNet(num_classes=cfg['num_classes'],base_channels=cfg['base_channels']).to(device)
    model.load_state_dict(ckpt['student'])
    model.eval()
    loader = make_loader(args.root,rows,cfg,True,False,1,device)
    out = Path(args.output)
    out.mkdir(parents=True,exist_ok=True)
    records = []
    with torch.no_grad(), open(out/'per_image.csv','w',newline='') as f:
        writer = csv.writer(f)
        writer.writerow(['image','patient_id','dice','iou','hd95','assd'])
        for batch in loader:
            preds = model(batch['image'].to(device)).argmax(1).cpu().numpy()
            for pred,truth,patient,path in zip(preds,batch['mask'].numpy(),batch['patient_id'],batch['path']):
                values = image_metrics(pred,truth)
                records.append((patient,values))
                writer.writerow([path,patient,*values.tolist()])
                if args.save_masks:
                    target = out/'masks'/f'{len(records):06d}.png'
                    target.parent.mkdir(exist_ok=True)
                    cv2.imwrite(str(target),pred.astype('uint8'))
    metrics = summarize(records,bootstrap=args.bootstrap,seed=cfg['seed'])
    (out/'metrics.json').write_text(json.dumps(metrics,indent=2))
    print(json.dumps(metrics,indent=2))


if __name__ == '__main__':
    main()
