
import argparse
from pathlib import Path
import json
import cv2
import numpy as np
import torch
from wdnet.core import DEFAULT_WEIGHTS, scores
from wdnet.data import Frames, DEFAULT_DATA
from wdnet.inference import Predictor


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--weights', type=Path, default=DEFAULT_WEIGHTS)
    p.add_argument('--split', choices=['val','test'], default='val')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--batch', type=int, default=32)
    p.add_argument('--single', action='store_true')
    p.add_argument('--out', type=Path, default=Path('evaluation'))
    args=p.parse_args()
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    frames=Frames(args.data,args.split)
    predict=Predictor(args.weights,args.device,args.single)
    rows=[]
    for keys,xs,ys in frames.batches(args.batch):
        z=predict(xs)
        for j,t in enumerate(ys):
            pred=predict.decode(z[j:j+1],t.shape)
            rows.append(np.bincount((3*t+pred).ravel(),minlength=9).reshape(3,3))
        if len(rows)%256==0:
            print(len(rows),'frames evaluated',flush=True)
    h=np.stack(rows)
    mode='single' if args.single else 'agree_12'
    result=dict(epoch=predict.epoch,split=args.split,mode=mode,n=len(rows),**scores(h.sum(0)))
    if args.split=='test':
        result['note']='Exploratory subset selected using earlier predictions. Not an independent performance estimate.'
    print(f"mIoU: {result['miou']:.2%}")
    args.out.mkdir(exist_ok=True,parents=True)
    stem=args.split+'_'+mode
    (args.out/(stem+'.json')).write_text(json.dumps(result,indent=2),encoding='utf8')
    np.savez_compressed(args.out/(stem+'.npz'),ids=frames.ids,confusion=h)


if __name__=='__main__':
    main()
