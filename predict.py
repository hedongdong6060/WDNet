
from pathlib import Path
import argparse
import cv2
import numpy as np
import torch

from wdnet.core import DEFAULT_WEIGHTS
from wdnet.data import image
from wdnet.inference import Predictor


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('input',type=Path)
    p.add_argument('--weights',type=Path,default=DEFAULT_WEIGHTS)
    p.add_argument('--out',type=Path,default=Path('predictions'))
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--single',action='store_true',help='Single view without the local pass or normalization correction')
    args = p.parse_args()
    torch.set_num_threads(3)
    cv2.setNumThreads(1)
    extensions={'.png','.jpg','.jpeg','.bmp','.tiff','.tif'}
    if args.input.is_dir():
        files = sorted(f for f in args.input.iterdir() if f.is_file() and f.suffix.lower() in extensions)
    else:
        files = [args.input] if args.input.is_file() else []
    if not files:
        p.error('Provide an image file or a directory containing images')
    predict=Predictor(args.weights,args.device,args.single)
    args.out.mkdir(parents=True,exist_ok=True)
    lookup=np.array([0,127,255],np.uint8)
    for f in files:
        xs,shape=image(f)
        mask=predict.decode(predict(xs[None]),shape)
        dest=args.out/(f.name+'.mask.png')
        ok,encoded=cv2.imencode('.png',lookup[mask])
        if not ok:
            raise OSError(dest)
        encoded.tofile(dest)
    print(f'Saved {len(files)} masks to {args.out} using epoch {predict.epoch}')


if __name__=='__main__':
    main()
