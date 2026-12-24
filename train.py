
import argparse
import copy
import json
import time
from pathlib import Path

import cv2
import torch
from wdnet import core as wd, augment as aug, cine
from wdnet.data import Frames, DEFAULT_DATA


def save(path, value):
    tmp = path.with_suffix(path.suffix+'.tmp')
    if path.suffix == '.pt':
        torch.save(value, tmp)
    else:
        tmp.write_text(json.dumps(value, indent=2, allow_nan=False), encoding='utf8')
    tmp.replace(path)


def run(data_root, out, epochs):
    cfg = wd.CFG
    if cfg['batch'] != 8 or cfg['steps'] != 4 or not 1 <= epochs <= cfg['epochs']:
        raise ValueError('Expected batch 8, four steps and 1 to 120 epochs')
    torch.manual_seed(cfg['seed'])
    net = wd.build().train()
    k = wd.wavelet_filters()
    train_set = Frames(data_root, 'train')
    val_set = Frames(data_root, 'val')
    if train_set.videos & val_set.videos:
        raise ValueError('A video occurs in both train and val')
    if len(train_set.ids) < 8:
        raise ValueError('At least one complete batch is required')
    names = [Path(x).name for x in train_set.names]
    pairs = aug.lookup(names, cfg['temporal']['gaps'])
    val = val_set.cache()
    train = train_set.cache()
    ema = copy.deepcopy(net).requires_grad_(False).eval()
    ps, avg = list(net.parameters()), list(ema.parameters())
    rate = torch.tensor(cfg['lr'], device='cuda')
    opt = torch.optim.AdamW(ps, lr=rate, betas=(.9,.999), weight_decay=cfg['weight_decay'],
                            fused=True, capturable=True)
    anchor = torch.randperm(len(train), device='cuda')[:384]
    idx = torch.zeros(cfg['batch'], device='cuda', dtype=torch.long)
    level = torch.zeros((), device='cuda')
    stats = torch.zeros(2, device='cuda')
    save(out/'settings.json',dict(config=cfg, epochs_requested=epochs, train=len(train), val=len(val)))

    def update():
        opt.zero_grad(set_to_none=True)
        x,y = aug.endoscope_batch(train[idx], cfg['input_side'], level, pairs=True, **cfg['pose'])
        x = aug.tool_exposure(x,y)
        x = cine.augment(x,level,**cfg['cine'])
        with torch.autocast('cuda',dtype=torch.bfloat16):
            z = wd.logits(net,x,k)
            loss = wd.objective(z,y,polyp_weight=cfg['polyp_weight'])
            loss = loss + cfg['temporal']['weight'] * aug.agreement(z,y)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(ps,3.,foreach=True)
        opt.step()
        with torch.no_grad():
            torch._foreach_lerp_(avg,ps,1-cfg['ema'])
            stats[0].add_(loss.detach())
            stats[1].add_(norm.detach())

    history, seen, best = [], 0, -1.
    graph = torch.cuda.CUDAGraph()
    for epoch in range(1,epochs+1):
        start = time.monotonic()
        rate.fill_(aug.epoch_rate(cfg,epoch))
        level.fill_(min(1.,.25+(epoch-1)*.15))
        stats.zero_()
        batches = torch.as_tensor(aug.order(pairs,cfg['seed']+epoch),device='cuda')
        for b in batches:
            idx.copy_(b)
            if seen < 6:
                update()
            else:
                if seen == 6:
                    with torch.cuda.graph(graph,stream=torch.cuda.current_stream()):
                        update()
                graph.replay()
            seen += 1
            if seen in (64,512):
                print('batch',seen,'mean loss',stats[0].item()/seen,flush=True)
        if int(opt.state[ps[0]]['step'].item()) != seen or not torch.isfinite(stats).all():
            raise RuntimeError('Unexpected optimizer step or non-finite training values')
        wd.calibrate(ema,train,anchor,k)
        metrics = wd.validate(ema,val,k)
        fit = wd.validate(ema,train[anchor],k)
        row = dict(epoch=epoch, loss=stats[0].item()/len(batches), val=metrics,
                   fit384=fit['miou'], seconds=round(time.monotonic()-start,1), lr=rate.item())
        history.append(row)
        state = dict(epoch=epoch,model=ema.state_dict(),config=cfg,val=metrics)
        if metrics['miou'] > best:
            best = metrics['miou']
            save(out/'selected.pt',state)
        if epoch in (24,40,60,80,100,120):
            save(out/f'epoch{epoch}.pt',state)
        save(out/'history.json',history)
        print(row, 'best validation',best,flush=True)

    # Recompute running statistics only on training RGB after checkpoint selection.
    chosen = torch.load(out/'selected.pt',map_location='cpu',weights_only=True)
    net.load_state_dict(chosen['model'],strict=True)
    net.eval()
    generator = torch.Generator(device='cuda').manual_seed(cfg['seed'])
    order = torch.randperm(len(train),generator=generator,device='cuda')
    wd.calibrate(net,train,order,k)
    calibrated = wd.validate(net,val,k)
    save(out/'best.pt',dict(model=net.state_dict(),epoch=chosen['epoch'],config=cfg,val=calibrated))
    print('Selected epoch',chosen['epoch'],'saved to',out/'best.pt',flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path,default=DEFAULT_DATA)
    p.add_argument('--out',type=Path,default=Path('training'))
    p.add_argument('--epochs',type=int,default=wd.CFG['epochs'],help='Shorten for a smoke test, keeping the 120-epoch schedule')
    args=p.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        raise RuntimeError('Training requires a CUDA GPU with BF16 support')
    cv2.setNumThreads(1)
    torch.set_num_threads(3)
    args.out.mkdir(parents=True,exist_ok=False)
    with torch.cuda.stream(torch.cuda.Stream()):
        run(args.data,args.out,args.epochs)


if __name__=='__main__':
    main()
