from base.utils import Averager, set_gpu, ensure_path, get_dataloader, get_model, \
    LabelSmoothing, get_metrics, Timer
import torch.nn as nn
import torch
import time
import math
import json
from pathlib import Path
import numpy as np
from sklearn.metrics import f1_score, balanced_accuracy_score
import os.path as osp


CUDA = torch.cuda.is_available()


def train_one_epoch(data_loader, net, loss_fn, optimizer):
    net.train()
    tl = Averager()
    pred_train = []
    act_train = []

    start = time.perf_counter()
    for i, data_batch in enumerate(data_loader):
        if CUDA:
            x_batch, y_batch = data_batch[0].cuda(), data_batch[1].cuda()
        else:
            x_batch, y_batch = data_batch[0], data_batch[1]

        if x_batch.size(0) == 1:
            # To avoid single sample issue
            x_batch = torch.cat((x_batch, x_batch), dim=0)
            y_batch = torch.cat((y_batch, y_batch), dim=0)
        optimizer.zero_grad(set_to_none=True)
        out = net(x_batch)
        loss = loss_fn(out, y_batch)
        _, pred = torch.max(out, 1)
        tl.add(loss.item())
        pred_train.extend(pred.data.tolist())
        act_train.extend(y_batch.data.tolist())
        loss.backward()
        optimizer.step()
        if i == 0 or (i + 1) % 10 == 0 or i + 1 == len(data_loader):
            msg = f"  Train batch {i+1}/{len(data_loader)} | loss {tl.item():.4f} | elapsed {time.perf_counter()-start:.1f}s"
            if CUDA:
                msg += f" | allocated {torch.cuda.memory_allocated()/2**30:.2f} GiB | reserved {torch.cuda.memory_reserved()/2**30:.2f} GiB"
            print(msg, flush=True)
    return tl.item(), pred_train, act_train


def predict(data_loader, net, loss_fn):
    net.eval()
    pred_val = []
    act_val = []
    vl_total = 0.0
    vl_count = 0
    with torch.no_grad():
        for i, data_batch in enumerate(data_loader):
            if CUDA:
                x_batch, y_batch = data_batch[0].cuda(), data_batch[1].cuda()
            else:
                x_batch, y_batch = data_batch[0], data_batch[1]

            out = net(x_batch)
            loss = loss_fn(out, y_batch)
            _, pred = torch.max(out, 1)
            vl_total += loss.item() * y_batch.size(0)
            vl_count += y_batch.size(0)
            pred_val.extend(pred.data.tolist())
            act_val.extend(y_batch.data.tolist())
    return vl_total / max(vl_count, 1), pred_val, act_val


def set_up(args):
    if CUDA:
        set_gpu(args.gpu)
    ensure_path(args.save_path)
    torch.manual_seed(args.random_seed)
    torch.backends.cudnn.deterministic = True


def train(args, data_train, label_train, data_val, label_val, subject, trial):
    save_name = '_sub' + str(subject) + '_trial' + str(trial)
    set_up(args)

    train_loader = get_dataloader(
        data=data_train, label=label_train,
        batch_size=args.batch_size
    )

    val_loader = get_dataloader(
        data=data_val, label=label_val,
        batch_size=min(8, args.batch_size) if args.model == 'EvoBrain_EmT' else 1)

    model = get_model(args)
    if CUDA:
        model = model.cuda()

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate)

    if args.LS:
        loss_fn = LabelSmoothing(args.LS_rate)
    else:
        loss_fn = nn.CrossEntropyLoss()

    def save_model(name):
        torch.save(model.state_dict(), osp.join(args.save_path, name + '.pth'))
        # save the model for reproduction here
        model_name_reproduce = 'sub' + str(subject) + '_trial' + str(trial)
        data_type = 'model_' + args.data_format + '_' + args.label_type
        ensure_path(osp.join(args.save_path, data_type))
        model_name_reproduce = osp.join(data_type, model_name_reproduce)
        torch.save(model.state_dict(), osp.join(args.save_path, model_name_reproduce + '.pth'))


    trlog = {}
    trlog['args'] = vars(args)
    trlog['train_loss'] = []
    trlog['val_loss'] = []
    trlog['train_acc'] = []
    trlog['val_acc'] = []
    trlog['max_acc'] = -float('inf')
    trlog['best_epoch'] = None

    timer = Timer()
    MAX_EPOCH = int(args.max_epoch)
    if MAX_EPOCH < 1:
        raise ValueError("max_epoch must be at least 1")
    model_saved = False

    for epoch in range(1, MAX_EPOCH + 1):
        loss_train, pred_train, act_train = train_one_epoch(
            data_loader=train_loader, net=model,
            loss_fn=loss_fn, optimizer=optimizer
        )

        acc_train, f1_train, _ = get_metrics(y_pred=pred_train, y_true=act_train)
        print('epoch {}, loss={:.4f} acc={:.4f} f1={:.4f}'
              .format(epoch, loss_train, acc_train, f1_train))

        loss_val, pred_val, act_val = predict(
            data_loader=val_loader, net=model,
            loss_fn=loss_fn
        )
        acc_val, f1_val, _ = get_metrics(y_pred=pred_val, y_true=act_val)
        print('epoch {}, val, loss={:.4f} acc={:.4f} f1={:.4f}'.
              format(epoch, loss_val, acc_val, f1_val))

        if not math.isfinite(acc_val) or not math.isfinite(loss_val):
            raise RuntimeError(f"Non-finite validation metric at epoch {epoch}")
        # First valid epoch is always saved; subsequent checkpoints require
        # strictly higher validation accuracy. Ties retain the earlier epoch.
        if not model_saved or acc_val > trlog['max_acc']:
            trlog['max_acc'] = acc_val
            trlog['best_epoch'] = epoch
            save_model('candidate')
            model_saved = True
            print(f"Model saved: epoch={epoch}, val_acc={acc_val:.4f}", flush=True)

        trlog['train_loss'].append(loss_train)
        trlog['train_acc'].append(acc_train)
        trlog['val_loss'].append(loss_val)
        trlog['val_acc'].append(acc_val)

        print('ETA:{}/{} SUB:{} TRIAL:{}'.format(timer.measure(), timer.measure(epoch / args.max_epoch),
                                                 subject, trial))

    if not model_saved:
        raise RuntimeError("No valid validation checkpoint was saved")
    print(f"Best validation checkpoint: epoch={trlog['best_epoch']}, acc={trlog['max_acc']:.4f}", flush=True)
    save_name_ = 'trlog' + save_name
    ensure_path(osp.join(args.save_path, 'log_train'))
    torch.save(trlog, osp.join(args.save_path, 'log_train', save_name_))

    return trlog['max_acc']


def test(args, data, label, reproduce, subject, trial, model_to_load='candidate.pth'):
    set_up(args)

    test_loader = get_dataloader(
        data=data, label=label,
        batch_size=min(8, args.batch_size) if args.model == 'EvoBrain_EmT' else 1)

    model = get_model(args)
    if CUDA:
        model = model.cuda()
    loss_fn = nn.CrossEntropyLoss()

    if reproduce:
        model_name_reproduce = 'sub' + str(subject) + '_trial' + str(trial) + '.pth'
        data_type = 'model_' + args.data_format + '_' + args.label_type
        load_path_final = osp.join(args.save_path, data_type, model_name_reproduce)
        model.load_state_dict(torch.load(load_path_final, map_location='cpu', weights_only=True))
    else:
        model.load_state_dict(torch.load(osp.join(args.save_path, model_to_load), map_location='cpu', weights_only=True))

    loss, pred, act = predict(
        data_loader=test_loader, net=model,
        loss_fn=loss_fn
    )
    acc, f1, _ = get_metrics(y_pred=pred, y_true=act)
    # Additional release audit: persist the actual held-out predictions and both
    # F1 conventions. This does not change optimization or checkpoint selection.
    audit = Path(args.save_path) / 'test_predictions'
    audit.mkdir(parents=True, exist_ok=True)
    stem = f'fold_{subject}_trial_{trial}'
    y_true = np.asarray(act, dtype=np.int64)
    y_pred = np.asarray(pred, dtype=np.int64)
    np.savez_compressed(audit / (stem + '.npz'), y_true=y_true, y_pred=y_pred)
    record = dict(fold_zero_based=int(subject), trial=int(trial), model=args.model,
                  label_type=args.label_type, num_class=int(args.num_class),
                  n=len(act), accuracy=float(acc), macro_f1=float(f1),
                  balanced_accuracy=float(balanced_accuracy_score(y_true,y_pred)),
                  positive_f1=float(f1_score(y_true,y_pred,pos_label=1,zero_division=0)) if args.num_class==2 else None)
    (audit / (stem + '.json')).write_text(json.dumps(record, indent=2))
    print('>>> Test:  loss={:.4f} acc={:.4f} macro_f1={:.4f}'.format(loss, acc, f1))
    return acc, pred, act

