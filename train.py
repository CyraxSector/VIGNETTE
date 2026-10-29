import argparse
import torch
import numpy as np
import torch.nn as nn
from torch import optim
from torch.utils.data import DataLoader
from collections import Counter
import json
import pickle
from sklearn.metrics import average_precision_score, roc_auc_score
from tqdm import tqdm
from datetime import datetime
from model import VariationalGNN
from utils import train, evaluate, EHRData, collate_fn, device
import os
import logging

def main():
    parser = argparse.ArgumentParser(description='configuraitons')
    parser.add_argument('--result_path', type=str, default='.', help='output path of model checkpoints')
    parser.add_argument('--data_path', type=str, default='./mimc', help='input path of processed dataset')
    parser.add_argument('--embedding_size', type=int, default=256, help='embedding size')
    parser.add_argument('--num_of_layers', type=int, default=2, help='number of graph layers')
    parser.add_argument('--num_of_heads', type=int, default=1, help='number of attention heads')
    parser.add_argument('--lr', type=float, default=1e-4, help='learning rate')
    parser.add_argument('--batch_size', type=int, default=32, help='batch_size')
    parser.add_argument('--dropout', type=float, default=0.4, help='dropout')
    parser.add_argument('--reg', type=str, default="True", help='regularization')
    parser.add_argument('--lbd', type=float, default=1.0, help='regularization')
    parser.add_argument('--mask_rate', type=float, default=0.1, help='fraction of observed codes dropped per patient during training')
    parser.add_argument('--epochs', type=int, default=50, help='number of epochs')
    parser.add_argument('--lr_step', type=int, default=5, help='epochs between halvings of the learning rate')

    args = parser.parse_args()
    result_path = args.result_path
    data_path = args.data_path
    in_feature = args.embedding_size
    out_feature =args.embedding_size
    n_layers = args.num_of_layers - 1
    lr = args.lr
    args.reg = (args.reg == "True")
    n_heads = args.num_of_heads
    dropout = args.dropout
    alpha = 0.1
    BATCH_SIZE = args.batch_size
    number_of_epochs = args.epochs

    # Load data
    train_x, train_y = pickle.load(open(data_path + 'train_csr.pkl', 'rb'))
    val_x, val_y = pickle.load(open(data_path + 'validation_csr.pkl', 'rb'))
    test_x, test_y = pickle.load(open(data_path + 'test_csr.pkl', 'rb'))
    train_upsampling = np.concatenate((np.arange(len(train_y)), np.repeat(np.where(train_y == 1)[0], 1)))
    train_x = train_x[train_upsampling]
    train_y = train_y[train_upsampling]

    # Create result root
    s = datetime.now().strftime('%Y%m%d%H%M%S')
    result_root = '%s/lr_%s-input_%s-output_%s-dropout_%s'%(result_path, lr, in_feature, out_feature, dropout)
    os.makedirs(result_root, exist_ok=True)
    for handler in logging.root.handlers[:]:
        logging.root.removeHandler(handler)
    logging.basicConfig(filename='%s/train.log' % result_root, format='%(asctime)s %(message)s', level=logging.INFO)
    logging.info("Time:%s" %(s))

    # initialize models
    num_of_nodes = train_x.shape[1] + 1
    device_ids = range(torch.cuda.device_count())
    # eICU has 1 feature on previous readmission that we didn't include in the graph
    model = VariationalGNN(in_feature, out_feature, num_of_nodes, n_heads, n_layers,
                           dropout=dropout, alpha=alpha, variational=args.reg, none_graph_features=0,
                           mask_rate=args.mask_rate).to(device)
    model = nn.DataParallel(model, device_ids=device_ids)
    val_loader = DataLoader(dataset=EHRData(val_x, val_y), batch_size=BATCH_SIZE,
                            collate_fn=collate_fn, num_workers=torch.cuda.device_count(), shuffle=False)
    optimizer = optim.Adam([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=1e-8)
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=args.lr_step, gamma=0.5)

    # Train models
    best_ap, best_epoch = -1, -1
    for epoch in range(number_of_epochs):
        print("Learning rate:{}".format(optimizer.param_groups[0]['lr']))
        ratio = Counter(train_y)
        train_loader = DataLoader(dataset=EHRData(train_x, train_y), batch_size=BATCH_SIZE,
                                  collate_fn=collate_fn, num_workers=torch.cuda.device_count(), shuffle=True)
        pos_weight = torch.ones(1).float().to(device) * (ratio[False] / ratio[True])
        criterion = nn.BCEWithLogitsLoss(reduction="sum", pos_weight=pos_weight)
        t = tqdm(iter(train_loader), leave=False, total=len(train_loader))
        model.train()
        total_loss = np.zeros(3)
        for idx, batch_data in enumerate(t):
            loss, kld, bce = train(batch_data, model, optimizer, criterion, args.lbd, 5)
            total_loss += np.array([loss, bce, kld])
            if idx % 50 == 0 and idx > 0:
                t.set_description('[epoch:%d] loss: %.4f, bce: %.4f, kld: %.4f' %
                                  (epoch + 1, total_loss[0]/idx, total_loss[1]/idx, total_loss[2]/idx))
                t.refresh()
        scheduler.step()
        n = len(train_loader)
        val_auprc, (_, val_prob, val_true) = evaluate(model, val_loader, len(val_y))
        val_ap = average_precision_score(val_true, val_prob)
        msg = 'epoch:%d AUPRC:%f AP:%f AUROC:%f; loss: %.4f, bce: %.4f, kld: %.4f' % (
            epoch + 1, val_auprc, val_ap, roc_auc_score(val_true, val_prob),
            total_loss[0]/n, total_loss[1]/n, total_loss[2]/n)
        logging.info(msg)
        print(msg)
        # Select on average precision, as in baseline.py
        if val_ap > best_ap:
            best_ap, best_epoch = val_ap, epoch + 1
            torch.save(model.state_dict(), '%s/best_model' % result_root)

    # Score the best checkpoint on the held-out splits
    model.load_state_dict(torch.load('%s/best_model' % result_root, map_location=device))
    results = {'best_epoch': best_epoch}
    for split in ['validation', 'test', 'temporal_test']:
        if not os.path.exists(data_path + split + '_csr.pkl'):
            continue
        x, y = pickle.load(open(data_path + split + '_csr.pkl', 'rb'))
        loader = DataLoader(dataset=EHRData(x, y), batch_size=BATCH_SIZE, collate_fn=collate_fn, shuffle=False)
        auprc, (_, prob, true) = evaluate(model, loader, len(y))
        results[split] = {'n': int(len(y)), 'positive_rate': float(np.mean(y)),
                          'auprc': float(auprc), 'ap': float(average_precision_score(true, prob)),
                          'auroc': float(roc_auc_score(true, prob))}
    logging.info(json.dumps(results))
    print(json.dumps(results, indent=2))
    with open('%s/results.json' % result_root, 'w') as f:
        json.dump(results, f, indent=2)


if __name__ == '__main__':
    main()
