"""Historical TextCNN baseline, with padding-safe pooling and resumable training."""
import argparse
from collections import Counter
import copy
import hashlib
import json
from pathlib import Path
import random
import re
import time
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from dataset import splits, EXPECTED_SHA
from classical_runner import sample
from evaluation import evaluate


def tokens(text):
    return re.findall(r'[а-яёa-z0-9]+', str(text).lower())


def vocabulary(texts):
    counts = Counter(token for text in texts for token in tokens(text))
    return {'<PAD>':0, '<UNK>':1, **{w:i+2 for i,w in enumerate(w for w,n in counts.items() if n>=2)}}


def encode(frame, vocab):
    rows = []
    for text in frame.text:
        ids = [vocab.get(w,1) for w in tokens(text)[:256]] or [1]
        rows.append(ids + [0]*(256-len(ids)))
    return TensorDataset(torch.tensor(rows,dtype=torch.long),torch.tensor(frame.sentiment.to_numpy(),dtype=torch.long))


class TextCNN(nn.Module):
    def __init__(self, vocab_size, embedding_dim=128, num_filters=128, kernel_sizes=(3,4,5), dropout=.5):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size,embedding_dim,padding_idx=0)
        self.convs = nn.ModuleList([nn.Conv1d(embedding_dim,num_filters,k) for k in kernel_sizes])
        self.dropout = nn.Dropout(dropout)
        self.fc = nn.Linear(num_filters*len(kernel_sizes),3)

    def forward(self, x):
        lengths = x.ne(0).sum(1)
        x = self.embedding(x).transpose(1,2)
        features = []
        for conv in self.convs:
            h = F.relu(conv(x))
            valid = (lengths-conv.kernel_size[0]+1).clamp(min=1)
            mask = torch.arange(h.size(2),device=h.device)[None,:] < valid[:,None]
            features.append(h.masked_fill(~mask[:,None,:],float('-inf')).amax(2))
        return self.fc(self.dropout(torch.cat(features,dim=1)))


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def atomic_save(value, path):
    tmp = path.with_suffix('.tmp')
    torch.save(value,tmp)
    tmp.replace(path)


@torch.no_grad()
def infer(model, loader, device):
    model.eval()
    return torch.cat([model(x.to(device)).cpu() for x,_ in loader]).softmax(1).numpy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--data',required=True)
    p.add_argument('--out',required=True)
    p.add_argument('--smoke',action='store_true')
    p.add_argument('--epochs',type=int,default=20)
    p.add_argument('--stop-after',type=int)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(min(2,torch.get_num_threads()))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,val,_ = splits(a.data)
    if a.smoke:
        train,val = sample(train,300),sample(val,90)
    vocab = vocabulary(train.text)
    out = Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    batch = 64
    epochs = 2 if a.smoke else a.epochs
    tr = encode(train,vocab)
    va = DataLoader(encode(val,vocab),batch_size=batch,shuffle=False)
    model = TextCNN(len(vocab)).to(device)
    optimizer = torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=1e-4)
    config = {'architecture':'historical_textcnn_padding_safe_v1','source_sha256':EXPECTED_SHA,'train_rows':len(train),'validation_rows':len(val),'train_order_sha256':digest(train.row_id.tolist()),'validation_order_sha256':digest(val.row_id.tolist()),'vocab_sha256':digest(vocab),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':str(torch.__version__),'numpy':np.__version__,'device':device.type,'seed':42,'epochs':epochs,'batch':batch,'lr':5e-4,'weight_decay':1e-4,'smoke':a.smoke}
    checkpoint = out/'checkpoint.pt'
    step = start_epoch = start_batch = 0
    best = -1.
    best_state = None
    bad_epochs = 0
    history = []
    if a.resume:
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['config'] != config:
            raise ValueError('Incompatible checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        step,start_epoch,start_batch = state['step'],state['epoch'],state['batch_index']
        best,best_state,bad_epochs,history = state['best'],state['best_state'],state['bad_epochs'],state['history']
        actual = infer(model,va,device)
        np.testing.assert_allclose(actual,state['validation_probe'].numpy(),atol=1e-7,rtol=1e-6)
        print('restored_step',step,'optimizer_states',len(optimizer.state),flush=True)
    elif checkpoint.exists():
        raise ValueError('Use --resume or a new output directory')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False))
    def save(epoch,batch_index):
        probe = torch.from_numpy(infer(model,va,device))
        state = {'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],'step':step,'epoch':epoch,'batch_index':batch_index,'best':best,'best_state':best_state,'bad_epochs':bad_epochs,'history':history,'validation_probe':probe}
        atomic_save(state,checkpoint)
    start = time.perf_counter()
    for epoch in range(start_epoch,epochs):
        if bad_epochs>=5:
            break
        order = torch.randperm(len(tr),generator=torch.Generator().manual_seed(42+epoch))
        for j,ids in enumerate(order.split(batch)):
            if epoch==start_epoch and j<start_batch:
                continue
            model.train()
            x,y = tr[ids]
            optimizer.zero_grad()
            loss = F.cross_entropy(model(x.to(device)),y.to(device))
            if not torch.isfinite(loss):
                raise ValueError('Non-finite loss')
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            optimizer.step()
            step += 1
            if a.stop_after is not None and step>=a.stop_after:
                save(epoch,j+1)
                print('paused_step',step,flush=True)
                return
        prob = infer(model,va,device)
        metrics = evaluate(val.sentiment.to_numpy(),prob)
        history.append({'epoch':epoch+1,'step':step,'macro_f1':metrics['macro_f1']})
        if metrics['macro_f1']>best:
            best = metrics['macro_f1']
            best_state = copy.deepcopy(model.state_dict())
            bad_epochs = 0
        else:
            bad_epochs += 1
        save(epoch+1,0)
        print('epoch',epoch+1,'step',step,'macro_f1',metrics['macro_f1'],flush=True)
    model.load_state_dict(best_state)
    prob = infer(model,va,device)
    atomic_save({'model':model.state_dict(),'config':config},out/'best.pt')
    report = evaluate(val.sentiment.to_numpy(),prob)
    report.update(global_step=step,train_rows=len(train),validation_rows=len(val),session_seconds=time.perf_counter()-start)
    (out/'validation_metrics.json').write_text(json.dumps(report,indent=2))
    (out/'history.json').write_text(json.dumps(history,indent=2))
    pd.DataFrame({'row_id':val.row_id.to_numpy(),'label':val.sentiment.to_numpy(),'prediction':prob.argmax(1),'p0':prob[:,0],'p1':prob[:,1],'p2':prob[:,2]}).to_csv(out/'validation_predictions.csv',index=False)


if __name__ == '__main__':
    main()
