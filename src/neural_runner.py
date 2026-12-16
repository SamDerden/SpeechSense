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
import os
import importlib.metadata
import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.nn import functional as F
from torch.utils.data import DataLoader, TensorDataset
from dataset import splits, EXPECTED_SHA, protocol_fields, data_protocol
from classical_runner import sample
from evaluation import evaluate


def tokens(text):
    return re.findall(r'[а-яёa-z0-9]+', str(text).lower())


def vocabulary(texts):
    counts = Counter(token for text in texts for token in tokens(text))
    return {'<PAD>':0, '<UNK>':1, **{w:i+2 for i,w in enumerate(w for w,n in counts.items() if n>=2)}}


def encode(frame, vocab, max_len=256):
    rows = []
    for text in frame.text:
        ids = [vocab.get(w,1) for w in tokens(text)[:max_len]] or [1]
        rows.append(ids + [0]*(max_len-len(ids)))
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


class BiLSTM(nn.Module):
    def __init__(self,vocab_size,embedding_dim=300,dropout=.4,pooling="mean"):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=0)
        self.lstm=nn.LSTM(embedding_dim,128,num_layers=1,bidirectional=True,batch_first=True)
        self.dropout=nn.Dropout(dropout)
        self.fc=nn.Linear(256,3)
        self.pooling=pooling

    def forward(self,x):
        mask=x.ne(0)
        lengths=mask.sum(1).clamp_min(1)
        packed=nn.utils.rnn.pack_padded_sequence(self.embedding(x),lengths.cpu(),batch_first=True,enforce_sorted=False)
        output,(hidden,_)=self.lstm(packed)
        if self.pooling=="last":
            features=torch.cat([hidden[-2],hidden[-1]],dim=1)
        else:
            output,_=nn.utils.rnn.pad_packed_sequence(output,batch_first=True,total_length=x.shape[1])
            features=(output*mask.unsqueeze(-1)).sum(1)/lengths.unsqueeze(-1)
        return self.fc(self.dropout(features))


class KimCNNv4(nn.Module):
    def __init__(self,vocab_size,embedding_dim=100):
        super().__init__()
        self.embedding=nn.Embedding(vocab_size,embedding_dim,padding_idx=0)
        self.emb_drop=nn.Dropout(.2)
        self.convs=nn.ModuleList([nn.Conv1d(embedding_dim,250,k,padding=k//2) for k in (2,3,4,5)])
        self.bn=nn.BatchNorm1d(1000)
        self.drop=nn.Dropout(.5)
        self.fc1=nn.Linear(1000,512)
        self.fc2=nn.Linear(512,3)

    def forward(self,x):
        lengths=x.ne(0).sum(1)
        e=self.emb_drop(self.embedding(x)).transpose(1,2)
        pooled=[]
        for conv in self.convs:
            z=F.relu(conv(e))
            valid=(lengths+2*conv.padding[0]-conv.kernel_size[0]+1).clamp_min(1)
            mask=torch.arange(z.size(2),device=z.device)[None,:]<valid[:,None]
            pooled.append(z.masked_fill(~mask[:,None,:],float("-inf")).amax(2))
        return self.fc2(self.drop(F.relu(self.fc1(self.drop(self.bn(torch.cat(pooled,1)))))))


EXPERIMENTS={
    "textcnn":("cnn","random","ce",0,.5),
    "textcnn_weights":("cnn","random","weighted",0,.5),
    "textcnn_aug":("cnn","random","ce",1,.5),
    "textcnn_aug_focal":("cnn","random","focal2",1,.5),
    "textcnn_navec":("cnn","navec","ce",0,.5),
    "textcnn_navec_focal":("cnn","navec","focal2",0,.5),
    "bilstm_navec_focal":("bilstm","navec","focal2",0,.4),
    "bilstm_navec":("bilstm","navec","ce",0,.4),
    "textcnn_lemma_aug":("cnn","random","ce",1,.5),
    "textcnn_mild":("cnn","random","mild",0,.5),
    "textcnn_neutral_aug":("cnn","random","ce",2,.5),
    "textcnn_focal1":("cnn","random","focal1",0,.5),
    "textcnn_focal15":("cnn","random","focal1.5",0,.5),
    "textcnn_fasttext":("cnn","fasttext","ce",0,.5),
    "bilstm_fasttext_last":("bilstm","fasttext","ce",0,.5),
    "bilstm_fasttext_mean":("bilstm","fasttext","ce",0,.4),
    "bilstm_navec_reg":("bilstm","navec","ce",0,.6),
    "cnn_kim":("kim","skipgram","ce",0,.5),
}


def augment_delete(train,forbidden,kind):
    rng=random.Random(42)
    seen=set(train.text.str.casefold())|forbidden
    rows=[]
    for label in ([0,2] if kind==1 else [0]):
        group=train[train.sentiment==label]
        for row in group.sample(n=int(len(group)*.2),random_state=42).itertuples():
            words=row.text.split()
            if len(words)<(8 if kind==1 else 2): continue
            candidates=[i for i,w in enumerate(words) if w.casefold().strip(".,!?") not in {"не","ни","нет","никогда","без","нельзя"}]
            if not candidates: continue
            i=rng.choice(candidates)
            text=" ".join(words[:i]+words[i+1:])
            if text.casefold() in seen or len(text)<10: continue
            seen.add(text.casefold())
            rows.append({"row_id":"aug:"+digest([row.row_id,text]),"source_row_id":row.row_id,"text":text,"sentiment":label})
    if not rows: raise ValueError("No unique neural augmented examples")
    return pd.concat([train,pd.DataFrame(rows)],ignore_index=True)


def embedding_matrix(vocab,kind,asset,train,out,smoke):
    dim=100 if kind=="skipgram" else 300
    matrix=np.random.default_rng(42).normal(0,.05,(len(vocab),dim)).astype(np.float32)
    matrix[0]=0
    if kind=="navec":
        from navec import Navec
        vectors=Navec.load(str(asset))
        found=0
        for word,i in vocab.items():
            if i>=2 and word in vectors:
                matrix[i]=vectors[word]
                found+=1
        if not found: raise ValueError("No real Navec coverage")
        print("Navec coverage",found,"/",len(vocab)-2,flush=True)
    else:
        import fasttext
        if kind=="skipgram":
            from tempfile import TemporaryDirectory
            with TemporaryDirectory(prefix="speechsense-kim-") as temp:
                corpus=Path(temp)/"corpus.txt"
                corpus.write_text("\n".join(train.text.sample(min(150000,len(train)),random_state=42)),encoding="utf-8")
                kwargs={"model":"skipgram","dim":100,"epoch":1 if smoke else 5,"minCount":3,"minn":3,"maxn":5,"thread":1 if smoke else 4,"verbose":0}
                if smoke: kwargs["bucket"]=10000
                vectors=fasttext.train_unsupervised(str(corpus),**kwargs)
        else:
            vectors=fasttext.load_model(str(asset))
            if vectors.get_dimension()!=300: raise ValueError("Incorrect FastText embedding dimension")
        for word,i in vocab.items():
            if i>=2: matrix[i]=vectors.get_word_vector(word)
        if len(vocab)>2: matrix[1]=matrix[2:].mean(0)
    return torch.from_numpy(matrix)


def digest(value):
    return hashlib.sha256(json.dumps(value,ensure_ascii=False,sort_keys=True,separators=(',',':')).encode()).hexdigest()


def average_improving_checkpoints(states):
    """Historical Kim v4: mean of the last at most five record-improving epochs."""
    if not states or len(states)>5: raise ValueError('Expected one to five checkpoint states')
    result={}
    for key, first in states[0].items():
        if any(key not in state or state[key].shape!=first.shape or state[key].dtype!=first.dtype for state in states):
            raise ValueError('Incompatible checkpoint tensors')
        # Stream the mean to avoid allocating five extra copies of large embeddings.
        acc=first.detach().cpu().float().clone()
        for state in states[1:]: acc.add_(state[key].detach().cpu().float())
        result[key]=(acc/len(states)).to(first.dtype)
    return result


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
    p.add_argument('--experiment',choices=EXPERIMENTS,default='textcnn')
    p.add_argument('--embedding')
    p.add_argument('--verify-only',action='store_true')
    p.add_argument('--stop-after',type=int)
    p.add_argument('--resume',action='store_true')
    a = p.parse_args()
    torch.set_num_threads(min(2,torch.get_num_threads()))
    random.seed(42)
    np.random.seed(42)
    torch.manual_seed(42)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train,val,test = splits(a.data)
    forbidden=set(val.text.str.casefold())|set(test.text.str.casefold()) if data_protocol()=='V1' else set()
    if a.smoke:
        train,val = sample(train,300),sample(val,90)
    arch,emb,loss_kind,aug,drop=EXPERIMENTS[a.experiment]
    if a.experiment=='textcnn_lemma_aug':
        import pymorphy3
        from functools import lru_cache
        morph=pymorphy3.MorphAnalyzer()
        @lru_cache(maxsize=100000)
        def lemma(w): return morph.parse(w)[0].normal_form if re.fullmatch(r'[а-яё]+',w) else w
        def lemmatize(t): return ' '.join(lemma(w) for w in tokens(t))
        forbidden={lemmatize(t) for t in forbidden}
        train=train.assign(text=train.text.map(lemmatize));val=val.assign(text=val.text.map(lemmatize))
    vocab = vocabulary(train.text)
    if aug:
        train=augment_delete(train,forbidden,aug)
        if data_protocol()=='V2':
            from dataset_v2 import norm
            controls=set(val.text.map(norm))|set(test.text.map(norm))
            generated=train[train.row_id.astype(str).str.startswith('aug:')]
            if set(generated.text.map(norm))&controls: raise ValueError('Generated text overlaps holdout; reject entire run without tuning')
    asset=Path(a.embedding or os.environ.get('SPEECHSENSE_'+emb.upper()+'_PATH','')) if emb in ('navec','fasttext') else None
    asset_hash=None
    if asset is not None:
        if not asset.is_file(): raise FileNotFoundError(f'Provide real {emb} embeddings using --embedding or SPEECHSENSE_{emb.upper()}_PATH')
        with asset.open('rb') as f: asset_hash=hashlib.file_digest(f,'sha256').hexdigest()
    out = Path(a.out)
    out.mkdir(parents=True,exist_ok=True)
    batch = 64 if a.smoke or arch!='kim' else 256
    epochs = 2 if a.smoke else a.epochs
    max_len=64 if arch=='kim' else 256
    tr = encode(train,vocab,max_len)
    va = DataLoader(encode(val,vocab,max_len),batch_size=batch,shuffle=False)
    dim=128 if emb=='random' else (100 if emb=='skipgram' else 300)
    model=(TextCNN(len(vocab),embedding_dim=dim,dropout=drop) if arch=='cnn' else BiLSTM(len(vocab),dim,drop,'last' if a.experiment=='bilstm_fasttext_last' else 'mean') if arch=='bilstm' else KimCNNv4(len(vocab),dim)).to(device)
    if emb!='random' and not a.resume and not a.verify_only:
        with torch.no_grad(): model.embedding.weight.copy_(embedding_matrix(vocab,emb,asset,train,out,a.smoke))
    wd=1e-3 if a.experiment=='bilstm_navec_reg' else 1e-4
    if arch=='kim':
        optimizer=torch.optim.AdamW([{'params':[model.embedding.weight],'lr':1e-4,'weight_decay':0},{'params':[p for n,p in model.named_parameters() if not n.startswith('embedding.')],'lr':2e-3,'weight_decay':5e-4}])
        scheduler=torch.optim.lr_scheduler.CosineAnnealingLR(optimizer,T_max=epochs,eta_min=1e-5)
    else:
        optimizer = torch.optim.AdamW(model.parameters(),lr=5e-4,weight_decay=wd)
        scheduler=None
    counts=train.sentiment.value_counts().reindex([0,1,2]).to_numpy()
    weight=torch.tensor(len(train)/(3*counts),dtype=torch.float32,device=device)
    if loss_kind=='mild': weight=1+.5*(weight-1)
    def loss_fn(logits,y):
        if loss_kind.startswith('focal'):
            gamma=float(loss_kind.removeprefix('focal'))
            logp=logits.log_softmax(1).gather(1,y[:,None]).squeeze(1)
            alpha=torch.tensor([1.5,.75,1.],device=y.device)[y]
            return (-alpha*(1-logp.exp())**gamma*logp).mean()
        return F.cross_entropy(logits,y,weight=weight if loss_kind in ('weighted','mild') else None,label_smoothing=.05 if arch=='kim' else 0.)
    config = {'architecture':arch,'experiment':a.experiment,'embedding':emb,'embedding_sha256':asset_hash,'embedding_dim':dim,'dropout':drop,'max_len':max_len,'loss':loss_kind,'augmentation':aug,'source_sha256':EXPECTED_SHA,**protocol_fields(),'train_rows':len(train),'validation_rows':len(val),'train_order_sha256':digest(train.row_id.tolist()),'validation_order_sha256':digest(val.row_id.tolist()),'vocab_sha256':digest(vocab),'code_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'torch':str(torch.__version__),'numpy':np.__version__,'device':device.type,'seed':42,'epochs':epochs,'batch':batch,'lr':5e-4,'weight_decay':wd,'smoke':a.smoke,'checkpoint_averaging':'last_five_record_improvements' if arch=='kim' else None}
    checkpoint = out/'checkpoint.pt'
    if a.verify_only:
        state=torch.load(out/'best.pt',map_location='cpu',weights_only=True)
        if state['config']!=config: raise ValueError('Incompatible best model')
        model.load_state_dict(state['model'])
        expected=pd.read_csv(out/'validation_predictions.csv')
        if expected.row_id.tolist()!=val.row_id.tolist() or expected.label.tolist()!=val.sentiment.tolist(): raise ValueError('Prediction manifest mismatch')
        np.testing.assert_allclose(infer(model,va,device),expected[['p0','p1','p2']].to_numpy(),atol=1e-7,rtol=1e-6)
        print('reload_verified',a.experiment,len(val),flush=True)
        return
    train[['row_id','sentiment']].to_csv(out/'effective_train_ids.csv',index=False)
    step = start_epoch = start_batch = 0
    best = -1.
    best_state = None
    improving_states=[]
    improving_epochs=[]
    bad_epochs = 0
    history = []
    if a.resume:
        state = torch.load(checkpoint,map_location='cpu',weights_only=True)
        if state['config'] != config:
            raise ValueError('Incompatible checkpoint')
        model.load_state_dict(state['model'])
        optimizer.load_state_dict(state['optimizer'])
        if scheduler is not None: scheduler.load_state_dict(state['scheduler'])
        torch.set_rng_state(state['rng'])
        if device.type == 'cuda':
            torch.cuda.set_rng_state_all(state['cuda_rng'])
        step,start_epoch,start_batch = state['step'],state['epoch'],state['batch_index']
        best,best_state,bad_epochs,history = state['best'],state['best_state'],state['bad_epochs'],state['history']
        improving_states=state.get('improving_states',[])
        improving_epochs=state.get('improving_epochs',[])
        if arch=='kim' and len(improving_states)!=len(improving_epochs): raise ValueError('Incomplete Kim checkpoint averaging state')
        actual = infer(model,va,device)
        np.testing.assert_allclose(actual,state['validation_probe'].numpy(),atol=1e-7,rtol=1e-6)
        print('restored_step',step,'optimizer_states',len(optimizer.state),flush=True)
    elif checkpoint.exists():
        raise ValueError('Use --resume or a new output directory')
    (out/'config.json').write_text(json.dumps(config,indent=2))
    (out/'vocab.json').write_text(json.dumps(vocab,ensure_ascii=False))
    def save(epoch,batch_index):
        probe = torch.from_numpy(infer(model,va,device))
        state = {'config':config,'model':model.state_dict(),'optimizer':optimizer.state_dict(),'scheduler':scheduler.state_dict() if scheduler is not None else None,'rng':torch.get_rng_state(),'cuda_rng':torch.cuda.get_rng_state_all() if device.type=='cuda' else [],'step':step,'epoch':epoch,'batch_index':batch_index,'best':best,'best_state':best_state,'improving_states':improving_states,'improving_epochs':improving_epochs,'bad_epochs':bad_epochs,'history':history,'validation_probe':probe}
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
            if arch=='kim' and len(ids)<2: continue
            loss = loss_fn(model(x.to(device)),y.to(device))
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
            best_state = {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}
            if arch=='kim':
                improving_states.append(best_state)
                improving_epochs.append({'epoch':epoch+1,'validation_macro_f1':best})
                improving_states=improving_states[-5:]
                improving_epochs=improving_epochs[-5:]
            bad_epochs = 0
        else:
            bad_epochs += 1
        if scheduler is not None: scheduler.step()
        save(epoch+1,0)
        print('epoch',epoch+1,'step',step,'macro_f1',metrics['macro_f1'],flush=True)
    if arch=='kim':
        best_state=average_improving_checkpoints(improving_states)
    model.load_state_dict(best_state)
    prob = infer(model,va,device)
    atomic_save({'model':model.state_dict(),'config':config},out/'best.pt')
    report = evaluate(val.sentiment.to_numpy(),prob)
    report.update(global_step=step,train_rows=len(train),validation_rows=len(val),session_seconds=time.perf_counter()-start,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),model_bytes=(out/'best.pt').stat().st_size)
    if arch=='kim': report.update(checkpoint_averaging='last_five_record_improvements',averaged_checkpoints=improving_epochs,best_single_validation_macro_f1=best)
    (out/'validation_metrics.json').write_text(json.dumps(report,indent=2))
    (out/'history.json').write_text(json.dumps(history,indent=2))
    pd.DataFrame({'row_id':val.row_id.to_numpy(),'label':val.sentiment.to_numpy(),'prediction':prob.argmax(1),'p0':prob[:,0],'p1':prob[:,1],'p2':prob[:,2]}).to_csv(out/'validation_predictions.csv',index=False)


if __name__ == '__main__':
    main()
