"""Run one experiment per process. Python 3.10+, transformers 4.46–4.49."""
import argparse
import json
from pathlib import Path
import re
import hashlib
import importlib.metadata
import os
import time
import numpy as np
import pandas as pd
import torch
from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score, accuracy_score, classification_report
from datasets import Dataset
from transformers import (AutoTokenizer, AutoModelForSequenceClassification,
    DataCollatorWithPadding, Trainer, TrainingArguments, EarlyStoppingCallback)
from transformers.trainer_utils import get_last_checkpoint

MODELS = {
    "tiny": "cointegrated/rubert-tiny2",
    "rubert": "DeepPavlov/rubert-base-cased",
    "sentiment": "blanchefort/rubert-base-cased-sentiment-rusentiment",
    "xlmr": "FacebookAI/xlm-roberta-base",
    "large": "sberbank-ai/ruRoberta-large",
}

from dataset import clean, splits, verify_splits, EXPECTED_SHA, data_protocol, protocol_fields
from parameter_report import parameter_report
from classical_runner import sample
from transformer_heads import make_model, load_model
from evaluation import evaluate

def metrics(p):
    pred = np.argmax(p.predictions, axis=-1)
    return {"macro_f1": f1_score(p.label_ids, pred, average="macro", labels=[0,1,2], zero_division=0),
            "accuracy": accuracy_score(p.label_ids, pred)}

class WeightedTrainer(Trainer):
    def __init__(self, *args, weights=None, differential=False, **kwargs):
        super().__init__(*args, **kwargs)
        self.weights = weights
        self.differential = differential
        self.technique = "baseline"
        self.model_accepts_loss_kwargs = False
        self.augmented_seen = 0
    def compute_loss(self, model, inputs, return_outputs=False, num_items_in_batch=None):
        labels = inputs.pop("labels")
        aug=inputs.pop("is_augmented",None)
        if aug is not None and model.training:
            self.augmented_seen += int(aug.sum().item())
        if self.technique in ("multitask","multitask_length"):
            out = model(**inputs, labels=labels)
            return (out.loss,out) if return_outputs else out.loss
        if self.technique == "distillation":
            from transformer_advanced import distillation_loss
            teacher = inputs.pop("teacher_logits", None)
            out = model(**inputs)
            if model.training and teacher is None:
                raise ValueError("Distillation training requires teacher logits")
            loss = distillation_loss(out.logits,labels,teacher) if teacher is not None else torch.nn.functional.cross_entropy(out.logits,labels)
            return (loss,out) if return_outputs else loss
        if self.technique == "mixup" and model.training:
            emb = model.get_input_embeddings()(inputs["input_ids"])
            perm = torch.randperm(len(labels), device=labels.device)
            lam = float(np.random.beta(.2,.2))
            mask = inputs["attention_mask"]
            mixed = torch.maximum(mask,mask[perm])
            mix_inputs = {"inputs_embeds":lam*emb+(1-lam)*emb[perm],"attention_mask":mixed}
            if model.config.model_type in ("roberta","xlm-roberta"):
                mix_inputs["position_ids"] = mixed.long().cumsum(1)*mixed.long()+model.config.pad_token_id
            out = model(**mix_inputs)
            loss = lam*torch.nn.functional.cross_entropy(out.logits,labels)+(1-lam)*torch.nn.functional.cross_entropy(out.logits,labels[perm])
            return (loss,out) if return_outputs else loss
        out = model(**inputs)
        loss = torch.nn.functional.cross_entropy(out.logits, labels,
            weight=self.weights.to(out.logits.device) if self.weights is not None else None,
            label_smoothing=self.args.label_smoothing_factor)
        if self.technique == "fgm" and model.training:
            embedding = model.get_input_embeddings()
            weight = embedding.weight
            grad = torch.autograd.grad(loss, weight, retain_graph=True)[0].detach()
            norm = grad.float().norm()
            if not torch.isfinite(norm):
                raise ValueError("Non-finite adversarial gradient")
            delta = (grad.float()/norm.clamp_min(1e-12)).to(weight.dtype)
            adv_inputs = dict(inputs)
            ids = adv_inputs.pop("input_ids")
            adv_inputs["inputs_embeds"] = torch.nn.functional.embedding(ids, weight+delta, padding_idx=embedding.padding_idx)
            if model.config.model_type in ("roberta","xlm-roberta"):
                mask = ids.ne(model.config.pad_token_id).long()
                adv_inputs["position_ids"] = mask.cumsum(1)*mask+model.config.pad_token_id
            adv = model(**adv_inputs)
            loss = (loss+torch.nn.functional.cross_entropy(adv.logits,labels))*.5
        return (loss, out) if return_outputs else loss
    def _get_train_sampler(self, train_dataset=None):
        if self.technique in ("back_translation","contextual","augmented_weighted") and self.args.max_steps>0:
            from torch.utils.data import Sampler
            ds=self.train_dataset if train_dataset is None else train_dataset
            flags=np.asarray(ds["is_augmented"],dtype=bool)
            # Smoke deliberately exercises augmentation; full runs keep standard random sampling.
            aug=np.flatnonzero(flags).tolist()
            raw=np.flatnonzero(~flags).tolist()
            rng=np.random.default_rng(self.args.seed)
            rng.shuffle(aug); rng.shuffle(raw)
            order=[]
            while aug and raw:
                order.extend([aug.pop(),raw.pop()])
            order.extend(aug+raw)
            class ProbeSampler(Sampler):
                def __iter__(self): return iter(order)
                def __len__(self): return len(order)
            return ProbeSampler()
        if self.technique == "curriculum":
            from transformer_advanced import CurriculumSampler
            ds = self.train_dataset if train_dataset is None else train_dataset
            return CurriculumSampler([len(x) for x in ds["input_ids"]],self.args.seed)
        return super()._get_train_sampler()
    def create_optimizer(self):
        if not self.differential:
            return super().create_optimizer()
        if self.optimizer is None:
            groups = {}
            base = {id(p) for p in self.model.base_model.parameters()}
            for name, p in self.model.named_parameters():
                if not p.requires_grad:
                    continue
                decay = 0.0 if name.endswith("bias") or p.ndim == 1 else self.args.weight_decay
                layer = re.search(r"\.layer\.(\d+)\.",name)
                lower = id(p) in base and (layer is None or int(layer.group(1)) < self.model.config.num_hidden_layers/2)
                factor = 1 if decay==0 else (.1 if lower else (1 if id(p) in base else 5))
                lr = self.args.learning_rate * factor
                groups.setdefault((lr, decay), []).append(p)
            self.optimizer = torch.optim.AdamW([{"params": ps, "lr": lr, "weight_decay": d}
                for (lr,d),ps in groups.items()])
        return self.optimizer

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--model", choices=MODELS, required=True)
    p.add_argument("--technique", choices=["baseline","weighted","differential","smoothing","clipping","custom_head","mean_pool","mixup","fgm","back_translation","contextual","curriculum","curriculum_historical","distillation","multitask","multitask_length","augmented_weighted","active"], default="baseline")
    p.add_argument("--teacher-logits")
    p.add_argument("--augmentation-files",nargs=2)
    p.add_argument("--learning-rate",type=float,default=2e-5)
    p.add_argument("--accumulation",type=int,default=2)
    p.add_argument("--scheduler",choices=["cosine","linear"],default="cosine")
    p.add_argument("--periodic-checkpoint-steps",type=int,default=0)
    p.add_argument("--max-length",type=int,default=128)
    p.add_argument("--export-teacher", action="store_true")
    p.add_argument("--teacher-only", action="store_true")
    p.add_argument("--verify-only", action="store_true")
    p.add_argument("--pause-after",type=int)
    p.add_argument("--revision",required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--epochs", type=int, default=3)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--test", action="store_true", help="Only after model selection is frozen")
    args = p.parse_args()
    if args.max_length<8 or args.batch<1 or args.accumulation<1 or args.epochs<1 or args.learning_rate<=0 or args.periodic_checkpoint_steps<0:
        raise ValueError("Invalid training parameters")
    started=time.perf_counter()
    from transformers import set_seed
    set_seed(args.seed)
    if args.test:
        raise ValueError("Final Test evaluation is locked until GATE B")
    if args.pause_after is not None and (not args.smoke or args.technique in ("active","curriculum_historical")):
        raise ValueError("Pause probe is restricted to single-stage smoke runs")
    train,val,test = splits(args.data)
    base_manifest = verify_splits((train,val,test))
    forbidden_controls = set(val.text.str.casefold()) | set(test.text.str.casefold()) if data_protocol()=='V1' else set()
    if args.smoke:
        train,val = sample(train,300),sample(val,90)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    config = vars(args).copy()
    config.pop("test")
    for key in ("data","out","teacher_logits","augmentation_files"):
        config.pop(key)
    for key in ("export_teacher","teacher_only","verify_only","pause_after"):
        config.pop(key)
    config["source_sha256"] = EXPECTED_SHA
    config.update(protocol_fields())
    config["base_manifest"] = base_manifest
    config["train_order_sha256"] = hashlib.sha256(json.dumps(train.row_id.tolist()).encode()).hexdigest()
    config["validation_order_sha256"] = hashlib.sha256(json.dumps(val.row_id.tolist()).encode()).hexdigest()
    config["code"] = {p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(Path(__file__).parent.glob("*.py"))}
    config["versions"] = {n:importlib.metadata.version(n) for n in ("torch","transformers","datasets","accelerate","numpy","pandas","scikit-learn")}
    if args.teacher_logits:
        with open(args.teacher_logits,"rb") as f: config["teacher_sha256"] = hashlib.file_digest(f,"sha256").hexdigest()
    if args.augmentation_files:
        config["augmentation_sha256"] = [hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in args.augmentation_files]
    manifest = out / "config.json"
    if manifest.exists() and json.loads(manifest.read_text()) != config:
        raise ValueError("Use a new output directory for a different configuration")
    if not manifest.exists():
        temp=manifest.with_suffix(".tmp")
        temp.write_text(json.dumps(config,indent=2,sort_keys=True))
        os.replace(temp,manifest)
    completed = out/"complete.json"
    if args.teacher_only or args.verify_only:
        if not completed.exists() or not (out/"best").is_dir():
            raise ValueError("Completed experiment required")
        if json.loads(completed.read_text())["config_sha256"]!=hashlib.sha256(manifest.read_bytes()).hexdigest():
            raise ValueError("Completed manifest checksum mismatch")
        tok = AutoTokenizer.from_pretrained(out/"best")
        model = load_model(out/"best")
    else:
        tok = AutoTokenizer.from_pretrained(MODELS[args.model],revision=args.revision)
        model = make_model(MODELS[args.model],args.technique,args.revision)
    def encode(frame):
        fields = {"text":frame.text.tolist(),"labels":frame.sentiment.astype(int).tolist()}
        if args.technique=="multitask_length": fields["aux_labels"]=[min(len(t)//100,4) for t in fields["text"]]
        if args.technique in ("back_translation","contextual","augmented_weighted"):
            fields["is_augmented"]=[str(x).startswith("aug:") for x in frame.row_id]
        ds = Dataset.from_dict(fields)
        return ds.map(lambda b:tok(b["text"],truncation=True,max_length=args.max_length),batched=True,remove_columns=["text"])
    if args.technique in ("back_translation","contextual","augmented_weighted"):
        from transformer_augmentation import augment
        cache = out / "augmentation.csv"
        if args.technique=="augmented_weighted":
            if not args.augmentation_files: raise ValueError("Both augmentation artifacts required")
            extra=pd.concat([pd.read_csv(p) for p in args.augmentation_files],ignore_index=True)
        elif cache.exists():
            checksum=cache.with_suffix(".sha256")
            if not checksum.exists() or checksum.read_text().strip()!=hashlib.sha256(cache.read_bytes()).hexdigest():
                raise ValueError("Incompatible or damaged augmentation cache; use a new run directory")
            extra = pd.read_csv(cache)
        else:
            extra = augment(train,args.technique,limit=16 if args.smoke else (5000 if args.technique=="back_translation" else 3000),seed=args.seed,device=0 if torch.cuda.is_available() else -1)
            tmp=cache.with_suffix(".tmp")
            extra.to_csv(tmp,index=False)
            os.replace(tmp,cache)
            checksum=cache.with_suffix(".sha256")
            checksum.write_text(hashlib.sha256(cache.read_bytes()).hexdigest())
        if not {"source_row_id","augmentation","augmentation_revisions","sentiment","text"}.issubset(extra.columns): raise ValueError("Missing augmentation provenance")
        if not set(extra.source_row_id).issubset(set(train.loc[train.sentiment==0,"row_id"])) or not extra.sentiment.eq(0).all(): raise ValueError("Invalid augmentation provenance")
        forbidden = forbidden_controls.copy()
        forbidden.update(train.text.str.casefold())
        extra["text"] = extra.text.map(clean)
        extra = extra[extra.text.str.len()>=10].copy()
        if data_protocol()=="V2":
            from dataset_v2 import norm
            extra["key"]=extra.text.map(norm)
            forbidden=set(train.text.map(norm))
        else:
            extra["key"] = extra.text.str.casefold()
        extra = extra[~extra.key.isin(forbidden)].drop_duplicates("key").copy()
        if data_protocol()=="V2":
            controls=set(val.text.map(norm))|set(test.text.map(norm))
            if set(extra.key)&controls: raise ValueError("Generated text overlaps holdout; reject entire run without tuning")
        if extra.empty: raise ValueError("No valid augmented examples")
        extra["row_id"] = ["aug:"+hashlib.sha256(t.encode()).hexdigest() for t in extra.text]
        extra.to_csv(out/"augmentation_effective.csv",index=False)
        train = pd.concat([train,extra],ignore_index=True)
    train[["row_id","sentiment"]].to_csv(out/"effective_train_ids.csv",index=False)
    tr,va = encode(train),encode(val)
    if args.technique == "distillation":
        if not args.teacher_logits: raise ValueError("Provide teacher logits CSV for train")
        teacher = pd.read_csv(args.teacher_logits).set_index("row_id")
        if teacher.index.has_duplicates or set(teacher.index)!=set(train.row_id): raise ValueError("Teacher rows do not match training rows")
        if not np.array_equal(teacher.loc[train.row_id,"label"].to_numpy(),train.sentiment.to_numpy()): raise ValueError("Teacher labels mismatch")
        logits = teacher.loc[train.row_id, ["l0","l1","l2"]].to_numpy()
        if not np.isfinite(logits).all(): raise ValueError("Invalid teacher logits")
        tr = tr.add_column("teacher_logits",logits.tolist())
    weights = None
    if args.technique in ("weighted","augmented_weighted"):
        counts = train.sentiment.value_counts().reindex([0,1,2],fill_value=0).values
        if min(counts)==0: raise ValueError("Missing class")
        weights = torch.tensor(len(train)/(3*counts),dtype=torch.float32)
    ta = TrainingArguments(output_dir=str(out),eval_strategy="epoch",save_strategy="epoch",
        load_best_model_at_end=True,metric_for_best_model="macro_f1",greater_is_better=True,
        save_total_limit=2,num_train_epochs=1 if args.smoke else args.epochs,
        max_steps=4 if args.smoke else -1,
        label_names=["labels"],
        per_device_train_batch_size=args.batch,per_device_eval_batch_size=args.batch,
        gradient_accumulation_steps=args.accumulation,learning_rate=args.learning_rate,weight_decay=.01,
        lr_scheduler_type=args.scheduler,warmup_ratio=.1,fp16=torch.cuda.is_available(),
        label_smoothing_factor=.1 if args.technique=="smoothing" else 0.,
        max_grad_norm=.5 if args.technique=="clipping" else 1.,
        remove_unused_columns=False,seed=args.seed,report_to=[],logging_steps=1 if args.smoke else 50)
    if not (args.verify_only or args.teacher_only):
        actual=parameter_report(model)
        actual.update(pretrained_checkpoint=MODELS[args.model],revision=args.revision,architecture=model.__class__.__name__,learning_rate=ta.learning_rate,batch_size=ta.per_device_train_batch_size,effective_batch_size=ta.per_device_train_batch_size*ta.gradient_accumulation_steps*ta.world_size,optimizer=str(ta.optim),scheduler=str(ta.lr_scheduler_type),weight_decay=ta.weight_decay,max_sequence_length=args.max_length,epochs=ta.num_train_epochs,max_steps=ta.max_steps,early_stopping_patience=2,seed=args.seed,device=str(ta.device),amp=bool(ta.fp16 or ta.bf16),checkpoint_selection="validation macro-F1")
        (out/"parameter_report.json").write_text(json.dumps(actual,indent=2))
    pad = DataCollatorWithPadding(tok)
    def collate(features):
        features = [dict(f) for f in features]
        teacher = [f.pop("teacher_logits", None) for f in features]
        aux = [f.pop("aux_labels", None) for f in features]
        aug = [f.pop("is_augmented", None) for f in features]
        batch = pad(features)
        if any(x is not None for x in aug):
            if not all(x is not None for x in aug): raise ValueError("Incomplete augmentation flags")
            batch["is_augmented"]=torch.tensor(aug,dtype=torch.bool)
        if any(x is not None for x in aux):
            if not all(x is not None for x in aux): raise ValueError("Incomplete auxiliary labels")
            batch["aux_labels"] = torch.tensor(aux,dtype=torch.long)
        if any(x is not None for x in teacher):
            if not all(x is not None for x in teacher): raise ValueError("Incomplete teacher batch")
            batch["teacher_logits"] = torch.tensor(teacher,dtype=torch.float32)
        return batch
    trainer = WeightedTrainer(model=model,args=ta,train_dataset=tr,eval_dataset=va,
        data_collator=collate,compute_metrics=metrics,
        weights=weights,differential=args.technique=="differential",
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
    trainer.technique = args.technique
    if args.periodic_checkpoint_steps:
        from transformers import TrainerCallback
        class PeriodicCheckpoint(TrainerCallback):
            def on_step_end(self,training_args,state,control,**kwargs):
                if state.global_step and state.global_step % args.periodic_checkpoint_steps == 0:
                    control.should_save=True
                return control
        trainer.add_callback(PeriodicCheckpoint())
    if args.teacher_only or args.verify_only:
        if args.teacher_only:
            if args.technique != "baseline": raise ValueError("Only baseline teacher export is supported")
            result = trainer.predict(encode(train))
            logits = result.predictions
            pd.DataFrame({"row_id":train.row_id.values,"label":train.sentiment.values,"l0":logits[:,0],"l1":logits[:,1],"l2":logits[:,2]}).to_csv(out/"teacher_logits.csv",index=False)
        if args.verify_only:
            result = trainer.predict(va)
            expected = pd.read_csv(out/"validation_predictions.csv")
            if expected.row_id.tolist()!=val.row_id.tolist() or expected.label.tolist()!=val.sentiment.tolist(): raise ValueError("Saved prediction rows or labels differ")
            actual = torch.softmax(torch.tensor(result.predictions),dim=-1).numpy()
            np.testing.assert_allclose(actual,expected[["p0","p1","p2"]].to_numpy(),rtol=1e-3,atol=1e-4)
            (out/"reload_verified.json").write_text(json.dumps({"rows":len(val),"global_step":json.loads(completed.read_text())["global_step"]}))
        return
    if completed.exists():
        raise ValueError("Experiment already complete; use a new directory or verify-only")
    if args.pause_after is not None:
        from transformers import TrainerCallback
        class Pause(TrainerCallback):
            def on_step_end(self,args,state,control,**kwargs):
                if state.global_step >= pause_at:
                    control.should_save = True
                    control.should_evaluate = True
                    control.should_training_stop = True
                return control
        pause_at = args.pause_after
        trainer.add_callback(Pause())
    if args.technique == "active":
        from transformer_advanced import uncertainty_indices
        from sklearn.model_selection import train_test_split
        initial,pool = train_test_split(train,train_size=.5,random_state=args.seed,stratify=train.sentiment)
        stage1 = out/"active_round1"
        stage2 = out/"active_round2"
        selected_path = out/"active_selection.csv"
        trainer.args.output_dir = str(stage1)
        trainer.train_dataset = encode(initial)
        if (stage1/"best").exists() and selected_path.exists():
            model = load_model(stage1/"best")
        else:
            trainer.train(resume_from_checkpoint=get_last_checkpoint(str(stage1)) if stage1.exists() else None)
            trainer.save_model(str(stage1/"best"))
            scores = trainer.predict(encode(pool)).predictions
            selected = pool.iloc[uncertainty_indices(scores,max(1,int(len(pool)*.3)))]
            p_scores=torch.as_tensor(scores).float().softmax(-1)
            entropy=-(p_scores*p_scores.clamp_min(1e-12).log()).sum(-1).numpy()
            pd.DataFrame({"row_id":pool.row_id.values,"entropy":entropy}).to_csv(out/"active_uncertainty.csv",index=False)
            selected[["row_id","sentiment"]].to_csv(selected_path,index=False)
        selected_ids = pd.read_csv(selected_path).row_id.tolist()
        if len(set(selected_ids))!=len(selected_ids) or not set(selected_ids).issubset(pool.row_id): raise ValueError("Invalid active selection")
        selected = pool.set_index("row_id",drop=False).loc[selected_ids]
        initial[["row_id","sentiment"]].to_csv(out/"active_initial.csv",index=False)
        tr2 = encode(pd.concat([initial,selected]))
        # New optimizer and scheduler per acquisition round; weights are continued.
        ta.output_dir = str(stage2)
        ta.learning_rate = 1e-5
        trainer = WeightedTrainer(model=model,args=ta,train_dataset=tr2,eval_dataset=va,data_collator=collate,compute_metrics=metrics,callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        trainer.technique = "active"
        trainer.train(resume_from_checkpoint=get_last_checkpoint(str(stage2)) if stage2.exists() else None)
    elif args.technique=="curriculum_historical":
        # Original cell 71: 65% shortest texts in epoch 1, all texts in epoch 2.
        # Each round has an explicit new schedule and optimizer, while weights continue.
        ordered=train.assign(_length=train.text.str.len()).sort_values(["_length","row_id"])
        stage1=out/"curriculum_round1"
        stage2=out/"curriculum_round2"
        initial=ordered.iloc[:max(1,int(len(ordered)*.65))]
        initial[["row_id","sentiment"]].to_csv(out/"curriculum_round1_ids.csv",index=False)
        train[["row_id","sentiment"]].to_csv(out/"curriculum_round2_ids.csv",index=False)
        ta.output_dir=str(stage1)
        ta.num_train_epochs=1
        trainer.train_dataset=encode(initial)
        if (stage1/"best").exists():
            model=load_model(stage1/"best")
        else:
            trainer.train(resume_from_checkpoint=get_last_checkpoint(str(stage1)) if stage1.exists() else None)
            trainer.save_model(str(stage1/"best"))
        ta.output_dir=str(stage2)
        trainer=WeightedTrainer(model=model,args=ta,train_dataset=encode(train),eval_dataset=va,data_collator=collate,compute_metrics=metrics,callbacks=[EarlyStoppingCallback(early_stopping_patience=2)])
        trainer.technique="curriculum_historical"
        trainer.train(resume_from_checkpoint=get_last_checkpoint(str(stage2)) if stage2.exists() else None)
    else:
        previous = get_last_checkpoint(str(out))
        previous_step = json.loads((Path(previous)/"trainer_state.json").read_text())["global_step"] if previous else 0
        trainer.train(resume_from_checkpoint=previous)
        if args.pause_after is not None:
            ckpt = get_last_checkpoint(str(out))
            if not ckpt or trainer.state.global_step < args.pause_after: raise RuntimeError("Checkpoint interruption failed")
            required=["optimizer.pt","scheduler.pt","rng_state.pth","trainer_state.json"]
            if not all((Path(ckpt)/f).is_file() for f in required): raise ValueError("Incomplete checkpoint")
            (out/"paused.json").write_text(json.dumps({"global_step":trainer.state.global_step,"checkpoint":ckpt,"augmented_seen":trainer.augmented_seen}))
            return
        if previous_step and (out/"paused.json").exists() and trainer.state.global_step<=previous_step:
            raise RuntimeError("Training did not advance after restore")
    if args.technique in ("back_translation","contextual","augmented_weighted"):
        prior=json.loads((out/"paused.json").read_text()).get("augmented_seen",0) if (out/"paused.json").exists() else 0
        seen=prior+trainer.augmented_seen
        if not seen: raise ValueError("No augmented rows used in training")
        (out/"augmentation_usage.json").write_text(json.dumps({"examples_seen":seen,"effective_augmented_rows":int(train.row_id.astype(str).str.startswith("aug:").sum())}))
    if args.export_teacher:
        result = trainer.predict(encode(train))
        logits = result.predictions
        pd.DataFrame({"row_id":train.row_id.values,"label":train.sentiment.values,"l0":logits[:,0],"l1":logits[:,1],"l2":logits[:,2]}).to_csv(out/"teacher_logits.csv",index=False)
    trainer.save_model(str(out/"best"))
    tok.save_pretrained(out/"best")
    import psutil
    resources={"session_seconds":time.perf_counter()-started,"parameter_count":sum(p.numel() for p in trainer.model.parameters()),"trainable_parameters":sum(p.numel() for p in trainer.model.parameters() if p.requires_grad),"frozen_parameters":sum(p.numel() for p in trainer.model.parameters() if not p.requires_grad),"model_bytes":sum(p.stat().st_size for p in (out/"best").rglob("*") if p.is_file()),"rss_bytes":psutil.Process().memory_info().rss,"peak_cuda_allocated_bytes":torch.cuda.max_memory_allocated() if torch.cuda.is_available() else None}
    (out/"resources.json").write_text(json.dumps(resources,indent=2))
    for name,frame,ds in [("validation",val,va)]+([("test",test,encode(test))] if args.test else []):
        inference_start=time.perf_counter()
        result=trainer.predict(ds)
        elapsed=time.perf_counter()-inference_start
        probs=torch.softmax(torch.tensor(result.predictions),dim=-1).numpy()
        pd.DataFrame({"row_id":frame.row_id.values,"label":frame.sentiment.values,
            "prediction":probs.argmax(1),"p0":probs[:,0],"p1":probs[:,1],"p2":probs[:,2]}).to_csv(out/f"{name}_predictions.csv",index=False)
        (out/f"{name}_metrics.json").write_text(json.dumps({**result.metrics, **evaluate(frame.sentiment.values, probs),**resources,"inference_seconds":elapsed,"throughput_rows_per_second":len(frame)/max(elapsed,1e-9),"train_rows":len(train),"validation_rows":len(val)},indent=2))
    (out/"history.json").write_text(json.dumps(trainer.state.log_history,indent=2))
    tmp = out/"complete.tmp"
    tmp.write_text(json.dumps({"global_step":trainer.state.global_step,"validation_rows":len(val),"config_sha256":hashlib.sha256(manifest.read_bytes()).hexdigest()}))
    os.replace(tmp,completed)

if __name__ == "__main__":
    main()
