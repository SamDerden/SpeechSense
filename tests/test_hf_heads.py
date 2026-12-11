"""Component tests with randomly initialized tiny BERT; not a real-data smoke gate."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import pytest
import torch
from transformers import BertConfig, AutoModelForSequenceClassification, TrainingArguments
from transformer_heads import SpeechSenseClassifier, load_model
from transformer_runner import WeightedTrainer


def config():
    return BertConfig(vocab_size=32,hidden_size=16,num_hidden_layers=1,num_attention_heads=2,intermediate_size=32,num_labels=3,pad_token_id=0)


def batch():
    return {"input_ids":torch.tensor([[2,3,4,0],[2,5,6,7],[2,8,9,0]]),"attention_mask":torch.tensor([[1,1,1,0],[1,1,1,1],[1,1,1,0]]),"labels":torch.tensor([0,1,2])}


@pytest.mark.parametrize("kind",["custom_head","mean_pool","multitask"])
def test_custom_head_roundtrip(kind,tmp_path):
    cfg=config()
    cfg.speechsense_head=kind
    model=SpeechSenseClassifier(cfg)
    model.train()
    loss=model(**batch()).loss
    assert torch.isfinite(loss)
    loss.backward()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    optimizer.step()
    model.eval()
    with torch.no_grad(): expected=model(**batch()).logits
    model.save_pretrained(tmp_path)
    restored=load_model(tmp_path)
    restored.eval()
    with torch.no_grad(): actual=restored(**batch()).logits
    torch.testing.assert_close(actual,expected)
    assert restored.kind==kind


@pytest.mark.parametrize("technique",["fgm","mixup","distillation"])
def test_training_loss(technique,tmp_path):
    model=AutoModelForSequenceClassification.from_config(config())
    trainer=WeightedTrainer(model=model,args=TrainingArguments(output_dir=str(tmp_path),use_cpu=True,report_to=[]))
    trainer.technique=technique
    model.train()
    x=batch()
    if technique=="distillation":
        x["teacher_logits"]=torch.tensor([[2.,0.,1.],[1.,2.,0.],[0.,1.,2.]])
    before=model.get_input_embeddings().weight.detach().clone()
    loss=trainer.compute_loss(model,x)
    assert torch.isfinite(loss)
    torch.testing.assert_close(model.get_input_embeddings().weight,before)
    loss.backward()
    optimizer=torch.optim.AdamW(model.parameters(),lr=.001)
    optimizer.step()
    assert not torch.equal(model.get_input_embeddings().weight,before)
