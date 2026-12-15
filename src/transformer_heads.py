"""Custom model architecture, restored via load_model rather than AutoModelForSequenceClassification."""
import torch
from torch import nn
from transformers import AutoConfig, AutoModel, AutoModelForSequenceClassification, PreTrainedModel
from transformers.modeling_outputs import SequenceClassifierOutput

LABELS = {0: "neutral", 1: "positive", 2: "negative"}
CUSTOM = {"custom_head", "mean_pool", "multitask", "multitask_length"}


class SpeechSenseClassifier(PreTrainedModel):
    base_model_prefix = "encoder"

    def __init__(self, config):
        super().__init__(config)
        kind = config.speechsense_head
        if kind not in CUSTOM:
            raise ValueError(f"Unknown custom head: {kind}")
        self.encoder = AutoModel.from_config(config)
        h = config.hidden_size
        self.kind = kind
        if kind in ("multitask", "multitask_length"):
            self.head = nn.Linear(h, 3)
            self.auxiliary_head = nn.Linear(h, 5 if kind=="multitask_length" else 2)
        else:
            self.head = nn.Sequential(nn.Dropout(.2), nn.Linear(h*(2 if kind=="mean_pool" else 1), h), nn.GELU(), nn.Dropout(.2), nn.Linear(h,3))
        self.post_init()

    def get_input_embeddings(self):
        return self.encoder.get_input_embeddings()

    def set_input_embeddings(self, value):
        self.encoder.set_input_embeddings(value)

    def forward(self, input_ids=None, attention_mask=None, token_type_ids=None, inputs_embeds=None, labels=None, aux_labels=None):
        args = dict(input_ids=input_ids, attention_mask=attention_mask, inputs_embeds=inputs_embeds, return_dict=True)
        if token_type_ids is not None:
            args["token_type_ids"] = token_type_ids
        h = self.encoder(**args).last_hidden_state
        cls = h[:,0]
        x = cls
        if self.kind == "mean_pool":
            mask = attention_mask.unsqueeze(-1).to(h.dtype) if attention_mask is not None else torch.ones_like(h[:,:,:1])
            x = torch.cat([cls,(h*mask).sum(1)/mask.sum(1).clamp_min(1)], dim=-1)
        logits = self.head(x)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(logits, labels)
            if self.kind in ("multitask","multitask_length"):
                aux = (labels != 0).long() if self.kind == "multitask" else aux_labels
                if aux is None:
                    raise ValueError("Text-length auxiliary targets required")
                loss = loss + .3*nn.functional.cross_entropy(self.auxiliary_head(cls), aux)
        return SequenceClassifierOutput(loss=loss, logits=logits)


def make_model(name, technique, revision=None):
    config = AutoConfig.from_pretrained(name, revision=revision, num_labels=3, id2label=LABELS, label2id={v:k for k,v in LABELS.items()})
    if technique in CUSTOM:
        config.speechsense_head = technique
        model = SpeechSenseClassifier(config)
        model.encoder = AutoModel.from_pretrained(name, config=config, revision=revision)
        return model
    model = AutoModelForSequenceClassification.from_pretrained(name, config=config, revision=revision, ignore_mismatched_sizes=True)
    if name == "blanchefort/rubert-base-cased-sentiment-rusentiment":
        model.classifier.apply(model._init_weights)
    return model


def load_model(path):
    config = AutoConfig.from_pretrained(path)
    if getattr(config, "speechsense_head", None) in CUSTOM:
        return SpeechSenseClassifier.from_pretrained(path, config=config)
    return AutoModelForSequenceClassification.from_pretrained(path, config=config)
