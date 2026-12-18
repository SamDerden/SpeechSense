"""Train-only neutral augmentation with provenance and conservative filtering."""
import pandas as pd
import random
import re
import hashlib

NEGATION = re.compile(r'\b(?:не|нет|ни|никогда|ничего|нельзя|без)\b',re.I)


def preserves_negation(source, value):
    # Conservative guard, not a proof of semantic equivalence.
    return sorted(NEGATION.findall(source.casefold())) == sorted(NEGATION.findall(value.casefold()))


def augment(train, technique, limit=3000, seed=42, device=-1):
    rng=random.Random(seed)
    rows_in=list(train.loc[train.sentiment==0,["row_id","text"]].itertuples(index=False,name=None))
    rng.shuffle(rows_in)
    from huggingface_hub import HfApi
    api=HfApi()
    if technique=="back_translation":
        from huggingface_hub import hf_hub_download
        from transformers import AutoModelForSeq2SeqLM, AutoTokenizer, pipeline

        names = ["Helsinki-NLP/opus-mt-ru-en", "Helsinki-NLP/opus-mt-en-ru"]
        revisions = [
            "7c84e70e05294db4fead6135d04585020413f78b",
            "3ff4dbd98515ba253f08f183e0de0b7ccf189ee3",
        ]
        digests = [
            "f73dc54675dc0da9ca6704098cadae3562f149b1f93c585f9d21c8502a760421",
            "07f5d90a45955a73412a118f0635315a28ea5a5d82522f3be008e71d452526c0",
        ]

        def load_translation(name, revision, digest):
            path = hf_hub_download(name, "model.safetensors", revision=revision)
            with open(path, "rb") as weights:
                if hashlib.file_digest(weights, "sha256").hexdigest() != digest:
                    raise RuntimeError(f"SafeTensors SHA-256 mismatch: {name}")
            return pipeline(
                "translation",
                model=AutoModelForSeq2SeqLM.from_pretrained(
                    name, revision=revision, use_safetensors=True,
                ),
                tokenizer=AutoTokenizer.from_pretrained(name, revision=revision),
                device=device,
            )

        forward, backward = (
            load_translation(*spec)
            for spec in zip(names, revisions, digests, strict=True)
        )

        def transform(t):
            return backward(forward(t,truncation=True,max_length=128)[0]["translation_text"],truncation=True,max_length=128)[0]["translation_text"]
        attempts=2
    elif technique=="contextual":
        import nlpaug.augmenter.word as naw
        from huggingface_hub import snapshot_download
        from huggingface_hub.utils import RepositoryNotFoundError
        original="distilbert-base-russian-cased"
        try:
            revision=api.model_info(original).sha
            name=original
        except RepositoryNotFoundError:
            name="DeepPavlov/rubert-base-cased"
            revision=api.model_info(name).sha
        names=[name]
        revisions=[revision]
        model_path=snapshot_download(name,revision=revision)
        aug=naw.ContextualWordEmbsAug(model_path=model_path,action="substitute",aug_min=1,aug_max=3,aug_p=.2,device="cuda" if device>=0 else "cpu")
        def transform(t):
            result=aug.augment(t)
            return result[0] if isinstance(result,list) and result else result
        attempts=1
    else:
        raise ValueError(technique)
    seen=set(train.text.str.casefold())
    rows=[]
    for source_id,t in rows_in[:limit]:
        for _ in range(attempts):
            value=transform(t)
            if not isinstance(value,str):
                continue
            value=value.strip()
            if len(value)<10 or value.casefold() in seen or not preserves_negation(t,value):
                continue
            seen.add(value.casefold())
            rows.append({"text":value,"sentiment":0,"source_row_id":source_id,"augmentation":technique,"augmentation_models":";".join(names),"augmentation_revisions":";".join(revisions)})
    if not rows:
        raise RuntimeError("No unique augmented texts after filtering")
    return pd.DataFrame(rows)
