"""SpeechSense API. No implicit public model fallback."""
from contextlib import asynccontextmanager
from dataclasses import dataclass
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Callable, Literal, Sequence
from uuid import uuid4
import asyncio
from contextvars import ContextVar
import hashlib
import logging
import json
import time
import subprocess
import wave
from datetime import datetime, timezone
import math
import os
import pickle
import re

from fastapi import FastAPI, File, UploadFile, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse, Response
from prometheus_client import CollectorRegistry, Counter, Gauge, Histogram, ProcessCollector, generate_latest, CONTENT_TYPE_LATEST
from pydantic import BaseModel
from starlette.concurrency import run_in_threadpool

LABELS = ('neutral', 'positive', 'negative')
MAX_TEXT = 10000
MAX_AUDIO = 20 * 1024 * 1024
MAX_AUDIO_SECONDS = 600
MAX_REQUEST_WAIT_SECONDS = 15
request_started = ContextVar('speechsense_request_started',default=None)
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
# Uvicorn's default config has no root handler; retain pytest caplog propagation.
if not logger.hasHandlers():
    handler = logging.StreamHandler()
    handler.setFormatter(logging.Formatter('%(message)s'))
    logger.addHandler(handler)


class TextInput(BaseModel):
    text: str


class Result(BaseModel):
    status: Literal['ok','ood','invalid_input','asr_error','model_error','service_unavailable']
    text: str | None = None
    sentiment_id: int | None = None
    sentiment: str | None = None
    confidence: float | None = None
    probabilities: dict[str, float] | None = None
    model_version: str | None = None
    input_truncated: bool | None = None
    input_token_count: int | None = None
    analyzed_token_count: int | None = None
    request_id: str


@dataclass(frozen=True)
class SentimentPrediction:
    probabilities: Sequence[float]
    input_token_count: int
    analyzed_token_count: int


@dataclass
class Runtime:
    sentiment: Callable[[str], Sequence[float] | SentimentPrediction]
    ood: Callable[[str], bool]
    model_version: str
    asr: Callable[[str], str] | None = None
    thresholds: tuple[float, float, float] = (0., 0., 0.)
    ood_reason: Callable[[str], str | None] | None = None
    ood_artifact_sha: str | None = None
    sentiment_artifact_sha: str | None = None
    ood_artifact_version: str | None = None


def clean_text(text):
    # Same text cleaning as the common dataset pipeline.
    return re.sub(r'\s+', ' ', re.sub(r'<[^>]+>|https?://\S+|www\.\S+|\S+@\S+', ' ', text[:MAX_TEXT])).strip()


def response(status, request_id, http_status=200, **kwargs):
    return JSONResponse(status_code=http_status, content=Result(status=status, request_id=request_id, **kwargs).model_dump())


def policy(probabilities, thresholds):
    p = tuple(float(x) for x in probabilities)
    t = tuple(float(x) for x in thresholds)
    if len(p)!=3 or len(t)!=3 or any(not math.isfinite(x) or not 0<=x<=1 for x in (*p,*t)) or not math.isclose(sum(p),1,abs_tol=1e-5,rel_tol=0):
        raise ValueError('Invalid probabilities or thresholds')
    # Same fallback semantics as transformer_ensemble.predict: zero-mass candidates do not win.
    eligible = [i for i in range(3) if p[i]>0 and p[i]>=t[i]]
    idx = max(eligible or range(3),key=lambda i:p[i])
    return idx, p


def classify(runtime, text, rid, stages=None, ood_reasons=None):
    if not text.strip() or len(text)>MAX_TEXT:
        return response('invalid_input',rid,422)
    cleaned=clean_text(text)
    if not cleaned:
        return response('invalid_input',rid,422)
    if runtime is None:
        return response('service_unavailable',rid,503)
    try:
        started = time.perf_counter()
        try:
            if runtime.ood_reason is not None:
                reason = runtime.ood_reason(cleaned)
                rejected = reason is not None
            else:
                rejected = runtime.ood(cleaned)
                reason = 'other' if rejected else None
            if rejected and ood_reasons is not None:
                ood_reasons.labels(reason if reason in OOD_REASON_LABELS else 'other').inc()
        finally:
            if stages is not None:
                stages.labels("ood").observe(time.perf_counter()-started)
        if rejected:
            return response('ood',rid,text=text,model_version=runtime.model_version)
        started = time.perf_counter()
        try:
            prediction = runtime.sentiment(cleaned)
            analysis = {}
            if isinstance(prediction, SentimentPrediction):
                if not 0 < prediction.analyzed_token_count <= prediction.input_token_count:
                    raise ValueError('Invalid sentiment token counts')
                analysis = dict(
                    input_truncated=prediction.analyzed_token_count < prediction.input_token_count,
                    input_token_count=prediction.input_token_count,
                    analyzed_token_count=prediction.analyzed_token_count,
                )
                probabilities = prediction.probabilities
            else:
                probabilities = prediction
            idx,p=policy(probabilities,runtime.thresholds)
        finally:
            if stages is not None:
                stages.labels("sentiment").observe(time.perf_counter()-started)
        return response('ok',rid,text=text,sentiment_id=idx,sentiment=LABELS[idx],confidence=p[idx],probabilities=dict(zip(LABELS,p)),model_version=runtime.model_version,**analysis)
    except Exception:
        logger.warning('Inference failed; request_id=%s',rid)
        return response('model_error',rid,500)


def verify_model_manifest(directory, expected_sha, version=None, kind='sentiment'):
    """The outer digest is provided through trusted deployment configuration."""
    directory=Path(directory).resolve()
    manifest=directory/"manifest.json"
    if not manifest.is_file() or manifest.is_symlink() or not re.fullmatch(r"[a-f0-9]{64}",expected_sha or ""):
        raise ValueError("Trusted model manifest required")
    raw=manifest.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=expected_sha:
        raise ValueError("Model manifest checksum mismatch")
    info=json.loads(raw)
    if kind=="sentiment":
        if info.get("model_version")!=version or info.get("format")!="hf" or info.get("label_mapping")!={"0":"neutral","1":"positive","2":"negative"}:
            raise ValueError("Incompatible model manifest")
    elif kind=="asr":
        if info.get("format")!="whisper" or not info.get("model_version"):
            raise ValueError("Incompatible ASR manifest")
    else:
        raise ValueError("Unknown model bundle kind")
    files=info.get("files")
    if not isinstance(files,dict) or not files:
        raise ValueError("Missing model artifact hashes")
    actual=set()
    for path in directory.rglob("*"):
        if path.is_symlink():
            raise ValueError("Symlinks not allowed in model bundle")
        if path.is_file() and path!=manifest:
            actual.add(path.relative_to(directory).as_posix())
    if set(files)!=actual or "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise ValueError("Incomplete or unexpected model files")
    if any(name.endswith((".bin",".pt",".pth",".pkl",".joblib")) for name in files):
        raise ValueError("Unsafe model serialization")
    for name,digest in files.items():
        path=directory/name
        if not path.resolve().is_relative_to(directory) or not re.fullmatch(r"[a-f0-9]{64}",digest or ""):
            raise ValueError("Invalid artifact path or digest")
        with path.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()!=digest:
                raise ValueError("Model file checksum mismatch")
    if kind=="asr": return info['model_version']
    thresholds=tuple(info.get("decision_policy",{}).get("thresholds",()))
    policy((1.,0.,0.),thresholds)
    return thresholds


def audio_format(header):
    if header.startswith(b"OggS"): return "ogg"
    if header.startswith(b"RIFF") and header[8:12]==b"WAVE": return "wav"
    if header.startswith(b"fLaC"): return "flac"
    if header.startswith(b"ID3") or (len(header)>=2 and header[0]==255 and header[1]&224==224): return "mp3"
    if header[4:8]==b"ftyp": return "mov"
    raise ValueError("Unsupported audio format")


def decode_audio(path, output, max_seconds=MAX_AUDIO_SECONDS):
    """Bounded local audio decoding, no network/playlist demuxers."""
    path,output=Path(path),Path(output)
    with path.open("rb") as stream:
        fmt=audio_format(stream.read(16))
    base=["-v","error","-protocol_whitelist","file,pipe","-f",fmt]
    probe=subprocess.run(["ffprobe",*base,"-select_streams","a:0","-show_entries","stream=codec_type:format=duration","-of","json",str(path)],capture_output=True,timeout=15,check=True)
    meta=json.loads(probe.stdout)
    if not meta.get("streams"): raise ValueError("Audio stream missing")
    duration=float(meta["format"]["duration"])
    if not math.isfinite(duration) or not 0<duration<=max_seconds: raise ValueError("Invalid audio duration")
    subprocess.run(["ffmpeg","-nostdin",*base,"-i",str(path),"-map","0:a:0","-vn","-ac","1","-ar","16000","-t",str(max_seconds+1),"-c:a","pcm_s16le","-f","wav","-y",str(output)],capture_output=True,timeout=30,check=True)
    with wave.open(str(output),"rb") as f:
        decoded=f.getnframes()/f.getframerate()
        if not 0<decoded<=max_seconds or f.getnchannels()!=1 or f.getframerate()!=16000:
            raise ValueError("Decoded audio exceeds limits")
    return output


OOD_RULE_KEYS = {"min_tokens","min_avg_token_len","min_word_ratio","min_coverage",
                 "max_latin_ratio","max_cyr_min","max_caps_ratio","max_punct_ratio",
                 "min_confidence","max_entropy"}


def validate_ood_rules(rules, vocabulary):
    if not isinstance(rules,dict) or not OOD_RULE_KEYS.issubset(rules):
        raise ValueError("Missing OOD rules from the evaluated cascade")
    if any(not isinstance(rules[k],(int,float)) or not math.isfinite(rules[k]) or rules[k]<0 for k in OOD_RULE_KEYS):
        raise ValueError("Invalid OOD rules")
    if not isinstance(vocabulary,(set,frozenset,list,tuple)) or not vocabulary or not all(isinstance(w,str) for w in vocabulary):
        raise ValueError("Invalid OOD vocabulary")
    return dict(rules),frozenset(w.lower() for w in vocabulary)


def ood_rule_reason(text,rules,vocabulary):
    """The pre-classification rule layer of notebook 07; confidence/entropy are
    not applied because the accepted cascade was evaluated without probabilities."""
    raw=str(text).split()
    tokens=re.findall(r"[a-zA-Zа-яёА-ЯЁ]+",str(text).lower())
    if len(raw)<rules["min_tokens"]: return "too_short"
    if len(tokens)<rules["min_tokens"]: return "too_few_word_tokens"
    if sum(map(len,tokens))/len(tokens)<rules["min_avg_token_len"]: return "too_short_tokens"
    if len(tokens)/len(raw)<rules["min_word_ratio"]: return "mostly_non_words"
    cyr=sum(any("\u0400"<=c<="\u04ff" for c in t) for t in tokens)/len(tokens)
    lat=sum(any("a"<=c<="z" for c in t) for t in tokens)/len(tokens)
    if lat>rules["max_latin_ratio"] and cyr<rules["max_cyr_min"]: return "mostly_latin"
    letters=[c for c in str(text) if c.isalpha()]
    if letters and sum(c.isupper() for c in letters)/len(letters)>rules["max_caps_ratio"]: return "spam_caps"
    if text and sum(not c.isalnum() and not c.isspace() for c in text)/len(text)>rules["max_punct_ratio"]: return "spam_punctuation"
    if sum(t in vocabulary for t in tokens)/len(tokens)<rules["min_coverage"]: return "low_vocab_coverage"
    return None


OOD_REASON_LABELS = frozenset({
    'too_short','too_few_word_tokens','too_short_tokens','mostly_non_words',
    'mostly_latin','spam_caps','spam_punctuation','low_vocab_coverage','model',
    'no_words','code_pattern','foreign_or_translit','fragmented_letters',
    'promotional_spam','unknown_fragment','model_and_low_coverage','model_and_nonwords',
})

def load_ood_component(path, digest, artifact_format='legacy-pickle'):
    """Only trusted explicit artifacts; research JSON cannot activate in production."""
    if artifact_format == 'portable-v1':
        from src.ood_portable import PortableOOD
        artifact = PortableOOD.load(path, digest)
        if not artifact.production_eligible:
            raise ValueError('Research OOD artifact has no production approval')
        return artifact.reason
    if artifact_format != 'legacy-pickle':
        raise ValueError('Unsupported OOD format')
    from src.ood_portable import verified_artifact_bytes
    payload=verified_artifact_bytes(path,digest)
    artifact=pickle.loads(payload)
    vec,clf=artifact['vec_ood'],artifact['ood_clf']
    if list(clf.classes_)!=[0,1] or clf.coef_.shape!=(1,len(vec.vocabulary_)):
        raise ValueError('Invalid OOD label order or dimensions')
    rules,vocabulary=validate_ood_rules(artifact.get('rules'),artifact.get('itos_set'))
    threshold=float(artifact['threshold'])
    if not math.isfinite(threshold) or not 0<=threshold<=1:
        raise ValueError('Invalid OOD threshold')
    def reason(text):
        rule=ood_rule_reason(text,rules,vocabulary)
        if rule is not None: return rule
        p=float(clf.predict_proba(vec.transform([text]))[0,1])
        if not math.isfinite(p) or not 0<=p<=1: raise ValueError('Invalid OOD probability')
        return 'model' if p>threshold else None
    return reason

def tokenize_sentiment_input(tokenizer, text, max_length):
    # Count the actual cleaned/tokenized input, including model-specific specials.
    # This is not a character/word estimate and does not change model encoding.
    original = tokenizer(text, truncation=False, add_special_tokens=True, verbose=False,
                         return_attention_mask=False, return_token_type_ids=False)['input_ids']
    inputs = tokenizer(text, return_tensors='pt', truncation=True, max_length=max_length,
                       add_special_tokens=True)
    return inputs, len(original), int(inputs['input_ids'].shape[-1])


def load_runtime(ood_loader=None):
    model_dir=os.environ.get('SPEECHSENSE_MODEL_DIR')
    ood_path=os.environ.get('SPEECHSENSE_OOD_PATH')
    ood_sha=os.environ.get('SPEECHSENSE_OOD_SHA256')
    version=os.environ.get('SPEECHSENSE_MODEL_VERSION')
    model_sha=os.environ.get('SPEECHSENSE_MODEL_MANIFEST_SHA256')
    if not all((model_dir,ood_path,ood_sha,version,model_sha)):
        return None
    if not Path(model_dir).is_dir() or not Path(ood_path).is_file():
        return None
    thresholds=verify_model_manifest(model_dir,model_sha,version)
    loader = load_ood_component if ood_loader is None else ood_loader
    ood_format=os.environ.get('SPEECHSENSE_OOD_FORMAT','legacy-pickle')
    reason=loader(ood_path,ood_sha,ood_format)
    import torch
    from transformers import AutoConfig, AutoTokenizer, AutoModelForSequenceClassification
    cfg=AutoConfig.from_pretrained(model_dir,local_files_only=True)
    if cfg.num_labels!=3 or tuple(cfg.id2label[i].lower() for i in range(3))!=LABELS:
        raise ValueError('Invalid model label order')
    if getattr(cfg,'speechsense_head',None):
        from src.transformer_heads import load_model
        model=load_model(model_dir)
    else:
        model=AutoModelForSequenceClassification.from_pretrained(model_dir,local_files_only=True,use_safetensors=True)
    tokenizer=AutoTokenizer.from_pretrained(model_dir,local_files_only=True)
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.to(device).eval()
    max_length=int(os.environ.get('SPEECHSENSE_MAX_LENGTH','128'))
    if not 1+tokenizer.num_special_tokens_to_add(pair=False)<=max_length<=int(getattr(cfg,'max_position_embeddings',512)):
        raise ValueError('Invalid token limit')
    def sentiment(text):
        inputs, input_tokens, analyzed_tokens = tokenize_sentiment_input(tokenizer, text, max_length)
        with torch.inference_mode():
            probabilities = model(**{k:v.to(device) for k,v in inputs.items()}).logits.float().softmax(-1)[0].cpu().tolist()
        return SentimentPrediction(probabilities, input_tokens, analyzed_tokens)
    def ood(text):
        return reason(text) is not None
    return Runtime(sentiment,ood,version,None,thresholds,reason,ood_sha,
                   model_sha,f'{ood_format}-{ood_sha[:12]}')


def load_asr(*, demo_repeat_guard=False):
    """Load independently; an explicitly selected CPU backend is never silently replaced."""
    directory=os.environ.get('SPEECHSENSE_ASR_DIR')
    digest=os.environ.get('SPEECHSENSE_ASR_MANIFEST_SHA256')
    if not directory or not digest or not Path(directory).is_dir():
        return None
    import numpy as np
    backend=os.environ.get('SPEECHSENSE_ASR_BACKEND','hf')
    if backend=='ct2-int8':
        from server.asr_cpu import load_cpu_asr
        options = {'demo_repeat_guard': True} if demo_repeat_guard else {}
        recognize=load_cpu_asr(directory,digest,os.environ.get('SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256'),threads=1,**options)
        asr_version='whisper-small-973afd2-ct2-int8'
    elif backend=='hf':
        asr_version=verify_model_manifest(directory,digest,kind='asr')
        import torch
        from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor, pipeline
        device=0 if torch.cuda.is_available() else -1
        model=AutoModelForSpeechSeq2Seq.from_pretrained(
            directory,local_files_only=True,use_safetensors=True,trust_remote_code=False).eval()
        processor=AutoProcessor.from_pretrained(directory,local_files_only=True,trust_remote_code=False)
        recognizer=pipeline('automatic-speech-recognition',model=model,
            tokenizer=processor.tokenizer,feature_extractor=processor.feature_extractor,
            device=device,chunk_length_s=30)
        def recognize(samples):
            return recognizer({'raw':samples,'sampling_rate':16000},
                generate_kwargs={'language':'russian','task':'transcribe'})['text'].strip()
    else:
        raise ValueError('Unsupported ASR backend')
    def asr(path):
        with TemporaryDirectory(prefix='speechsense-decoded-') as tmp:
            decoded=decode_audio(path,Path(tmp)/'decoded.wav')
            with wave.open(str(decoded),'rb') as audio:
                samples=np.frombuffer(audio.readframes(audio.getnframes()),dtype='<i2').astype(np.float32)/32768
            return recognize(samples)
    asr.loaded_identity=(asr_version,digest)
    return asr


def audio_signature(header):
    try:
        audio_format(header)
        return True
    except ValueError:
        return False


LATENCY_BUCKETS = (.005,.01,.025,.05,.1,.25,.5,1,2.5,5,10,20,30,60,120,180,300)


def create_app(runtime=None, *, runtime_loader=None, asr_loader=None, voice_guard=None):
    registry = CollectorRegistry()
    ProcessCollector(registry=registry)
    requests = Counter("speechsense_requests", "HTTP requests", ["route", "code"], registry=registry)
    outcomes = Counter("speechsense_predictions", "Prediction outcomes", ["status", "sentiment"], registry=registry)
    ood_reasons = Counter("speechsense_ood_rejections", "OOD rejection counts by fixed reason", ["reason"], registry=registry)
    latency = Histogram("speechsense_request_seconds", "Request latency", ["route"], buckets=LATENCY_BUCKETS, registry=registry)
    stages = Histogram("speechsense_stage_seconds", "Inference stage latency", ["stage"], buckets=LATENCY_BUCKETS, registry=registry)
    startup = Histogram("speechsense_startup_seconds", "App startup through model loading", buckets=LATENCY_BUCKETS, registry=registry)
    loaded_info = Gauge("speechsense_loaded_artifact_info", "Verified and loaded model artifact", ["kind","version","sha256"], registry=registry)
    confidence = Histogram("speechsense_confidence", "Chosen-class probability", buckets=(.1,.2,.3,.4,.5,.6,.7,.8,.9,1), registry=registry)
    length = Histogram("speechsense_text_length", "Input text length in characters", buckets=(10,50,100,200,500,1000,5000,10000), registry=registry)
    active = Gauge("speechsense_active_requests", "In-flight prediction requests", registry=registry)
    readiness = Gauge("speechsense_model_ready", "Model readiness", ["kind"], registry=registry)
    model_info = Gauge("speechsense_model_info","Loaded model version",["version"],registry=registry)
    ood_info = Gauge("speechsense_ood_artifact_info","Loaded OOD artifact digest",["sha256"],registry=registry)
    def report_identity(kind, version, digest):
        # Never use paths, input, env dumps, exception bodies or unbounded labels.
        if (isinstance(version,str) and re.fullmatch(r"[a-zA-Z0-9._:-]{1,100}",version)
                and isinstance(digest,str) and re.fullmatch(r"[a-f0-9]{64}",digest)):
            loaded_info.labels(kind,version,digest).set(1)

    def recorded(result):
        body = json.loads(result.body)
        outcomes.labels(body["status"], body["sentiment"] or "none").inc()
        if body["status"] == "ok":
            confidence.observe(body["confidence"])
        if body["text"] is not None:
            length.observe(len(body["text"]))
        start=request_started.get()
        logger.info(json.dumps({"timestamp":datetime.now(timezone.utc).isoformat(),"level":"INFO","service":"speechsense","request_id":body["request_id"],"status":body["status"],"model_version":body["model_version"],"duration_seconds":time.perf_counter()-start if start is not None else None,"error_category":body["status"] if body["status"] not in ('ok','ood') else None}))
        return result
    @asynccontextmanager
    async def lifespan(app):
        init_started=time.perf_counter()
        app.state.lock=asyncio.Lock()
        try:
            loader = load_runtime if runtime_loader is None else runtime_loader
            app.state.runtime=runtime if runtime is not None else await run_in_threadpool(loader)
        except Exception:
            logger.warning('Model initialization failed; service not ready')
            app.state.runtime=None
        r = app.state.runtime
        app.state.asr=r.asr if r is not None else None
        if runtime is None:
            try:
                asr_factory = load_asr if asr_loader is None else asr_loader
                app.state.asr=await run_in_threadpool(asr_factory)
            except Exception:
                logger.warning('ASR artifact initialization failed; audio unavailable')
        app.state.asr_only_enabled=os.environ.get('SPEECHSENSE_ASR_ONLY_ENABLED','0')=='1'
        readiness.labels("ood").set(int(r is not None))
        if r is not None and r.ood_artifact_sha is not None:
            ood_info.labels(r.ood_artifact_sha).set(1)
        readiness.labels("text").set(int(r is not None))
        readiness.labels("asr").set(int(app.state.asr is not None))
        readiness.labels("audio").set(int(r is not None and app.state.asr is not None))
        if r is not None:
            model_info.labels(r.model_version).set(1)
            report_identity("sentiment",r.model_version,r.sentiment_artifact_sha)
            report_identity("ood",r.ood_artifact_version,r.ood_artifact_sha)
        asr_identity=getattr(app.state.asr,'loaded_identity',None)
        if asr_identity:
            report_identity("asr",*asr_identity)
        startup.observe(time.perf_counter()-init_started)
        yield
    app=FastAPI(title='SpeechSense',version='1.0',lifespan=lifespan)
    @app.middleware("http")
    async def monitor(request: Request, call_next):
        route = request.url.path
        if route not in {"/v1/predict/text", "/v1/predict/audio", "/predict"}:
            return await call_next(request)
        started = time.perf_counter()
        size=request.headers.get('content-length')
        if size is None or request.headers.get('transfer-encoding'):
            requests.labels(route,'411').inc()
            latency.labels(route).observe(time.perf_counter()-started)
            return recorded(response('invalid_input',uuid4().hex,411))
        cap=65536 if route=='/v1/predict/text' else MAX_AUDIO+65536
        if size is not None:
            try:
                if int(size)>cap or int(size)<0:
                    requests.labels(route,'413').inc()
                    latency.labels(route).observe(time.perf_counter()-started)
                    return recorded(response('invalid_input',uuid4().hex,413))
            except ValueError:
                requests.labels(route,'422').inc()
                return recorded(response('invalid_input',uuid4().hex,422))
        active.inc()
        token=request_started.set(started)
        code = 500
        try:
            result = await call_next(request)
            code = result.status_code
            return result
        finally:
            requests.labels(route, str(code)).inc()
            latency.labels(route).observe(time.perf_counter()-started)
            active.dec()
            request_started.reset(token)
    @app.get("/metrics", include_in_schema=False)
    def metrics():
        return Response(generate_latest(registry), media_type=CONTENT_TYPE_LATEST)
    @app.exception_handler(RequestValidationError)
    async def validation_error(request: Request, exc: RequestValidationError):
        return recorded(response('invalid_input',uuid4().hex,422))
    @app.get('/health')
    def health():
        return {'status':'ok'}
    @app.get('/ready')
    def ready():
        r=app.state.runtime
        asr_ready=app.state.asr is not None
        ready=r is not None and asr_ready
        return JSONResponse(status_code=200 if ready else 503,content={'ready':ready,
            'text_ready':r is not None,'audio_ready':ready,'asr_ready':asr_ready,
            'asr_only_available':r is None and asr_ready and app.state.asr_only_enabled})
    @app.post('/v1/predict/text',response_model=Result)
    async def predict_text(data:TextInput):
        rid=uuid4().hex
        try:
            await asyncio.wait_for(app.state.lock.acquire(),timeout=MAX_REQUEST_WAIT_SECONDS)
        except asyncio.TimeoutError:
            return recorded(response('service_unavailable',rid,503))
        try:
            return recorded(await run_in_threadpool(classify,app.state.runtime,data.text,rid,stages,ood_reasons))
        finally:
            app.state.lock.release()
    @app.post('/predict',response_model=Result)
    @app.post('/v1/predict/audio',response_model=Result)
    async def predict_audio(file:UploadFile=File(...)):
        rid=uuid4().hex
        try:
            data=await file.read(MAX_AUDIO+1)
            if not data or len(data)>MAX_AUDIO or not audio_signature(data[:16]):
                return recorded(response('invalid_input',rid,413 if len(data)>MAX_AUDIO else 422))
            r=app.state.runtime
            asr=app.state.asr
            if asr is None or (r is None and not app.state.asr_only_enabled):
                return recorded(response('service_unavailable',rid,503))
            with TemporaryDirectory(prefix='speechsense-') as tmp:
                path=Path(tmp)/'input.audio'
                path.write_bytes(data)
                try:
                    await asyncio.wait_for(app.state.lock.acquire(),timeout=MAX_REQUEST_WAIT_SECONDS)
                except asyncio.TimeoutError:
                    return recorded(response('service_unavailable',rid,503))
                try:
                    started = time.perf_counter()
                    try:
                        text=await run_in_threadpool(asr,str(path))
                    except Exception:
                        return recorded(response('asr_error',rid,422))
                    finally:
                        stages.labels('asr').observe(time.perf_counter()-started)
                    if not isinstance(text,str) or not text.strip():
                        return recorded(response('asr_error',rid,422))
                    if voice_guard is not None:
                        disposition = voice_guard(text)
                        if disposition == 'asr_error':
                            return recorded(response('asr_error',rid,422))
                        if disposition == 'ood':
                            ood_reasons.labels('other').inc()
                            return recorded(response('ood',rid,text=text[:MAX_TEXT],model_version=r.model_version if r is not None else None))
                    if r is None:
                        return recorded(response('service_unavailable',rid,503,text=text[:MAX_TEXT]))
                    return recorded(await run_in_threadpool(classify,r,text,rid,stages,ood_reasons))
                finally:
                    app.state.lock.release()
        finally:
            await file.close()
    return app


app=create_app()
