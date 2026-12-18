import pytest
from pathlib import Path
from fastapi.testclient import TestClient
from server.app import Runtime,create_app,MAX_AUDIO


def runtime(asr=None):
    return Runtime(lambda text:(.4,.5,.1),lambda text:text=='off topic','contract-test',asr,(.3,.6,.3))


def test_missing_model():
    with TestClient(create_app()) as c:
        assert c.get('/health').status_code==200
        assert c.get('/ready').status_code==503
        r=c.post('/v1/predict/text',json={'text':'Спасибо за заказ'})
        assert r.status_code==503 and r.json()['probabilities'] is None


def test_three_class_threshold_and_ood():
    with TestClient(create_app(runtime())) as c:
        d=c.post('/v1/predict/text',json={'text':'Спасибо за заказ'}).json()
        assert d['status']=='ok' and d['sentiment_id']==0 and d['sentiment']=='neutral' and d['confidence']==.4
        assert d['probabilities']=={'neutral':.4,'positive':.5,'negative':.1}
        d=c.post('/v1/predict/text',json={'text':'off topic'}).json()
        assert d['status']=='ood' and d['sentiment_id'] is None and d['probabilities'] is None


def test_invalid_text():
    with TestClient(create_app(runtime())) as c:
        for data in ({},{'text':'  '},{'text':'<b></b>'},{'text':'x'*10001}):
            r=c.post('/v1/predict/text',json=data)
            assert r.status_code==422 and r.json()['status']=='invalid_input'


def test_audio_contract_and_cleanup():
    paths=[]
    def asr(path):
        paths.append(path)
        assert Path(path).read_bytes()==b'OggSsample'
        return 'Спасибо за заказ'
    with TestClient(create_app(runtime(asr))) as c:
        assert c.get('/ready').status_code==200
        r=c.post('/predict',files={'file':('../../a.ogg',b'OggSsample','audio/ogg')})
        assert r.status_code==200 and r.json()['status']=='ok'
        assert not Path(paths[0]).exists()
        r=c.post('/v1/predict/audio',files={'file':('a.ogg',b'bad','audio/ogg')})
        assert r.status_code==422 and r.json()['status']=='invalid_input'
        r=c.post('/v1/predict/audio',files={'file':('a.ogg',b'OggS'+b'x'*MAX_AUDIO,'audio/ogg')})
        assert r.status_code==413


def test_asr_failure_and_no_asr():
    def broken(path): raise ValueError('test')
    for r,code,state in ((runtime(broken),422,'asr_error'),(runtime(),503,'service_unavailable')):
        with TestClient(create_app(r)) as c:
            d=c.post('/predict',files={'file':('a.ogg',b'OggSsample','audio/ogg')})
            assert d.status_code==code and d.json()['status']==state


def test_invalid_model_output():
    r=Runtime(lambda t:(.5,.5,.5),lambda t:False,'test')
    with TestClient(create_app(r)) as c:
        d=c.post('/v1/predict/text',json={'text':'Спасибо за заказ'})
        assert d.status_code==500 and d.json()['status']=='model_error' and d.json()['probabilities'] is None


def test_existing_bot_rendering():
    from telegram_bot.bot import render_result
    with TestClient(create_app(runtime())) as c:
        result=c.post('/v1/predict/text',json={'text':'Спасибо [за] *заказ*'}).json()
    reply=render_result(result)
    assert 'Нейтральная: 40.0%' in reply and 'Позитивная: 50.0%' in reply and 'Негативная: 10.0%' in reply
    assert 'Тональность: Нейтральная' in reply
    assert 'Спасибо [за] *заказ*' in reply
    assert 'недоступен' in render_result({'status':'service_unavailable'})
    assert 'Ошибка модели' in render_result({'status':'ok','sentiment':'positive','probabilities':{'positive':1}})


def test_prometheus_metrics():
    with TestClient(create_app(runtime(lambda path:'Спасибо'))) as c:
        c.post('/v1/predict/text',json={'text':'Спасибо за заказ'})
        c.post('/v1/predict/text',json={'text':'off topic'})
        c.post('/v1/predict/audio',files={'file':('a.ogg',b'OggSsample','audio/ogg')})
        c.post('/v1/predict/text',json={})
        metrics=c.get('/metrics').text
        assert 'speechsense_requests_total{code="200",route="/v1/predict/text"} 2.0' in metrics
        assert 'speechsense_predictions_total{sentiment="none",status="ood"} 1.0' in metrics
        assert 'speechsense_predictions_total{sentiment="neutral",status="ok"} 2.0' in metrics
        assert 'speechsense_stage_seconds_count{stage="asr"} 1.0' in metrics
        assert 'speechsense_model_ready{kind="audio"} 1.0' in metrics
        assert 'speechsense_active_requests 0.0' in metrics
        assert 'Спасибо' not in metrics and 'off topic' not in metrics


def test_policy_zero_mass_fallback():
    from server.app import policy
    assert policy((.6,.4,0.),(.7,.5,0.))[0]==0
    assert policy((.4,.5,.1),(.3,.6,.3))[0]==0


def test_trusted_model_manifest(tmp_path):
    import json,hashlib,pytest
    from server.app import verify_model_manifest
    (tmp_path/"config.json").write_text("{}")
    (tmp_path/"model.safetensors").write_bytes(b"fixture, not a trained model")
    files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.iterdir()}
    manifest={"format":"hf","model_version":"test","label_mapping":{"0":"neutral","1":"positive","2":"negative"},"decision_policy":{"thresholds":[.3,.6,.3]},"files":files}
    path=tmp_path/"manifest.json"
    path.write_text(json.dumps(manifest))
    sha=hashlib.sha256(path.read_bytes()).hexdigest()
    assert verify_model_manifest(tmp_path,sha,"test")==(.3,.6,.3)
    with pytest.raises(ValueError,match="checksum"):
        verify_model_manifest(tmp_path,"0"*64,"test")
    with pytest.raises(ValueError,match="Incompatible"):
        verify_model_manifest(tmp_path,sha,"another-version")
    (tmp_path/"model.safetensors").write_bytes(b"changed")
    with pytest.raises(ValueError,match="checksum"):
        verify_model_manifest(tmp_path,sha,"test")


def test_actual_ffmpeg_decode_and_duration(tmp_path):
    import wave,shutil,pytest
    from server.app import decode_audio
    if not shutil.which("ffmpeg") or not shutil.which("ffprobe"):
        pytest.fail("FFmpeg/FFprobe required for audio safety integration test")
    original=tmp_path/"input.wav"
    with wave.open(str(original),"wb") as f:
        f.setnchannels(2)
        f.setsampwidth(2)
        f.setframerate(8000)
        f.writeframes(b"\x00\x00\x00\x00"*8000)
    target=tmp_path/"output.wav"
    decode_audio(original,target,max_seconds=2)
    with wave.open(str(target),"rb") as f:
        assert f.getframerate()==16000 and f.getnchannels()==1
        assert .99<=f.getnframes()/f.getframerate()<=1.01
    with pytest.raises(ValueError,match="duration"):
        decode_audio(original,target,max_seconds=.5)
    bad=tmp_path/"bad.ogg"
    bad.write_bytes(b"OggS"+"x".encode()*32)
    with pytest.raises(Exception):
        decode_audio(bad,target)


def test_request_content_length_limit():
    with TestClient(create_app(runtime())) as c:
        r=c.post("/v1/predict/text",json={"text":"x"*70000})
        assert r.status_code==413 and r.json()["status"]=="invalid_input"


def test_evaluated_ood_rule_layer():
    from server.app import ood_rule_reason,validate_ood_rules
    rules={"min_tokens":3,"min_avg_token_len":2.,"min_word_ratio":.5,"min_coverage":.5,"max_latin_ratio":.5,"max_cyr_min":.3,"max_caps_ratio":.6,"max_punct_ratio":.25,"min_confidence":.55,"max_entropy":1.}
    rules,vocab=validate_ood_rules(rules,{"хороший","товар","всё","понравилось","плохой","качество"})
    assert ood_rule_reason("Хороший товар, всё понравилось",rules,vocab) is None
    assert ood_rule_reason("ок",rules,vocab)=="too_short"
    assert ood_rule_reason("This is an English review",rules,vocab)=="mostly_latin"
    assert ood_rule_reason("ХОРОШИЙ ТОВАР ВСЁ ПОНРАВИЛОСЬ",rules,vocab)=="spam_caps"
    assert ood_rule_reason("Совершенно неизвестное сочетание слов",rules,vocab)=="low_vocab_coverage"


def test_chunked_prediction_request_is_rejected():
    with TestClient(create_app(runtime())) as c:
        r=c.post("/v1/predict/text",headers={"transfer-encoding":"chunked","content-type":"application/json"},content=iter([b'{"text":"',b'test"}']))
        assert r.status_code==411 and r.json()["status"]=="invalid_input"


def test_model_version_metric_and_safe_log(caplog):
    import logging,json
    with caplog.at_level(logging.INFO,logger="server.app"):
        with TestClient(create_app(runtime())) as c:
            r=c.post("/v1/predict/text",json={"text":"Секретный тестовый текст"})
            assert r.status_code==200
            assert 'speechsense_model_info{version="contract-test"} 1.0' in c.get("/metrics").text
    logs=[json.loads(r.message) for r in caplog.records if r.name=="server.app" and r.message.startswith("{")]
    assert logs and logs[-1]["duration_seconds"]>=0
    assert "Секретный тестовый текст" not in caplog.text


def test_ood_transcript_and_no_fictitious_probabilities():
    from telegram_bot import bot
    reply=bot.render_result({'status':'ood','text':'Распознанное сообщение','probabilities':None})
    assert 'Распознанное сообщение' in reply and 'вне целевого домена' in reply
    assert 'Уверенность' not in reply and 'Тональность:' not in reply


def test_bot_reply_utf16_limit_and_invalid_response():
    from telegram_bot import bot
    data={'status':'ok','text':'😀'*4000,'sentiment':'positive','sentiment_id':1,'confidence':.7,'probabilities':{'neutral':.2,'positive':.7,'negative':.1}}
    reply=bot.render_result(data)
    assert len(reply.encode('utf-16-le'))//2<=4096 and '[сокращено]' in reply
    assert 'Позитивная: 70.0%' in reply
    for bad in (None,{'status':[]},{**data,'sentiment':[]}):
        assert bot.render_result(bad)==bot.ERRORS['model_error']


def test_audio_download_buffer_is_bounded(monkeypatch):
    import pytest
    from telegram_bot import bot
    monkeypatch.setattr(bot,'MAX_AUDIO',8)
    with bot.LimitedAudioBuffer() as buffer:
        assert buffer.write(b'1234')==4
        assert buffer.write(b'5678')==4
        with pytest.raises(bot.AudioTooLarge): buffer.write(b'9')
        assert buffer.getvalue()==b'12345678'


def test_independent_asr_is_not_implicit_demo(monkeypatch):
    import importlib
    from telegram_bot.bot import render_result
    module=importlib.import_module('server.app')
    monkeypatch.setattr(module,'load_runtime',lambda:None)
    monkeypatch.setattr(module,'load_asr',lambda:lambda path:'Проверочная расшифровка')
    monkeypatch.delenv('SPEECHSENSE_ASR_ONLY_ENABLED',raising=False)
    with TestClient(create_app()) as c:
        ready=c.get('/ready')
        assert ready.status_code==503 and ready.json()['asr_ready'] is True
        assert ready.json()['asr_only_available'] is False
        result=c.post('/v1/predict/audio',files={'file':('a.ogg',b'OggSsample','audio/ogg')})
        assert result.status_code==503 and result.json()['text'] is None
    monkeypatch.setenv('SPEECHSENSE_ASR_ONLY_ENABLED','1')
    with TestClient(create_app()) as c:
        ready=c.get('/ready')
        assert ready.status_code==503 and ready.json()['asr_only_available'] is True
        assert not ready.json()['audio_ready'] and not ready.json()['text_ready']
        result=c.post('/v1/predict/audio',files={'file':('a.ogg',b'OggSsample','audio/ogg')})
        d=result.json()
        assert result.status_code==503 and d['text']=='Проверочная расшифровка'
        assert d['probabilities'] is None and d['sentiment'] is None and d['confidence'] is None
        reply=render_result(d)
        assert 'Проверочная расшифровка' in reply and 'Тональность временно недоступна' in reply
        assert c.post('/v1/predict/text',json={'text':'Спасибо'}).status_code==503
        assert 'speechsense_model_ready{kind="asr"} 1.0' in c.get('/metrics').text


def test_bot_serial_queue_and_capacity():
    import asyncio
    from telegram_bot.bot import RequestQueue, QueueFull, AUDIO_REQUEST_TIMEOUT
    async def scenario():
        q = RequestQueue(capacity=2)
        release = asyncio.Event()
        first_started = asyncio.Event()
        second_notified = asyncio.Event()
        order = []
        async def first():
            async with q.slot():
                order.append('first')
                first_started.set()
                await release.wait()
        async def notify(waiting):
            assert waiting
            second_notified.set()
        async def second():
            async with q.slot(notify):
                order.append('second')
        a = asyncio.create_task(first())
        await first_started.wait()
        b = asyncio.create_task(second())
        await second_notified.wait()
        assert order == ['first'] and q.pending == 2
        with pytest.raises(QueueFull):
            async with q.slot():
                raise AssertionError('queue admitted excess work')
        release.set()
        await asyncio.gather(a,b)
        assert order == ['first','second'] and q.pending == 0
        async with q.slot():
            assert q.pending == 1
        assert q.pending == 0
    asyncio.run(scenario())
    assert AUDIO_REQUEST_TIMEOUT > 120


def test_bot_queue_releases_on_cancel_and_notify_failure():
    import asyncio
    from telegram_bot.bot import RequestQueue
    async def scenario():
        q = RequestQueue(capacity=2)
        async def broken(waiting):
            raise RuntimeError('notification failed')
        with pytest.raises(RuntimeError):
            async with q.slot(broken):
                pass
        assert q.pending == 0
        waiting = asyncio.Event()
        async def notify(_):
            waiting.set()
        async def task():
            async with q.slot(notify):
                raise AssertionError('cancelled waiter entered')
        async with q.slot():
            other=asyncio.create_task(task())
            await waiting.wait()
            other.cancel()
            with pytest.raises(asyncio.CancelledError):
                await other
            assert q.pending == 1
        assert q.pending == 0
    asyncio.run(scenario())


def test_bot_queue_preserves_order_when_first_notification_is_slow():
    import asyncio
    from telegram_bot.bot import RequestQueue
    async def scenario():
        q = RequestQueue()
        first_notifying = asyncio.Event()
        release = asyncio.Event()
        second_notifying = asyncio.Event()
        order=[]
        async def first_notify(waiting):
            assert not waiting
            first_notifying.set()
            await release.wait()
        async def second_notify(waiting):
            assert waiting
            second_notifying.set()
        async def worker(name,notify):
            async with q.slot(notify):
                order.append(name)
        a=asyncio.create_task(worker('first',first_notify))
        await first_notifying.wait()
        b=asyncio.create_task(worker('second',second_notify))
        await second_notifying.wait()
        assert order == []
        release.set()
        await asyncio.gather(a,b)
        assert order == ['first','second'] and q.pending == 0
    asyncio.run(scenario())


def test_progress_is_replaced_and_fallback_cleans_up():
    import asyncio
    from telegram_bot.bot import finish_progress, audio_request_timeout
    async def scenario():
        events=[]
        class Message:
            async def reply(self,text): events.append(('reply',text))
        class Progress:
            async def edit_text(self,text): events.append(('edit',text))
            async def delete(self): events.append(('delete',None))
        class Broken(Progress):
            async def edit_text(self,text): raise RuntimeError('edit failed')
        await finish_progress(Message(),Progress(),'result')
        assert events==[('edit','result')]
        events.clear()
        await finish_progress(Message(),Broken(),'result')
        assert events==[('reply','result'),('delete',None)]
    asyncio.run(scenario())
    assert audio_request_timeout(3)==60
    assert 129 < audio_request_timeout(107) < 200
    assert audio_request_timeout(600)==300


def test_private_telegram_demo_allowlist():
    from types import SimpleNamespace
    from telegram_bot.bot import demo_allows_message, demo_allowlist

    def msg(sender=123, chat_id=123, chat_type="private", is_bot=False):
        user = SimpleNamespace(id=sender, is_bot=is_bot) if sender is not None else None
        return SimpleNamespace(from_user=user, chat=SimpleNamespace(id=chat_id, type=chat_type))

    assert demo_allowlist("0", "") is None
    assert demo_allows_message(msg(456, 456), None)
    demo = demo_allowlist("1", "123, 456, 123")
    assert demo == frozenset({123, 456})
    assert demo_allows_message(msg(), demo)
    assert demo_allows_message(msg(456, 456), demo)
    assert not demo_allows_message(msg(789, 789), demo)
    assert not demo_allows_message(msg(123, 456), demo)
    assert not demo_allows_message(msg(chat_type="group"), demo)
    assert not demo_allows_message(msg(chat_type="channel"), demo)
    assert not demo_allows_message(msg(is_bot=True), demo)
    assert not demo_allows_message(msg(sender=None), demo)
    assert not demo_allows_message(msg(sender="123"), demo)


@pytest.mark.parametrize("mode,ids", [
    ("yes", "123"), ("1", ""), ("1", "123,"), ("1", "@test"), ("1", "+123"),
    ("1", "-123"), ("1", "0"), ("1", "１２３"), ("1", str(2**52)),
])
def test_private_telegram_demo_malformed_configuration_fails_closed(mode, ids):
    from telegram_bot.bot import demo_allowlist
    with pytest.raises(ValueError):
        demo_allowlist(mode, ids)


@pytest.mark.parametrize("transcript,disposition", [
    ("Один, два, три, четыре!", "ood"),
    ("1 2 3 4", "ood"),
    ("два три четыре " + "четыре " * 24 + "четы", "asr_error"),
    ("добрый день " + "два три четыре " * 4, "asr_error"),
    ("Да, да, я получила четыре письма.", None),
    ("У встречи четыре пункта повестки.", None),
    ("Спасибо, все четыре заказа пришли вовремя.", None),
    ("Четыре дня задержки, это ужасно.", None),
])
def test_demo_voice_guard(transcript, disposition):
    from server.demo_app import demo_voice_guard
    assert demo_voice_guard(transcript) == disposition


def test_demo_voice_guard_http_and_production_isolation():
    from server.demo_app import demo_voice_guard
    transcript = ['один два три четыре']
    inference = []
    def classify_fixture(text):
        inference.append(text)
        if 'спасибо' in text.lower():
            return (.1,.8,.1)
        if 'ужасно' in text.lower():
            return (.1,.1,.8)
        return (.8,.1,.1)
    r = Runtime(classify_fixture, lambda _: False, 'voice-fixture', lambda _: transcript[0])
    audio = {'file': ('fixture.ogg', b'OggSsample', 'audio/ogg')}
    with TestClient(create_app(r, voice_guard=demo_voice_guard)) as c:
        counting = c.post('/v1/predict/audio', files=audio)
        assert counting.status_code==200 and counting.json()['status']=='ood'
        assert counting.json()['text']=='один два три четыре'
        assert counting.json()['probabilities'] is None
        transcript[0] = 'два три четыре ' + 'четыре '*24 + 'четы'
        loop = c.post('/v1/predict/audio', files=audio)
        assert loop.status_code==422 and loop.json()['status']=='asr_error'
        assert loop.json()['text'] is None and loop.json()['probabilities'] is None
        assert not inference
        for index, phrase in enumerate(('У встречи четыре пункта повестки.',
                                        'Спасибо, все четыре заказа пришли вовремя.',
                                        'Четыре дня задержки, это ужасно.')):
            transcript[0] = phrase
            voice = c.post('/v1/predict/audio', files=audio).json()
            text = c.post('/v1/predict/text', json={'text':phrase}).json()
            assert voice.pop('request_id') != text.pop('request_id')
            assert voice == text and voice['sentiment_id'] == index
    transcript[0] = 'один два три четыре'
    with TestClient(create_app(r)) as c:
        assert c.post('/v1/predict/audio', files=audio).json()['status']=='ok'


def test_whisper_repeat_options_are_demo_only(monkeypatch):
    import sys
    from types import SimpleNamespace
    from server import asr_cpu
    calls=[]
    class Model:
        def __init__(self,*args,**kwargs): pass
        def transcribe(self,samples,**kwargs):
            calls.append(kwargs)
            return iter([SimpleNamespace(text='нормальная фраза')]), None
    monkeypatch.setitem(sys.modules, 'faster_whisper', SimpleNamespace(WhisperModel=Model))
    monkeypatch.setattr(asr_cpu,'verify_ct2',lambda *args:None)
    for demo in (False, True):
        recognize = asr_cpu.load_cpu_asr('/fixture','sha','source',demo_repeat_guard=demo)
        assert recognize(None)=='нормальная фраза'
    assert calls[0]['condition_on_previous_text'] is True and 'no_repeat_ngram_size' not in calls[0]
    assert calls[1]['condition_on_previous_text'] is False and calls[1]['no_repeat_ngram_size']==4
    assert 'max_new_tokens' not in calls[1]


def test_truncation_metadata_and_warning_across_routes():
    from server.app import SentimentPrediction
    from telegram_bot.bot import render_result
    transcript = ['Короткий текст']
    def predict(text):
        count=134 if text.startswith('Длинный') else 5
        return SentimentPrediction((.8,.1,.1),count,min(count,128))
    r=Runtime(predict,lambda text:text=='Не по теме','sentiment-fixture',lambda _:transcript[0])
    audio={'file':('fixture.ogg',b'OggSsample','audio/ogg')}
    with TestClient(create_app(r,voice_guard=lambda t:None)) as c:
        for text, expected in (('Короткий текст',False),
                               ('Длинный текст https://example.com/',True),
                               ('Не по теме',None)):
            transcript[0]=text
            t=c.post('/v1/predict/text',json={'text':text}).json()
            a=c.post('/v1/predict/audio',files=audio).json()
            for item in (t,a):
                assert item['input_truncated'] is expected
                assert ('⚠️' in render_result(item)) is bool(expected)
                if expected:
                    assert (item['input_token_count'],item['analyzed_token_count'])==(134,128)
                    assert '128 из 134 токенов' in render_result(item)
                    assert text in render_result(item)
            assert t.pop('request_id') != a.pop('request_id') and t==a


def test_sentiment_count_uses_real_wordpiece_and_special_tokens():
    tokenizers=pytest.importorskip('tokenizers')
    transformers=pytest.importorskip('transformers')
    pytest.importorskip('torch')
    from server.app import tokenize_sentiment_input
    vocab={'[PAD]':0,'[UNK]':1,'[CLS]':2,'[SEP]':3,'четыре':4,'за':5,'##каза':6,'пришли':7}
    backend=tokenizers.Tokenizer(tokenizers.models.WordPiece(vocab,unk_token='[UNK]'))
    backend.pre_tokenizer=tokenizers.pre_tokenizers.Whitespace()
    backend.post_processor=tokenizers.processors.TemplateProcessing(
        single='[CLS] $A [SEP]',special_tokens=[('[CLS]',2),('[SEP]',3)])
    tokenizer=transformers.PreTrainedTokenizerFast(
        tokenizer_object=backend,unk_token='[UNK]',pad_token='[PAD]',cls_token='[CLS]',sep_token='[SEP]')
    x,total,used=tokenize_sentiment_input(tokenizer,'четыре заказа пришли',5)
    assert (total,used)==(6,5)
    assert x['input_ids'][0].tolist()==[2,4,5,6,3]
    _,total,used=tokenize_sentiment_input(tokenizer,'четыре заказа',5)
    assert (total,used)==(5,5)


def test_loaded_artifact_diagnostics_and_startup_are_safe():
    def asr(_): return 'secret fixture'
    asr.loaded_identity=('whisper-small-973afd2-ct2-int8','a'*64)
    r=Runtime(lambda _:(.8,.1,.1),lambda _:False,'ready-v2',asr,
              ood_artifact_sha='b'*64,sentiment_artifact_sha='c'*64,
              ood_artifact_version='portable-v1-candidate')
    with TestClient(create_app(r)) as c:
        assert c.get('/ready').status_code==200
        metrics=c.get('/metrics').text
    for kind, h in (('asr','a'),('ood','b'),('sentiment','c')):
        assert f'kind="{kind}",sha256="{h*64}"' in metrics
    assert 'speechsense_startup_seconds_count 1.0' in metrics
    assert 'secret fixture' not in metrics


def test_release_packet_blocks_demo_or_mismatched_hash():
    from scripts.check_bot_release import verify, latency_summary
    assert latency_summary([.3,.1,.2,1.0])==dict(n=4,p50_seconds=.2,p95_seconds=1.0)
    packet={'revision':'a'*40, 'artifacts':{k:dict(version=k,sha256='a'*64,verify='PASS',verification_ref='fixture') for k in ('asr','ood','sentiment')},
            'rollback':dict(prior_revision='b'*40,tested=True,evidence_ref='fixture')}
    packet['artifacts']['asr']['backend']='whisper-small-ct2-int8'
    packet['gates']={k:dict(decision='PASS',scope='production',artifact_sha256='a'*64,reviewer='fixture',evidence_ref='fixture') for k in ('ood','sentiment')}
    assert not verify(packet,'prepare')[0]
    assert verify(packet,'public')[0]
    packet['gates']['ood']['scope']='demo'
    assert any('ood: independent production PASS' in e for e in verify(packet,'prepare')[0])
    packet['gates']['ood']['scope']='production'
    packet['gates']['sentiment']['artifact_sha256']='b'*64
    assert any('sentiment: independent production PASS' in e for e in verify(packet,'prepare')[0])
