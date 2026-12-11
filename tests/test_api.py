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
