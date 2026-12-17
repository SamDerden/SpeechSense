import hashlib,json
import numpy as np
import pytest
from fastapi.testclient import TestClient
from src.ood_portable import PortableOOD
from server.app import Runtime,create_app,load_ood_component

def fixture(tmp_path,approved=False,policy='candidate_v2'):
    data={'format':'speechsense-ood-logreg-v1','classes':[0,1],'threshold':.85,
          'policy':policy,'production_eligible':approved,'rule_vocabulary':['спасибо','рада','мне','грустно','ужасно'],
          'features':[{'vocabulary':{'спасибо':0,'грустно':1},'idf':[1.,2.],
            'params':{'analyzer':'word','ngram_range':[1,1],'token_pattern':r'\S+','lowercase':True,'sublinear_tf':True,'norm':'l2'}}],
          'coef':[-1.,-2.],'intercept':0.}
    p=tmp_path/'ood.json';p.write_text(json.dumps(data));return p,hashlib.sha256(p.read_bytes()).hexdigest()

def test_portable_checksum_schema_and_production_guard(tmp_path):
    p,sha=fixture(tmp_path)
    r=PortableOOD.load(p,sha)
    assert np.allclose(r.predict_proba(['спасибо','грустно']).sum(axis=1),1)
    assert r.reason('Спасибо') is None
    assert r.reason('SELECT id FROM users')=='code_pattern'
    with pytest.raises(ValueError,match='checksum'):PortableOOD.load(p,'0'*64)
    with pytest.raises(ValueError,match='no production approval'):load_ood_component(p,sha,'portable-v1')
    data=json.loads(p.read_text());data['classes']=[1,0];p.write_text(json.dumps(data))
    with pytest.raises(ValueError,match='class order'):PortableOOD.load(p,hashlib.sha256(p.read_bytes()).hexdigest())

def test_ood_in_api_and_reason_metric(tmp_path):
    # Synthetic fixture only: never a real production approval or sentiment model.
    p,sha=fixture(tmp_path,approved=True);reason=load_ood_component(p,sha,'portable-v1')
    calls=[]
    def sentiment(text):calls.append(text);return (.1,.8,.1)
    r=Runtime(sentiment,lambda text:reason(text) is not None,'synthetic-contract',lambda path:'Спасибо',ood_reason=reason)
    with TestClient(create_app(r)) as c:
        assert c.get('/ready').status_code==200
        assert c.post('/v1/predict/text',json={'text':'Спасибо'}).json()['status']=='ok'
        assert c.post('/v1/predict/text',json={'text':'I like this'}).json()['status']=='ood'
        assert c.post('/v1/predict/text',json={'text':'https://example.org'}).json()['status']=='invalid_input'
        assert c.post('/v1/predict/audio',files={'file':('a.ogg',b'OggSsample','audio/ogg')}).json()['status']=='ok'
        assert calls==['Спасибо','Спасибо']
        m=c.get('/metrics').text
        assert 'speechsense_ood_rejections_total{reason="foreign_or_translit"} 1.0' in m
        assert 'I like this' not in m
    assert load_ood_component(p,sha,'portable-v1')('Спасибо') is None

def test_probability_model_only(tmp_path):
    p,sha=fixture(tmp_path,approved=True,policy='model_only')
    reason=load_ood_component(p,sha,'portable-v1')
    assert reason('спасибо') is None
