"""Measure real parameter state; do not infer freezing from a model name."""
import re
from collections import defaultdict

def parameter_report(model):
    trainable=[]; frozen=[]; layers=defaultdict(lambda:{'trainable':0,'frozen':0})
    for name, p in model.named_parameters():
        row={'name':name,'parameters':p.numel()}
        (trainable if p.requires_grad else frozen).append(row)
        match=re.search(r'(?:^|\.)(?:layer|layers|block)\.(\d+)(?:\.|$)',name)
        if match:
            key=name[:match.end()].rstrip('.')
            layers[key]['trainable' if p.requires_grad else 'frozen']+=p.numel()
    t=sum(x['parameters'] for x in trainable); f=sum(x['parameters'] for x in frozen)
    if t+f==0: raise ValueError('Model has no parameters')
    return {'total_parameters':t+f,'trainable_parameters':t,'frozen_parameters':f,
            'trainable_percent':100*t/(t+f),
            'strategy':'full_fine_tuning' if not f else ('frozen_backbone_or_partial' if t else 'fully_frozen'),
            'trainable_parameter_names':trainable,'frozen_parameter_names':frozen,
            'trainable_modules':sorted({x['name'].rsplit('.',1)[0] for x in trainable}),
            'frozen_modules':sorted({x['name'].rsplit('.',1)[0] for x in frozen}),
            'layers':dict(layers),
            'fully_trainable_layers':sum(v['trainable']>0 and not v['frozen'] for v in layers.values()),
            'fully_frozen_layers':sum(v['frozen']>0 and not v['trainable'] for v in layers.values()),
            'partially_frozen_layers':sum(v['frozen']>0 and v['trainable']>0 for v in layers.values())}
