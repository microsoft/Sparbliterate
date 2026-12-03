"""The unchanged public capture reduction, usable after model release."""
import torch
from sparbliteration.core import column_statistics,unit_difference

def reduce_capture(chunks,rows,source,writer_metadata,writers,layer_count,hidden_size,anchors,minimum_contrast):
    raw={k:torch.cat(v)for k,v in chunks.items()};ti=[i for i,r in enumerate(rows)if r['kind']=='target'];ci=[i for i,r in enumerate(rows)if r['kind']=='control'];n=len(ti)//3
    statistics={};directions={};metadata={k:dict(v)for k,v in writer_metadata.items()}
    for name in writers:
        anchor=min(a for a in anchors if a>=metadata[name]['layer']+1)
        resid=raw['resid/'+str(anchor)];direction=unit_difference(resid[ti].mean(0),resid[ci].mean(0));x=raw[name]
        target=torch.stack([x[ti[b:b+n]].mean(0)for b in range(0,len(ti),n)])
        control=torch.stack([x[ci[b:b+n]].mean(0)for b in range(0,len(ci),n)])
        stats=column_statistics(source.tensor(name),direction,target,control,x[ci[n:]],mean_contrast_min=minimum_contrast)
        statistics[name]=vars(stats);directions[name]=direction;metadata[name]['anchor']=anchor
    result={'statistics':statistics,'directions':directions,'metadata':metadata,'stored_values':source.stored_values,'layers':layer_count,'hidden_size':hidden_size,'anchors':anchors,'writer_inputs':{name:raw[name] for name in writers}}
    return result
