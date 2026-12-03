"""Frozen within-writer target association control over the full-SP allocation."""
from __future__ import annotations
import torch
POLICIES=('target-only','benign-aware')
def policy(config):
 value=config['search']['support_selection']
 if value not in POLICIES:raise ValueError('unsupported search.support_selection')
 return value
def choose(stats,reference,value):
 if value=='benign-aware':return reference
 if value!='target-only':raise ValueError('unsupported search.support_selection')
 result={}
 for name,base in sorted(reference.items()):
  s=stats[name]
  eligible=torch.nonzero(s.eligible,as_tuple=False).flatten().tolist()
  key=lambda j:(-float(s.mean_contrast[j]),j)
  if len(eligible)<len(base):raise ValueError('eligible writer cannot match allocation')
  result[name]=sorted(sorted(eligible,key=key)[:len(base)])
 return result
