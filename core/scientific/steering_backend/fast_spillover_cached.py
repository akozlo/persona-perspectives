"""Cache prompt prefixes and batch four rating prompts per forward pass."""
import copy,sys
from pathlib import Path
import numpy as np
import torch

SOURCE=Path('${RESEARCH_ROOT}/outputs/all33_model_steering_20260922')
# Imports resolve to frozen adjacent collect.py/common.py.
from collect import encode,prepare_vocabulary_head
from common import conditions_for


def branch_cache(cache, indices):
    branch=copy.copy(cache)
    branch.layers=[copy.copy(layer) for layer in cache.layers]
    # DynamicCache uses index_select, so this allocates selected rows without
    # copying the whole multi-prompt cache or mutating its source tensors.
    for layer in branch.layers:
        layer.batch_select_indices(indices.to(layer.keys.device))
    return branch


@torch.inference_mode()
def score_groups(model,tokenizer,axes,design,persona,word,ratings):
    prompts=[encode(tokenizer,design['system_prompts'][persona],word,design['raw_axis_names'][rating],design.get('family','llama3')) for rating in ratings]
    conditions=conditions_for(ratings[0],design['selected_indices']);n=len(conditions);groups=len(ratings);device=axes.device
    assert all(conditions_for(r,design['selected_indices'])==conditions for r in ratings)
    plen=max(len(prefix) for _,prefix,_ in prompts)
    ids=torch.tensor([[tokenizer.pad_token_id]*(plen-len(prefix))+prefix[:-1] for _,prefix,_ in prompts],device=device)
    mask=torch.tensor([[0]*(plen-len(prefix))+[1]*(len(prefix)-1) for _,prefix,_ in prompts],device=device)
    positions=(mask.cumsum(-1)-1).clamp(min=0)
    prefill=model(input_ids=ids,attention_mask=mask,position_ids=positions,use_cache=True,logits_to_keep=1)
    cache=prefill.past_key_values;del prefill
    cache.batch_repeat_interleave(n)
    last=torch.tensor([[prefix[-1]] for _,prefix,_ in prompts],device=device).repeat_interleave(n,dim=0)
    full_mask=torch.cat([mask,torch.ones((groups,1),device=device,dtype=mask.dtype)],dim=1).repeat_interleave(n,dim=0)
    last_positions=torch.tensor([[len(prefix)-1] for _,prefix,_ in prompts],device=device).repeat_interleave(n,dim=0)
    vectors=torch.stack([torch.zeros_like(axes[0]) if s==0 else axes[a]*s for a,s in conditions]).repeat(groups,1)
    def hook(module,args,output):
        h=output[0] if isinstance(output,tuple) else output
        assert h.shape[:2]==(groups*n,1)
        z=h.clone();z[:,0]=h[:,0]+(h[:,0].norm(dim=-1)*design['coefficient'])[:,None]*vectors.to(device=h.device,dtype=h.dtype)
        return (z,*output[1:]) if isinstance(output,tuple) else z
    handle=model.get_submodule(design.get('decoder_path','model.layers'))[design['layer']].register_forward_hook(hook)
    try:
        out=model(input_ids=last,attention_mask=full_mask,position_ids=last_positions,past_key_values=cache,use_cache=True,logits_to_keep=1)
    finally:handle.remove()
    lp=out.logits[:,0].float().log_softmax(-1);cache=out.past_key_values;del out
    results=[]
    for gi,(raw,prefix,candidates) in enumerate(prompts):
        sl=slice(gi*n,(gi+1)*n);first=lp[sl]
        top=first.topk(5,dim=-1)
        logs=np.stack([first[:,c['suffix'][0]].cpu().numpy().astype(float) for c in candidates],axis=1)
        first_logs=logs.copy()
        for ci,c in enumerate(candidates):
            suffix=c['suffix']
            if len(suffix)>1:
                branch=branch_cache(cache,torch.arange(gi*n,(gi+1)*n,device=device))
                ids=torch.tensor([suffix[:-1]]*n,device=device)
                cmask=torch.cat([full_mask[sl],torch.ones_like(ids)],dim=1)
                cpos=torch.arange(len(prefix),len(prefix)+len(suffix)-1,device=device)[None,:].expand(n,-1)
                out=model(input_ids=ids,attention_mask=cmask,position_ids=cpos,past_key_values=branch,use_cache=False,logits_to_keep=len(suffix)-1)
                probs=out.logits.float().log_softmax(-1);target=torch.tensor([suffix[1:]]*n,device=device)
                vals=probs.gather(-1,target.to(probs.device)[:,:,None]).squeeze(-1).cpu().numpy().astype(float)
                logs[:,ci]+=vals.sum(axis=1);del out,probs,branch
        pos=np.logaddexp(logs[:,0],logs[:,1]);neg=np.logaddexp(logs[:,2],logs[:,3]);margins=pos-neg;mass=np.exp(pos)+np.exp(neg)
        poles=[set(c['suffix'][0] for c in candidates[k:k+2]) for k in [0,2]];valid=not bool(poles[0]&poles[1])
        first_margin=np.full(n,np.nan)
        if valid:first_margin=(torch.logsumexp(first[:,sorted(poles[0])],dim=-1)-torch.logsumexp(first[:,sorted(poles[1])],dim=-1)).cpu().numpy()
        assert np.isfinite(logs).all() and np.isfinite(margins).all() and mass.max()<=1.0001,float(mass.max())
        results.append(dict(logs=logs,margins=margins,mass=mass,top_ids=top.indices.cpu().numpy(),top_probs=top.values.exp().cpu().numpy(),
            first_margins=first_margin,first_valid=valid,first_logs=first_logs,input_ids=prefix,
            candidate_suffixes=[c['suffix'] for c in candidates],raw_prompt=raw))
    return results


_pending={}
def score_cached(model,tokenizer,axes,design,persona,word,rating):
    key=(id(model),persona,word,design['coefficient'],design['layer'],rating)
    if key not in _pending:
        _pending.clear()
        ratings=list(range(rating,min(rating+4,33)))
        for r,result in zip(ratings,score_groups(model,tokenizer,axes,design,persona,word,ratings)):
            _pending[(id(model),persona,word,design['coefficient'],design['layer'],r)]=result
    return _pending.pop(key)
