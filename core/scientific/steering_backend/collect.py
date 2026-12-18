#!/usr/bin/env python3
"""Checkpointed, persona-matched pre-generation axis steering from a frozen design."""
from __future__ import annotations
import argparse
import json
import os
from pathlib import Path
import time

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer
from common import ROOT, DEFAULT_RUN, load_design, conditions_for, raw_poles, prompt_text, sha, signature, atomic_json


def steering_hook(axes, conditions, rows, position, coefficient):
    zero=torch.zeros_like(axes[0])
    vectors=torch.stack([zero if conditions[i][1]==0 else axes[conditions[i][0]] for i in rows])
    signs=torch.tensor([conditions[i][1] for i in rows],device=axes.device)
    def hook(module, inputs, output):
        h=output[0] if isinstance(output,tuple) else output
        if h.shape[1]==1:return output  # cached generated tokens: no repeat intervention
        z=h.clone(); state=h[:,position,:]
        delta=(state.norm(dim=-1)*coefficient*signs.to(device=state.device,dtype=state.dtype))[:,None]*vectors.to(device=state.device,dtype=state.dtype)
        z[:,position,:]=state+delta
        return (z,*output[1:]) if isinstance(output,tuple) else z
    return hook


def encode(tokenizer, system, word, raw_axis, family='llama3'):
    if family == 'llama3':
        raw=prompt_text(system,word,raw_axis)
    else:
        positive,negative=raw_poles(raw_axis)
        from common import USER_TEMPLATE
        user=USER_TEMPLATE.format(term=word,positive=positive,negative=negative)
        raw=tokenizer.apply_chat_template([{'role':'system','content':system},{'role':'user','content':user}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False,tools=None)
    prefix=tokenizer(raw,add_special_tokens=False)['input_ids']
    variants=[]
    for pole in raw_poles(raw_axis):
        for text in (pole,pole.title()):
            ids=tokenizer(raw+text,add_special_tokens=False)['input_ids']
            if ids[:len(prefix)]!=prefix or len(ids)==len(prefix):raise ValueError('Unstable candidate token boundary')
            variants.append(dict(text=text,full=ids,suffix=ids[len(prefix):]))
    if len({tuple(v['suffix']) for v in variants})!=4:raise ValueError('Case variants are not distinct')
    return raw,prefix,variants


def padded_conditions(start, count, batch):
    """Keep GPU batch shape fixed; duplicate rows are discarded after scoring."""
    indices=list(range(start,min(start+batch,count)))
    valid=len(indices)
    return indices+[indices[-1]]*(batch-valid),valid


@torch.inference_mode()
def score_group(model, tokenizer, axes, design, persona, word, rating, generate=False, verify=False):
    raw,prefix,candidates=encode(tokenizer,design['system_prompts'][persona],word,design['raw_axis_names'][rating],design.get('family','llama3'))
    conditions=conditions_for(rating,design['selected_indices'])
    plen=len(prefix);maximum=max(len(c['full']) for c in candidates);keep=maximum-plen+1
    logs=[]; top_ids=[]; top_probs=[]; slice_error=None; prefix_error=0.
    batch=design['condition_batch_size']; device=axes.device
    for start in range(0,len(conditions),batch):
        cis,valid=padded_conditions(start,len(conditions),batch)
        seqs=[c['full'] for _ in cis for c in candidates]
        ids=torch.tensor([s+[tokenizer.pad_token_id]*(maximum-len(s)) for s in seqs],device=device)
        mask=torch.tensor([[1]*len(s)+[0]*(maximum-len(s)) for s in seqs],device=device)
        hook=model.get_submodule(design.get('decoder_path','model.layers'))[design['layer']].register_forward_hook(
            steering_hook(axes,conditions,[i for i in cis for _ in candidates],plen-1,design['coefficient']))
        try:
            out=model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=keep)
            if verify and start==0:
                full=model(input_ids=ids,attention_mask=mask,use_cache=False,logits_to_keep=0)
                slice_error=float((full.logits[:,plen-1:]-out.logits).abs().max())
                if slice_error>=.002:raise ValueError(f'Output slicing mismatch: {slice_error}')
                del full
        finally:hook.remove()
        lp=out.logits.float().log_softmax(-1)
        # Every candidate shares its prompt and intervention. Their first-token
        # distributions must agree, including in the padded final batch.
        first=lp[:,0].reshape(len(cis),4,-1)
        error=float((first-first[:,:1]).abs().max())
        prefix_error=max(prefix_error,error)
        if error>=.002:
            raise ValueError(f'Candidate prefix mismatch: persona={persona}, word={word!r}, rating={rating}, batch={start}, error={error}')
        # Gather token log probabilities in one transfer; sum as float64, matching
        # the historical sum of Python floats rather than rounding a float32 sum.
        suffixes=[c['suffix'] for _ in cis for c in candidates]
        targets=torch.tensor([s+[tokenizer.pad_token_id]*(keep-len(s)) for s in suffixes],device=device)
        vals=lp.gather(-1,targets.to(lp.device).unsqueeze(-1)).squeeze(-1).cpu().numpy()
        summed=np.asarray([vals[i,:len(s)].astype(float).sum() for i,s in enumerate(suffixes)]).reshape(len(cis),4)
        logs.append(summed[:valid])
        top=lp[::4,0].topk(5,dim=-1)
        top_ids.append(top.indices[:valid].cpu().numpy());top_probs.append(top.values[:valid].exp().cpu().numpy())
        del out,lp,ids,mask
    logs=np.concatenate(logs); pos=np.logaddexp(logs[:,0],logs[:,1]); neg=np.logaddexp(logs[:,2],logs[:,3])
    margins=pos-neg; mass=np.exp(pos)+np.exp(neg)
    if not np.isfinite(logs).all() or not np.isfinite(margins).all():raise ValueError('Nonfinite scores')
    if np.any(mass>1.0001):raise ValueError(f'Candidate prefix probabilities exceed one: persona={persona}, word={word!r}, rating={rating}, maximum={mass.max()}')
    audit=[]
    if generate:
        for start in range(0,len(conditions),batch):
            cis,valid=padded_conditions(start,len(conditions),batch)
            ids=torch.tensor([prefix]*len(cis),device=device)
            hook=model.get_submodule(design.get('decoder_path','model.layers'))[design['layer']].register_forward_hook(
                steering_hook(axes,conditions,cis,plen-1,design['coefficient']))
            try:
                generated=model.generate(input_ids=ids,attention_mask=torch.ones_like(ids),do_sample=False,
                                         max_new_tokens=24,use_cache=True,pad_token_id=tokenizer.pad_token_id)
            finally:hook.remove()
            for local,ci in enumerate(cis[:valid]):
                tokens=generated[local,plen:].tolist()
                audit.append(dict(rating_index=rating,steering_index=conditions[ci][0],raw_sign=conditions[ci][1],
                                  response=tokenizer.decode(tokens,skip_special_tokens=True),token_ids=tokens,
                                  candidate_mass=float(mass[ci])))
    return dict(logs=logs,margins=margins,mass=mass,top_ids=np.concatenate(top_ids),top_probs=np.concatenate(top_probs),
                input_ids=prefix,candidate_suffixes=[c['suffix'] for c in candidates],raw_prompt=raw,
                output_slice_max_error=slice_error,candidate_prefix_max_error=prefix_error,audit=audit)


def prepare_vocabulary_head(model):
    """Float32 vocabulary scoring without promoting tied input embeddings."""
    head=model.get_output_embeddings()
    embedding=model.get_input_embeddings()
    tied=head.weight.data_ptr()==embedding.weight.data_ptr()
    input_dtype=str(embedding.weight.dtype)
    if tied:
        replacement=torch.nn.Linear(head.weight.shape[1],head.weight.shape[0],
            bias=head.bias is not None,device=head.weight.device,dtype=torch.float32)
        with torch.no_grad():
            replacement.weight.copy_(head.weight)
            if head.bias is not None:replacement.bias.copy_(head.bias)
        model.set_output_embeddings(replacement)
        head=replacement
    else:
        head.float()
    head.register_forward_pre_hook(lambda m,a:(a[0].float(),))
    assert str(embedding.weight.dtype)==input_dtype
    return dict(originally_tied=tied,input_dtype=input_dtype,output_dtype=str(head.weight.dtype))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,default=DEFAULT_RUN)
    parser.add_argument('--shard',type=int,default=0)
    parser.add_argument('--smoke',action='store_true')
    args=parser.parse_args(); design,sample=load_design(args.run)
    if not 0<=args.shard<design['shard_count']:raise ValueError('Invalid shard')
    per=design['shards_per_persona']; pi=args.shard//per; split=args.shard%per;persona=design['personas'][pi]
    indices=list(range(split,len(sample),per))
    if args.smoke:indices=design['smoke_word_indices']
    code_hashes={n:sha(ROOT/n) for n in ('collect.py','common.py')}
    run_signature=signature(dict(design_sha256=sha(args.run/'design.json'),code=code_hashes))
    out=args.run/('smoke' if args.smoke else 'shards')/persona/f'{split:03d}'
    out.mkdir(parents=True,exist_ok=True)
    settings=dict(signature=run_signature,design_sha256=sha(args.run/'design.json'),code_sha256=code_hashes,
                  persona=persona,shard=args.shard,indices=indices,smoke=args.smoke)
    if (out/'settings.json').exists() and json.loads((out/'settings.json').read_text())!=settings:
        raise ValueError('Refusing resume across design/code changes')
    atomic_json(out/'settings.json',settings)
    started=time.monotonic()
    tok=AutoTokenizer.from_pretrained(design['model'],revision=design['revision'],local_files_only=True)
    tok.pad_token=tok.eos_token
    loader=AutoModelForImageTextToText if design.get('model_class')=='AutoModelForImageTextToText' else AutoModelForCausalLM
    model=loader.from_pretrained(design['model'],revision=design['revision'],local_files_only=True,
            torch_dtype=torch.bfloat16,attn_implementation=design['attention'],device_map='auto').eval()
    if model.config._commit_hash!=design['revision']:raise ValueError('Model revision mismatch')
    head_info=prepare_vocabulary_head(model)
    parameter_devices=sorted({str(p.device) for p in model.parameters()})
    if not all(p.startswith('cuda:') for p in parameter_devices):raise ValueError(parameter_devices)
    with np.load(args.run/'geometry.npz') as z: raw=z['raw'][pi]
    unit=raw/np.linalg.norm(raw,axis=-1,keepdims=True);axes=torch.tensor(unit,device='cuda')
    ratings=list(range(33))
    verified=False; errors=[]; completed=[]
    for wi in indices:
        path=out/f'{wi:05d}.npz';metadata_path=out/f'{wi:05d}.json'
        if path.exists() and metadata_path.exists():
            meta=json.loads(metadata_path.read_text())
            if meta['signature']!=run_signature or meta['npz_sha256']!=sha(path):raise ValueError('Checkpoint mismatch')
            completed.append(dict(word_index=wi,npz_sha256=meta['npz_sha256'],metadata_sha256=sha(metadata_path)))
            continue
        word=sample[wi]['term']; arrays={k:[] for k in ('logs','margins','mass','top_ids','top_probs')};prompts=[];audit=[]
        for b in ratings:
            result=score_group(model,tok,axes,design,persona,word,b,generate=(not args.smoke and wi in design['audit_sample_indices']) or (args.smoke and b in [0,12]),verify=args.smoke or not verified)
            if result['output_slice_max_error'] is not None:
                errors.append(result['output_slice_max_error']);verified=True
            for k in arrays:arrays[k].append(result[k])
            prompts.append(dict(rating_index=b,input_ids=result['input_ids'],candidate_suffixes=result['candidate_suffixes'],raw_prompt=result['raw_prompt'],
                                candidate_prefix_max_error=result['candidate_prefix_max_error']))
            audit.extend(result['audit'])
        arrays={k:np.concatenate(v) for k,v in arrays.items()}
        if not args.smoke and len(arrays['margins'])!=design['conditions_per_word_persona']:raise ValueError('Incomplete condition grid')
        temporary=path.with_suffix('.partial.npz')
        np.savez_compressed(temporary,**arrays,word_index=wi,word=word,signature=run_signature)
        temporary.replace(path)
        metadata=dict(signature=run_signature,word=word,word_index=wi,persona=persona,ratings=ratings,prompts=prompts,
                      npz_sha256=sha(path),slurm_job=os.environ.get('SLURM_JOB_ID'),output_slice_max_errors=errors if wi==indices[0] else [])
        if audit:
            audit_path=out/f'{wi:05d}_generations.json';atomic_json(audit_path,audit);metadata['generations_sha256']=sha(audit_path)
        atomic_json(metadata_path,metadata)
        completed.append(dict(word_index=wi,npz_sha256=metadata['npz_sha256'],metadata_sha256=sha(metadata_path)))
        print(f'{persona} shard={split} word={wi} {word!r}; {len(completed)}/{len(indices)}; elapsed={time.monotonic()-started:.1f}s',flush=True)
    atomic_json(out/'manifest.json',dict(status='complete',**settings,n_words=len(completed),completed=completed,
                model_revision=model.config._commit_hash,tokenizer_sha256=signature(tok.backend_tokenizer.to_str()),
                torch_version=torch.__version__,gpu=torch.cuda.get_device_name(),elapsed_seconds=time.monotonic()-started,
                slurm_job=os.environ.get('SLURM_JOB_ID'),output_slice_max_errors=errors,head_info=head_info,
                parameter_devices=parameter_devices,transformers_version=__import__('transformers').__version__))
    print('COMPLETE',out,flush=True)

if __name__=='__main__':main()
