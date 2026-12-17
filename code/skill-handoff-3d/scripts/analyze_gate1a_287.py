#!/usr/bin/env python3
"""Rebuild Gate 1A summaries and scan candidate boundaries from sealed records only."""
from __future__ import annotations
import argparse, json, math, statistics, hashlib
from collections import Counter, defaultdict
from pathlib import Path
import sys
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/'outputs/gate1a_287'
CHAINS=OUT/'chains'
REPORT=OUT/'gate1b_candidate_calibration.json'
MODES=('completed_all_5','missed_completion_timeout','execution_failure_timeout','false_switch_never_succeeded','late_switch_reversion')

def classify(subtasks):
    if len(subtasks)==5 and all(st['oracle_any'] and st['handoff'] is not None and st['oracle_at_handoff'] for st in subtasks): return None,'completed_all_5'
    for st in subtasks:
        if st['handoff'] is not None:
            if not st['oracle_any']: return st['index'],'false_switch_never_succeeded'
            if not st['oracle_at_handoff']: return st['index'],'late_switch_reversion'
        elif st['oracle_any']: return st['index'],'missed_completion_timeout'
        else: return st['index'],'execution_failure_timeout'
    return len(subtasks),'execution_failure_timeout'

def atomic_write(path,value):
    path.parent.mkdir(parents=True,exist_ok=True)
    tmp=path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value,indent=2,sort_keys=True,ensure_ascii=False)+'\n')
    tmp.replace(path)

def load_records():
    records=[]
    for p in sorted(CHAINS.glob('*.json')):
        x=json.loads(p.read_text())
        if not x.get('sealed') or x.get('worker_exit') != 0: raise RuntimeError(f'unsealed/failed chain {p}')
        if x['chain_id'] != p.stem: raise RuntimeError(f'id mismatch {p}')
        x['first_failure_subtask'],x['failure_mode']=classify(x['subtasks'])
        hand=ever=0
        for i,st in enumerate(x['subtasks']):
            if i==hand and st['handoff'] is not None and st['oracle_at_handoff']: hand+=1
            else: break
        for i,st in enumerate(x['subtasks']):
            if i==ever and st['oracle_any']: ever+=1
            else: break
        x['true_completed_prefix_at_handoff']=hand
        x['true_completed_prefix_ever_oracle']=ever
        records.append(x)
    if len(records)!=287 or len({x['chain_id'] for x in records})!=287: raise RuntimeError(f'expected 287 unique records, got {len(records)}')
    return records

def compact(records,name):
    cm=Counter(x['failure_mode'] for x in records)
    return {'name':name,'chain_count':len(records),'failure_modes':{m:cm.get(m,0) for m in MODES},
      'mean_true_completed_prefix_at_handoff':statistics.mean(x['true_completed_prefix_at_handoff'] for x in records),
      'mean_true_completed_prefix_ever_oracle':statistics.mean(x['true_completed_prefix_ever_oracle'] for x in records),
      'completed_all_5_count':sum(x['failure_mode']=='completed_all_5' for x in records),
      'completed_all_5_rate':sum(x['failure_mode']=='completed_all_5' for x in records)/len(records),
      'detector_handoff_count':sum(x['detector_handoff_count'] for x in records)}

def build_summary(records,old):
    groups=[]
    cats=[('union_287',lambda x:True),('natural_100',lambda x:x['category']['natural']),('directed_213',lambda x:x['category']['directed']),('overlap_26',lambda x:x['category']['overlap'])]
    for s in ('A','B1','B2'): cats.append((f'directed_{s}',lambda x,s=s:x['category']['directed_slot']==s))
    for n,pred in cats: groups.append(compact([x for x in records if pred(x)],n))
    task=defaultdict(list)
    for x in records:
        for st in x['subtasks']: task[st['name']].append((x,st))
    task_stats={}; family_rows=defaultdict(list)
    family_names=('move_slider','push_into','unstack','stack','push','lift','place','rotate','open_drawer','close_drawer','open','close','turn_on','turn_off','turn')
    for name,rows in sorted(task.items()):
        family=next((f for f in family_names if name.startswith(f+'_')),name.split('_')[0])
        family_rows[family].extend(rows)
        task_stats[name]={'subtask_instances':len(rows),'chains':len({x['chain_id'] for x,_ in rows}),
          'oracle_any':sum(st['oracle_any'] for _,st in rows),'handoff_count':sum(st['handoff'] is not None for _,st in rows),
          'oracle_true_at_handoff':sum(st['handoff'] is not None and st['oracle_at_handoff'] for _,st in rows),
          'first_failure_mode_counts':dict(Counter(x['failure_mode'] for x,st in rows if x['first_failure_subtask']==st['index']))}
    family_stats={fam:{'subtask_instances':len(rows),'chains':len({x['chain_id'] for x,_ in rows}),
          'oracle_any':sum(st['oracle_any'] for _,st in rows),'handoff_count':sum(st['handoff'] is not None for _,st in rows),
          'oracle_true_at_handoff':sum(st['handoff'] is not None and st['oracle_at_handoff'] for _,st in rows),
          'first_failure_mode_counts':dict(Counter(x['failure_mode'] for x,st in rows if x['first_failure_subtask']==st['index']))}
          for fam,rows in sorted(family_rows.items())}
    missed_detail=Counter()
    for x in records:
        if x['failure_mode']=='missed_completion_timeout':
            st=next(z for z in x['subtasks'] if z['index']==x['first_failure_subtask'])
            missed_detail['boundary_oracle_last_true' if any(b['oracle_last'] for b in st['blocks']) else 'intra_chunk_only']=1+missed_detail['boundary_oracle_last_true' if any(b['oracle_last'] for b in st['blocks']) else 'intra_chunk_only']
    subtasks=[]
    for x in records:
        subtasks.append({'chain_id':x['chain_id'],'chain_index':x['chain_index'],'category':x['category'],'sequence':x['sequence'],
          'detector_handoff_count':x['detector_handoff_count'],'true_completed_prefix_at_handoff':x['true_completed_prefix_at_handoff'],
          'true_completed_prefix_ever_oracle':x['true_completed_prefix_ever_oracle'],'first_failure_subtask':x['first_failure_subtask'],
          'failure_mode':x['failure_mode'],'worker_exit':x['worker_exit'],'rollout_seconds':x['rollout_seconds'],'env_steps':x['env_steps'],'step_rate':x['step_rate'],
          'subtasks':[{'index':st['index'],'name':st['name'],'handoff':st['handoff'],'oracle_any':st['oracle_any'],'oracle_at_handoff':st['oracle_at_handoff'],'t_phys':st['t_phys'],'t_det':st['t_det'],'detector_rows':st['detector_rows']} for st in x['subtasks']]})
    old.update({'population_summaries':groups,'task_summaries':task_stats,'task_family_summaries':family_stats,'missed_completion_detail':dict(missed_detail),'chains':subtasks,
      'failure_classification_source':'recomputed_from_sealed_chain_json_v1','failure_classification_counts':groups[0]['failure_modes']})
    return old

def norm(v): return math.sqrt(sum(float(z)**2 for z in v)) if v is not None else None

def features(st):
    out=[]
    for b in st['blocks']:
        tcp=norm(b.get('delta_tcp_pos_prev_m'))
        visvals=[b.get(k) for k in ('static_grid_l1_prev','gripper_grid_l1_prev')]
        vis=sum(float(z) for z in visvals) if all(z is not None for z in visvals) else None
        out.append({'score':float(b['detector_score']),'tcp':tcp,'vis':vis,'oracle_any_block':any(b['oracle_steps']),'oracle_last':bool(b['oracle_last']),'t':int(b['t_phys'])})
    return out

def simulate(records,tau,W,eps_tcp,eps_vis,cool):
    events=[]; subtask_event={}; allblocks=[]
    for x in records:
      for st in x['subtasks']:
        fs=features(st); emitted=[]; cooldown=0
        for i,f in enumerate(fs):
          stall=False
          if i+1>=W:
            win=fs[i-W+1:i+1]
            stall=all(q['tcp'] is not None and q['vis'] is not None and q['tcp']<=eps_tcp and q['vis']<=eps_vis for q in win)
          hit=f['score']>=tau or stall
          if cooldown>0: cooldown-=1; continue
          if hit:
            emitted.append(f); cooldown=cool
        key=(x['chain_id'],st['index']); subtask_event[key]=emitted
        for f in emitted: events.append((x,st,f))
        allblocks += [(x,st,f) for f in fs]
    target_modes=('missed_completion_timeout','execution_failure_timeout','false_switch_never_succeeded','late_switch_reversion')
    failures={m:[x for x in records if x['failure_mode']==m] for m in target_modes}
    coverage={}
    for mode,chains in failures.items():
      covered=[]
      for x in chains:
        st=next((s for s in x['subtasks'] if s['index']==x['first_failure_subtask']),None)
        if st and subtask_event.get((x['chain_id'],st['index'])): covered.append(x)
      coverage[mode]={'n':len(chains),'covered':len(covered),'rate':len(covered)/len(chains) if chains else None}
    useful_missed={}
    for pop,pred in [('union',lambda x:True),('natural',lambda x:x['category']['natural']),('directed',lambda x:x['category']['directed'])]:
      useful_missed[pop]={}
      for mode,chains in failures.items():
        chains=[x for x in chains if pred(x)]; covered=0
        for x in chains:
          st=next((s for s in x['subtasks'] if s['index']==x['first_failure_subtask']),None)
          if st and subtask_event.get((x['chain_id'],st['index'])): covered+=1
        useful_missed[pop][mode]={'n':len(chains),'covered':covered,'rate':covered/len(chains) if chains else None}
    avg_block=statistics.mean(f['block_wall_seconds'] for x in records for st in x['subtasks'] for f in st['blocks'])
    # Six follow-up arms plus shared baseline path, using observed block wall time and four workers.
    gpu_seconds=len(events)*7*avg_block/4
    return {'tau_cand':tau,'W':W,'eps_tcp_m':eps_tcp,'eps_vis_l1_sum':eps_vis,'cooldown_boundaries':cool,
      'max_peek_per_subtask':1,'max_repair_per_subtask':1,'candidate_events':len(events),
      'chains_with_candidate_event':len({x['chain_id'] for x,st,f in events}),
      'failure_subtask_coverage':useful_missed,'mean_observed_block_wall_seconds':avg_block,
      'estimated_gpu3_hours_at_4_workers':gpu_seconds/3600,
      'cost_estimate_note':'Planning approximation: 7 cached continuations per candidate, observed Gate 1A block wall-time, four workers; excludes setup, perturbation-control overhead, retries, and unvisited states.'}

def main():
 p=argparse.ArgumentParser(); p.add_argument('--rebuild-summary',action='store_true'); p.add_argument('--calibrate',action='store_true'); a=p.parse_args()
 records=load_records(); old=json.loads((OUT/'summary.json').read_text())
 if a.rebuild_summary:
   chain_manifest={'protocol':'gate1a-chain-files-sha256-v1','chain_count':len(records),'chains':[]}
   for x in records:
     cp=CHAINS/f"{x['chain_id']}.json"
     chain_manifest['chains'].append({'chain_id':x['chain_id'],'bytes':cp.stat().st_size,'sha256':hashlib.sha256(cp.read_bytes()).hexdigest()})
   atomic_write(OUT/'chain_sha256_manifest.json',chain_manifest)
   summary=build_summary(records,old); summary['rebuild_provenance']={'source_chain_count':len(records),'source_chain_ids_sha256':hashlib.sha256(('\n'.join(sorted(x['chain_id'] for x in records))).encode()).hexdigest(),'chain_manifest_sha256':hashlib.sha256((OUT/'chain_sha256_manifest.json').read_bytes()).hexdigest(),'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'git_revision_at_rebuild':__import__('subprocess').check_output(['git','-C',str(ROOT),'rev-parse','HEAD'],text=True).strip(),'gate1b_started':False}; atomic_write(OUT/'summary.json',summary)
 if a.calibrate:
   res=[]
   for tau in (.90,.93,.95,.97,.98,.99):
    for W in (2,3,4):
     for et in (.002,.005,.01):
      for ev in (.005,.01,.02,.04):
       for cool in (2,4): res.append(simulate(records,tau,W,et,ev,cool))
   # report a compact Pareto shortlist, retaining candidates with broad failure coverage and low event burden.
   res.sort(key=lambda r:(-sum(v['covered'] for v in r['failure_subtask_coverage']['union'].values()),r['candidate_events'],r['tau_cand']))
   moderate=[r for r in res if r['candidate_events']<=900]
   economical=min(res,key=lambda r:r['candidate_events'])
   decision_shortlist=[{'selection':'maximum observed failure-subtask coverage',**res[0]},
     {'selection':'maximum coverage among candidates with <=900 events',**max(moderate,key=lambda r:sum(v['covered'] for v in r['failure_subtask_coverage']['union'].values()))},
     {'selection':'fewest candidate events',**economical}]
   report={'protocol':'gate1a-offline-candidate-scan-v1','source_chain_count':len(records),'source_chain_ids_sha256':hashlib.sha256(('\n'.join(sorted(x['chain_id'] for x in records))).encode()).hexdigest(),'analysis_script_sha256':hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),'chain_manifest_sha256':hashlib.sha256((OUT/'chain_sha256_manifest.json').read_bytes()).hexdigest() if (OUT/'chain_sha256_manifest.json').exists() else None,'source_summary_failure_modes':json.loads((OUT/'summary.json').read_text())['failure_classification_counts'],
     'oracle_use':'post-hoc scoring only; candidate trigger uses detector score and public TCP/visual deltas only',
     'stagnation_operationalization':'W consecutive boundaries each have TCP displacement norm <= eps_tcp and sum(static,gripper) previous-grid L1 deltas <= eps_vis. Initial-grid deltas retained for later diagnostics, not used as a stagnation trigger.',
     'scan_size':len(res),'decision_shortlist':decision_shortlist,'shortlist':res[:12], 'all_candidates':res}
   atomic_write(REPORT,report)
   print(json.dumps({'report':str(REPORT),'scan_size':len(res),'shortlist':res[:8]},indent=2))
if __name__=='__main__': main()
