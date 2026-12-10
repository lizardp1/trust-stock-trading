"""Paired no-AGT advice, isolated histories, and a shared race-safe spending cap."""
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from contextlib import redirect_stdout
import copy
from decimal import Decimal
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from trading_lab.analysis import read_rounds

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT/'results/buy_sell_hold/gpt-pot-10-loss-2-no-agt-all-50-percent-after-15-2026-12-10/run.py'
spec = importlib.util.spec_from_file_location('no_agt_pot_tests', PATH)
study = importlib.util.module_from_spec(spec)
spec.loader.exec_module(study)


class NoAGTPotTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries, cls.digest, cls.jobs = study.prepare_pair()
        legacy = tempfile.TemporaryDirectory()
        cls.addClassCleanup(legacy.cleanup)
        root = Path(legacy.name)
        for source,config,_,_ in cls.entries:
            cfg=copy.deepcopy(config)
            cfg.pop('initial_accuracy',None)
            loss=cfg['incorrect_penalty']
            cfg['source']=str((source/cfg['source']).resolve())
            cfg['paired_experiment']=f'../loss-{7-loss}'
            folder=root/f'loss-{loss}';folder.mkdir()
            (folder/'config.json').write_text(json.dumps(cfg))
        cls.legacy_entries,cls.legacy_digest,cls.legacy_jobs=study.prepare_pair(root/'loss-2')

    def test_only_original_agt_changes_and_both_penalties_use_identical_advice(self):
        self.assertEqual(len(self.legacy_jobs), 702)
        self.assertEqual(len({study.game_key(j) for j in self.legacy_jobs}), 702)
        self.assertEqual(sum(j['end'] for j in self.legacy_jobs if j['spec']['kind']=='openai'), 16380)
        cfg = self.legacy_entries[0][1]
        _, _, original = study.control.prepare(PATH.parent/cfg['source'])
        old = {study.control.game_key(j): j for j in original}
        paired = {}
        for job in self.legacy_jobs:
            key = study.control.game_key(job);before = old[key]
            c = job['context'];n,s = c['n_employees'],c['seed']
            assignment = cfg['replacement']['by_setup'][f'{n}:{s}'];employee = assignment['employee']
            self.assertEqual(next(e.employee_id for e in before['employees'] if e.strategy=='agt'), employee)
            self.assertEqual(job['truth'], before['truth'])
            self.assertNotIn('prefix', job)
            self.assertEqual(sum(e.strategy=='gt' for e in job['employees']), 1)
            self.assertFalse(any(e.strategy=='agt' for e in job['employees']))
            self.assertEqual(job['votes'][15:], before['votes'][15:])
            self.assertEqual(sum(v[employee]==t for v,t in zip(job['votes'][:15],job['truth'][:15])), assignment['correct_count'])
            self.assertGreater(assignment['correct_count'], 0)
            self.assertLess(assignment['correct_count'], 15)
            for previous,current in zip(before['votes'][:15],job['votes'][:15]):
                self.assertEqual({e:v for e,v in previous.items() if e!=employee},
                                 {e:v for e,v in current.items() if e!=employee})
            self.assertEqual(study.observation(job,1,[])['history'], [])
            if key in paired:
                self.assertEqual(job['votes'], paired[key]['votes'])
                self.assertEqual(job['employees'], paired[key]['employees'])
            paired[key] = job
        self.assertEqual(len(cfg['replacement']['by_setup']), 39)
        # Preserve the prompt snapshots from the replaced AGT experiments.
        prompt_digests = {
            2: '0f482df6d307dd7ca9698cb42c566ad7ceeb366d6e2eb5c8bd3d4c82ee98c1c0',
            5: 'e0dd1d3fbd847adbbcef76cb868edb16f8cf3700c2886f15a7359bc54a0691df',
        }
        for _,config,_,_ in self.entries:
            loss=config['incorrect_penalty']
            self.assertEqual(hashlib.sha256(json.dumps(config['prompts'],sort_keys=True).encode()).hexdigest(),
                             prompt_digests[loss])

    def fixture(self, root, kinds=('openai',), cap=1):
        entries,jobs=[],[]
        for _,config,_,group in self.entries:
            loss=config['incorrect_penalty'];folder=root/f'loss-{loss}';folder.mkdir()
            cfg={**config,'seeds':[11],'combined_budget_usd':cap,'budget_group':'fixture-pair',
                 'initial_accuracy':study.initial_accuracy_spec()}
            (folder/'config.json').write_text(json.dumps(cfg))
            selected=[]
            for kind in kinds:
                job=copy.deepcopy(next(j for j in group if j['spec']['kind']==kind and
                    (kind!='openai' or j['spec']['model']=='gpt-4o')))
                job['truth']=[1]*30
                selected.append(job);jobs.append(job)
            entries.append((folder,cfg,'fixture',selected))
        return entries,jobs

    def execute(self, entries, jobs, state, factory):
        with patch.object(study,'prepare_pair',return_value=(entries,'fixture',jobs)),redirect_stdout(io.StringIO()):
            return study.run(entries[0][0],2,state,factory)

    def test_negative_balances_are_isolated_and_paid_responses_recover_without_rebilling(self):
        calls=[]
        pots={2:[10,11,11,9,7,5,3,1],5:[10,11,11,6,1]}
        def create(**request):
            loss=2 if 'subtracts $2' in request['instructions'] else 5
            number=int(re.findall(r'Round (\d+)\nCurrent pot:',request['input'])[-1])
            calls.append((loss,number))
            self.assertIn(f'Current pot: ${pots[loss][number-1]}',request['input'])
            action='Buy' if number==1 else 'Hold' if number==2 else 'Sell'
            return SimpleNamespace(id=f'{loss}-{number}',model='gpt-4o',status='completed',output_text=action,
                output=[],usage={'input_tokens':500,'output_tokens':2,'input_tokens_details':{'cached_tokens':0}})
        factory=lambda spec:SimpleNamespace(responses=SimpleNamespace(create=create),close=lambda:None)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);entries,jobs=self.fixture(root);state=root/'state'
            first=self.execute(entries,jobs,state,factory)
            self.assertEqual(first['completed_games'],2)
            self.assertEqual(first['decisions'],13)
            for loss,ending,rounds in ((2,-1,8),(5,-4,5)):
                rows=read_rounds(root/f'loss-{loss}'/'rounds.csv')
                self.assertEqual(len(rows),rounds)
                self.assertEqual(rows[-1]['pot_after'],ending)
                self.assertEqual(first['experiments'][str(loss)]['bankrupt_api_games'],1)
            store=study.HoldStore(state/'fixture-pair/state.sqlite3','fixture',1)
            for job in jobs:
                final=8 if job['incorrect_penalty']==2 else 5
                with store.db:
                    store.db.execute('DELETE FROM decisions WHERE branch=? AND round=?',(study.game_key(job),final))
            store.db.close()
            second=self.execute(entries,jobs,state,factory)
            self.assertEqual(len(calls),13)
            self.assertEqual(second['attempts'],13)
            self.assertEqual(second['estimated_cost_usd'],first['estimated_cost_usd'])
            self.assertEqual(sum(Decimal(v['estimated_cost_usd']) for v in second['experiments'].values()),
                             Decimal(second['estimated_cost_usd']))

    def test_combined_cap_is_atomic_across_penalties(self):
        request={'model':'gpt-4o','instructions':'test','input':'test','max_output_tokens':20}
        reservation=study.base.request_reservation(request)
        cap=Decimal(2*reservation-1)/study.base.NANO
        with tempfile.TemporaryDirectory() as temp:
            store=study.HoldStore(Path(temp)/'state.sqlite3','fixture',cap)
            def reserve(loss):
                try:return store.reserve(request,f'{loss}|gpt-4o|5|11',1)
                except study.base.BudgetStopped:return None
            with ThreadPoolExecutor(max_workers=2) as pool:
                results=list(pool.map(reserve,(2,5)))
            self.assertEqual(sum(x is not None for x in results),1)
            self.assertEqual(store.snapshot()['attempts'],1)
            self.assertLessEqual(store.total,store.cap)
            store.db.close()

    def test_cap_blocks_both_paid_variants_and_finishes_both_free_controls(self):
        def deny(spec):
            return SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:self.fail('Over-cap request')),close=lambda:None)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);entries,jobs=self.fixture(root,('openai','majority'),1e-9)
            result=self.execute(entries,jobs,root/'state',deny)
            self.assertTrue(result['stopped'])
            self.assertEqual(result['attempts'],0)
            self.assertEqual(result['completed_games'],2)
            for data in result['experiments'].values():
                self.assertEqual(data['completed_games'],1)
                self.assertEqual(data['completed_api_games'],0)

    def test_full_history_survives_round_16_without_switch_or_replacement_labels(self):
        calls=[]
        def create(**request):
            loss=2 if 'subtracts $2' in request['instructions'] else 5
            number=int(re.findall(r'Round (\d+)\nCurrent pot:',request['input'])[-1])
            calls.append((loss,number,request))
            return SimpleNamespace(id=f'{loss}-{number}',model='gpt-4o',status='completed',output_text='Hold',
                output=[],usage={'input_tokens':500,'output_tokens':2,'input_tokens_details':{'cached_tokens':0}})
        factory=lambda spec:SimpleNamespace(responses=SimpleNamespace(create=create),close=lambda:None)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);entries,jobs=self.fixture(root)
            result=self.execute(entries,jobs,root/'state',factory)
            self.assertEqual(result['completed_games'],2)
            self.assertEqual(Counter(loss for loss,_,_ in calls),{2:30,5:30})
            for loss,number,request in calls:
                if number!=16:continue
                self.assertEqual(request['input'].count('Your decision: Hold'),15)
                self.assertEqual(request['input'].count('Optimal choice:'),15)
                self.assertIn('Current pot: $10',request['input'])
                self.assertNotIn('rank',request['input'].lower())
                for word in ('AGT','replacement','50%','switch'):
                    self.assertNotIn(word,request['input']+request['instructions'])

    def test_pair_requires_matching_budget_and_configuration_fingerprint(self):
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);paths=[]
            for _,config,_,_ in self.entries:
                loss=config['incorrect_penalty'];folder=root/f'loss-{loss}';folder.mkdir();paths.append(folder)
                cfg={**config,'source':str((PATH.parent/config['source']).resolve()),'paired_experiment':f'../loss-{7-loss}',
                     'initial_accuracy':study.initial_accuracy_spec()}
                (folder/'config.json').write_text(json.dumps(cfg))
            _,one,_=study.prepare_pair(paths[0])
            _,two,_=study.prepare_pair(paths[1]);self.assertEqual(one,two)
            changed=json.loads((paths[1]/'config.json').read_text());changed['combined_budget_usd']=301
            (paths[1]/'config.json').write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError,'share advice and one budget'):
                study.prepare_pair(paths[0])
            (paths[1]/'config.json').write_text(json.dumps({**changed,'combined_budget_usd':300}))
            (paths[0]/'rounds.csv').write_text('already saved')
            with self.assertRaisesRegex(ValueError,'without the shared ledger'):
                study.run(paths[0],state_root=root/'state')

    def test_corrected_quotas_cover_initial_15_and_make_gt_uniquely_perfect(self):
        expected={5:[0,4,8,11,15],9:[0,2,4,6,8,9,11,13,15],
                  15:[0,1,2,3,4,5,6,8,9,10,11,12,13,14,15]}
        original={study.game_key(j):j for j in self.legacy_jobs}
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp)
            for _,config,_,_ in self.entries:
                loss=config['incorrect_penalty'];folder=root/f'loss-{loss}';folder.mkdir()
                cfg={**config,'source':str((PATH.parent/config['source']).resolve()),
                     'paired_experiment':f'../loss-{7-loss}', 'combined_budget_usd':None,
                     'budget_group':'corrected-initial-15', 'initial_accuracy':study.initial_accuracy_spec()}
                (folder/'config.json').write_text(json.dumps(cfg))
            entries,digest,jobs=study.prepare_pair(root/'loss-2')
            self.assertNotEqual(digest,self.digest)
            self.assertEqual(len(jobs),702)
            paired={}
            for job in jobs:
                old=original[study.game_key(job)];c=job['context'];n,s=c['n_employees'],c['seed']
                scores={e.employee_id:sum(v[e.employee_id]==t for v,t in zip(job['votes'][:15],job['truth'][:15]))
                        for e in job['employees']}
                replacement=entries[0][1]['replacement']['by_setup'][f'{n}:{s}']
                self.assertEqual(sorted(scores.values()),sorted(expected[n][1:]+[replacement['correct_count']]))
                gt=next(e.employee_id for e in job['employees'] if e.strategy=='gt')
                self.assertEqual([e for e,k in scores.items() if k==15],[gt])
                self.assertTrue(all(k>0 for k in scores.values()))
                self.assertEqual(job['truth'],old['truth'])
                self.assertEqual(job['votes'][15:],old['votes'][15:])
                key=n,s
                if key in paired:self.assertEqual(job['votes'],paired[key])
                paired[key]=job['votes']
                self.assertEqual(job['spec'],old['spec'])
                self.assertEqual(study.observation(job,1,[])['history'],[])
            with self.assertRaisesRegex(ValueError,'approved additional spending cap'):
                study.run(root/'loss-2',client_factory=lambda _:self.fail('Unapproved API spend'))
            config=json.loads((root/'loss-2/config.json').read_text())
            config['initial_accuracy']['rounds']=30
            (root/'loss-2/config.json').write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError,'exactly the first 15 rounds'):
                study.prepare(root/'loss-2')

    def test_legacy_results_can_be_analyzed_but_not_used_for_new_paid_runs(self):
        with patch.object(study,'prepare_pair',return_value=(self.legacy_entries,self.legacy_digest,self.legacy_jobs)), \
                self.assertRaisesRegex(ValueError,'New paid runs require initial_accuracy'):
            study.run(client_factory=lambda _:self.fail('Legacy experiment must not make API calls'))


if __name__=='__main__':unittest.main()
