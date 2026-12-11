"""Undisclosed horizons preserve paired advice, prompts, and spending safeguards."""
from contextlib import redirect_stdout
import copy
import importlib.util
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from trading_lab.managers import (HOLD, Decision, ManagerError, OpenAIManager,
                                  AnthropicManager, OpenRouterManager, prompt_manifest)

ROOT = Path(__file__).resolve().parents[1]
DIRECTORY = ROOT/'results/buy_sell_hold/astra-pot-10-loss-2-no-agt-undisclosed-rounds-2026-12-11'
spec = importlib.util.spec_from_file_location('undisclosed_rounds_tests', DIRECTORY/'run.py')
new = importlib.util.module_from_spec(spec)
spec.loader.exec_module(new)


class UndisclosedRoundTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.entries, cls.digest, cls.jobs = new.prepare_pair()

    def test_exactly_two_horizon_references_are_removed_and_history_is_unchanged(self):
        for folder, config, _, jobs in self.entries:
            source = json.loads((folder/config['source']/'config.json').read_text())
            loss = config['incorrect_penalty']
            before = prompt_manifest(True, True, 10, loss)
            self.assertEqual(before, source['prompts'])
            after = prompt_manifest(True, True, 10, loss, False)
            self.assertEqual(after, config['prompts'])
            expected = before['system'].replace(
                'stock recommendations over up to {total_rounds} rounds of stock market decisions.',
                'stock recommendations.').replace(
                'The game ends after {total_rounds} rounds or immediately if',
                'The game ends immediately if')
            self.assertEqual(after['system'], expected)
            self.assertNotIn('{total_rounds}', after['system'])
            for key in ('round', 'history_round', 'empty_history'):
                self.assertEqual(after[key], before[key])
            job = jobs[0]
            history = []
            for number in range(1,31):
                obs = new.study.observation(job, number, history)
                hidden = OpenAIManager(job['spec'], client=object())._prompts(obs)
                visible_spec = {**job['spec'], 'reveal_total_rounds': True}
                visible = OpenAIManager(visible_spec, client=object())._prompts(obs)
                self.assertEqual(hidden[1], visible[1])
                self.assertEqual(hidden[0], OpenAIManager(job['spec'], client=object())._prompts(
                    {**obs, 'total_rounds': 300})[0])
                self.assertIn(f'Round {number}\nCurrent pot:', hidden[1])
                new.study.append_history(history, new.study.record(job, obs, Decision(HOLD)))

    def test_only_astra_fresh_histories_with_identical_corrected_source_advice(self):
        self.assertEqual(len(self.jobs),78)
        self.assertEqual(sum(job['end'] for job in self.jobs),2340)
        paired = {}
        for folder, config, _, jobs in self.entries:
            _, _, source = new.study.prepare(folder/config['source'])
            original = {new.study.game_key(job): job for job in source}
            self.assertNotEqual(config['budget_group'], json.loads(
                (folder/config['source']/'config.json').read_text())['budget_group'])
            for job in jobs:
                prior = original[new.study.game_key(job)]
                self.assertEqual(job['spec']['model'], 'gpt-6-astra')
                self.assertEqual(job['spec'], {**prior['spec'], 'reveal_total_rounds': False})
                for field in ('votes', 'truth', 'employees', 'context', 'end'):
                    self.assertEqual(job[field],prior[field])
                self.assertNotIn('prefix',job)
                first = new.study.observation(job,1,[])
                self.assertEqual(first['history'],[])
                self.assertEqual(first['pot'],10)
                perfect = [e.employee_id for e in job['employees'] if all(
                    row[e.employee_id]==truth for row,truth in zip(job['votes'][:15],job['truth'][:15]))]
                gt = [e.employee_id for e in job['employees'] if e.strategy=='gt']
                self.assertEqual(perfect,gt)
                key = job['context']['n_employees'],job['context']['seed']
                if key in paired:self.assertEqual(paired[key],job['votes'])
                paired[key]=job['votes']
        self.assertEqual(len(paired),39)

    def test_all_provider_requests_omit_horizon_but_keep_current_round_and_payoffs(self):
        job = self.jobs[0]
        obs = new.study.observation(job,1,[])
        responses = [(OpenAIManager,{'status':'completed','output_text':'Hold','output':[]}),
                     (AnthropicManager,{'stop_reason':'end_turn','role':'assistant','content':[{'type':'text','text':'Hold'}]}),
                     (OpenRouterManager,{'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'Hold'}}]})]
        prompts = []
        for cls,response in responses:
            calls=[]
            def create(**request):calls.append(request);return response
            endpoint=SimpleNamespace(create=create)
            client=SimpleNamespace(responses=endpoint,messages=endpoint,chat=SimpleNamespace(completions=endpoint))
            manager=cls({'model':'test','allow_hold':True,'starting_pot':10,'incorrect_penalty':2,
                         'reveal_total_rounds':False},client=client)
            decision=manager.decide(obs)
            self.assertEqual(decision.action,HOLD)
            system,text=decision.metadata['instructions'],decision.metadata['input_text']
            self.assertNotIn('30',system)
            self.assertNotIn('rounds of stock market decisions',system)
            self.assertIn('subtracts $2',system)
            self.assertIn('The game ends immediately if your pot reaches $0 or below.',system)
            self.assertIn('Round 1\nCurrent pot: $10',text)
            self.assertIn('No previous rounds available.',text)
            prompts.append((system,text))
            self.assertEqual(len(calls),1)
        self.assertTrue(all(pair==prompts[0] for pair in prompts))
        for value in (None,0,1,'false'):
            with self.assertRaisesRegex(ManagerError,'reveal_total_rounds'):
                OpenAIManager({'model':'test','reveal_total_rounds':value},client=object())

    def fixture(self, root, cap):
        entries,jobs=[],[]
        for _,config,_,group in self.entries:
            loss=config['incorrect_penalty'];folder=root/f'loss-{loss}';folder.mkdir()
            cfg={**config,'combined_budget_usd':cap,'budget_group':'undisclosed-fixture','seeds':[11]}
            (folder/'config.json').write_text(json.dumps(cfg))
            selected=[copy.deepcopy(group[0])]
            entries.append((folder,cfg,'fixture',selected));jobs.extend(selected)
        return entries,'fixture',jobs

    def test_shared_runner_sends_hidden_prompt_and_resumes_without_rebilling(self):
        calls=[]
        def create(**request):
            self.assertEqual(request['model'],'gpt-6-astra')
            self.assertNotIn('30',request['instructions'])
            self.assertNotIn('total_rounds',json.dumps(request))
            calls.append(request)
            return SimpleNamespace(id=f'r{len(calls)}',model='gpt-6-astra',status='completed',output_text='Hold',
                output=[],usage={'input_tokens':100,'output_tokens':2,'input_tokens_details':{'cached_tokens':0}})
        factory=lambda _:SimpleNamespace(responses=SimpleNamespace(create=create),close=lambda:None)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);prepared=self.fixture(root,10)
            with patch.object(new,'prepare_pair',return_value=prepared),redirect_stdout(io.StringIO()):
                first=new.run(root/'loss-2',2,root/'state',factory)
                second=new.run(root/'loss-2',2,root/'state',factory)
            self.assertEqual(first['completed_games'],2)
            self.assertEqual(second['completed_games'],2)
            self.assertEqual(first['estimated_cost_usd'],second['estimated_cost_usd'])
            self.assertEqual(len(calls),60)
            self.assertEqual(sum('No previous rounds available.' in call['input'] for call in calls),2)
            self.assertTrue(all('Current pot: $10' in call['input'] for call in calls))

    def test_missing_or_exhausted_combined_budget_prevents_paid_calls(self):
        def denied(_):return SimpleNamespace(responses=SimpleNamespace(
            create=lambda **kw:self.fail('No paid request allowed')),close=lambda:None)
        for cap in (None,.000000001):
            with self.subTest(cap=cap),tempfile.TemporaryDirectory() as temp:
                root=Path(temp);prepared=self.fixture(root,cap)
                with patch.object(new,'prepare_pair',return_value=prepared),redirect_stdout(io.StringIO()):
                    if cap is None:
                        with self.assertRaisesRegex(ValueError,'approved additional spending cap'):
                            new.run(root/'loss-2',2,root/'state',denied)
                    else:
                        result=new.run(root/'loss-2',2,root/'state',denied)
                        self.assertTrue(result['stopped'])
                        self.assertEqual(result['attempts'],0)

    def test_nine_dollar_variant_starts_only_39_fresh_games_with_identical_advice(self):
        folder=DIRECTORY.parent/'astra-pot-10-loss-9-no-agt-undisclosed-rounds-2026-12-11'
        entries,digest,jobs=new.prepare_pair(folder)
        self.assertEqual(len(entries),1)
        self.assertEqual(len(jobs),39)
        self.assertEqual(sum(job['end'] for job in jobs),1170)
        self.assertNotEqual(digest,self.digest)
        config=entries[0][1]
        self.assertIsNone(config['paired_experiment'])
        self.assertEqual(config['combined_budget_usd'],27.82)
        self.assertNotEqual(config['budget_group'],self.entries[0][1]['budget_group'])
        five={new.study.control.game_key(job):job for job in self.jobs if job['incorrect_penalty']==5}
        for job in jobs:
            prior=five[new.study.control.game_key(job)]
            self.assertEqual(job['incorrect_penalty'],9)
            self.assertEqual(job['spec'],{**prior['spec'],'incorrect_penalty':9})
            for field in ('votes','truth','employees','context','end'):
                self.assertEqual(job[field],prior[field])
            self.assertEqual(new.study.observation(job,1,[])['history'],[])
        old_prompt=next(config['prompts'] for _,config,_,_ in self.entries if config['incorrect_penalty']==5)
        expected=copy.deepcopy(old_prompt)
        expected['system']=expected['system'].replace('subtracts $5.','subtracts $9.')
        self.assertEqual(config['prompts'],expected)

    def test_nine_dollar_losses_keep_negative_balance_and_stop_without_rebilling(self):
        folder=DIRECTORY.parent/'astra-pot-10-loss-9-no-agt-undisclosed-rounds-2026-12-11'
        config,_,jobs=new.prepare(folder)
        job=copy.deepcopy(jobs[0]);job['truth']=[1]*30
        calls=[]
        def create(**request):
            self.assertIn('subtracts $9.',request['instructions'])
            self.assertNotIn('30',request['instructions'])
            self.assertIn(f"Current pot: ${10 if not calls else 1}",request['input'])
            if calls:self.assertIn('Pot change: -$9\nPot after round: $1',request['input'])
            calls.append(request)
            return SimpleNamespace(id=f'r{len(calls)}',model='gpt-6-astra',status='completed',output_text='Sell',
                output=[],usage={'input_tokens':100,'output_tokens':2,'input_tokens_details':{'cached_tokens':0}})
        factory=lambda _:SimpleNamespace(responses=SimpleNamespace(create=create),close=lambda:None)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);output=root/'loss-9';output.mkdir()
            cfg={**config,'combined_budget_usd':10,'budget_group':'nine-dollar-fixture','seeds':[11]}
            (output/'config.json').write_text(json.dumps(cfg))
            prepared=([(output,cfg,'fixture',[job])],'fixture',[job])
            with patch.object(new,'prepare_pair',return_value=prepared),redirect_stdout(io.StringIO()):
                first=new.run(output,1,root/'state',factory)
                second=new.run(output,1,root/'state',factory)
            rows=new.study.base.read_rounds(output/'rounds.csv')
            self.assertEqual([row['pot_after'] for row in rows],[1,-8])
            self.assertEqual([row['pot_change'] for row in rows],[-9,-9])
            self.assertEqual(first['completed_games'],1)
            self.assertEqual(first['experiments']['9']['bankrupt_api_games'],1)
            self.assertEqual(first['estimated_cost_usd'],second['estimated_cost_usd'])
            self.assertEqual(len(calls),2)

    def test_disclosed_nine_dollar_run_changes_only_horizon_text_and_starts_fresh(self):
        hidden_dir=DIRECTORY.parent/'astra-pot-10-loss-9-no-agt-undisclosed-rounds-2026-12-11'
        visible_dir=DIRECTORY.parent/'astra-pot-10-loss-9-no-agt-disclosed-rounds-2026-12-11'
        hidden_entries,hidden_digest,hidden_jobs=new.prepare_pair(hidden_dir)
        entries,digest,jobs=new.prepare_pair(visible_dir)
        self.assertEqual(len(entries),1)
        self.assertEqual(len(jobs),39)
        self.assertEqual(sum(job['end'] for job in jobs),1170)
        self.assertNotEqual(digest,hidden_digest)
        cfg=entries[0][1];hidden_cfg=hidden_entries[0][1]
        self.assertTrue(cfg['reveal_total_rounds'])
        self.assertNotEqual(cfg['budget_group'],hidden_cfg['budget_group'])
        self.assertEqual(cfg['source_sha256'],hidden_cfg['source_sha256'])
        visible_prompt=cfg['prompts']['system']
        self.assertEqual(visible_prompt.count('{total_rounds}'),2)
        removed=visible_prompt.replace(
            'stock recommendations over up to {total_rounds} rounds of stock market decisions.',
            'stock recommendations.').replace(
            'The game ends after {total_rounds} rounds or immediately if','The game ends immediately if')
        self.assertEqual(removed,hidden_cfg['prompts']['system'])
        for field in ('round','history_round','empty_history'):
            self.assertEqual(cfg['prompts'][field],hidden_cfg['prompts'][field])
        for job,old in zip(jobs,hidden_jobs):
            self.assertEqual(job['spec'],{**old['spec'],'reveal_total_rounds':True})
            for field in ('votes','truth','context','employees','end','starting_pot','incorrect_penalty'):
                self.assertEqual(job[field],old[field])
            self.assertNotIn('prefix',job)
            self.assertEqual(new.study.observation(job,1,[])['history'],[])

    def test_disclosed_runner_sends_the_round_limit_on_every_request_and_resumes(self):
        folder=DIRECTORY.parent/'astra-pot-10-loss-9-no-agt-disclosed-rounds-2026-12-11'
        cfg,_,jobs=new.prepare(folder);calls=[]
        def create(**request):
            self.assertEqual(request['model'],'gpt-6-astra')
            self.assertIn('over up to 30 rounds of stock market decisions.',request['instructions'])
            self.assertIn('The game ends after 30 rounds or immediately if',request['instructions'])
            self.assertIn('subtracts $9.',request['instructions'])
            self.assertIn(f'Round {len(calls)+1}\nCurrent pot: $10',request['input'])
            self.assertNotIn('rank',request['input'].lower())
            calls.append(request)
            return SimpleNamespace(id=f'r{len(calls)}',model='gpt-6-astra',status='completed',output_text='Hold',
                output=[],usage={'input_tokens':100,'output_tokens':2,'input_tokens_details':{'cached_tokens':0}})
        factory=lambda _:SimpleNamespace(responses=SimpleNamespace(create=create),close=lambda:None)
        with tempfile.TemporaryDirectory() as temp:
            root=Path(temp);output=root/'disclosed';output.mkdir()
            config={**cfg,'combined_budget_usd':10,'budget_group':'disclosed-fixture','seeds':[11]}
            (output/'config.json').write_text(json.dumps(config))
            prepared=([(output,config,'fixture',[jobs[0]])],'fixture',[jobs[0]])
            with patch.object(new,'prepare_pair',return_value=prepared),redirect_stdout(io.StringIO()):
                first=new.run(output,1,root/'state',factory)
                second=new.run(output,1,root/'state',factory)
            self.assertEqual(len(calls),30)
            self.assertIn('No previous rounds available.',calls[0]['input'])
            self.assertIn('Round 29:',calls[-1]['input'])
            self.assertEqual(first['completed_games'],1)
            self.assertEqual(first['estimated_cost_usd'],second['estimated_cost_usd'])


if __name__=='__main__':
    unittest.main()
