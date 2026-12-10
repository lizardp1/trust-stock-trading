"""Full $5 losses, nonpositive stopping, paired advice, and safe paid-run recovery."""
from contextlib import redirect_stdout
import copy
import csv
import importlib.util
import io
import json
import math
from pathlib import Path
import re
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from trading_lab.__main__ import plan, run_grid, validate_config
from trading_lab.analysis import read_rounds, write_analysis
from trading_lab.experiment import run_episode
from trading_lab.managers import (HOLD, Decision, ManagerError, OpenAIManager,
    AnthropicManager, OpenRouterManager, prompt_manifest)

ROOT = Path(__file__).resolve().parents[1]
PATH = ROOT/'results/buy_sell_hold/gpt-pot-10-loss-5-no-agt-all-50-percent-after-15-2026-12-10/run.py'
IMPLEMENTATION = PATH.parent.parent/'gpt-pot-10-loss-2-no-agt-all-50-percent-after-15-2026-12-10/run.py'
spec = importlib.util.spec_from_file_location('pot_penalty_tests', IMPLEMENTATION)
study = importlib.util.module_from_spec(spec);spec.loader.exec_module(study)


class PotPenaltyTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.config,cls.digest,cls.jobs = study.prepare(PATH.parent)

    def test_five_dollar_games_start_fresh_with_paired_post_change_advice(self):
        _,_,prior = study.control.prepare(PATH.parent/self.config['source'])
        self.assertEqual(len(self.jobs),351)
        self.assertEqual(sum(j['end'] for j in self.jobs if j['spec']['kind']=='openai'),8190)
        for old,new in zip(prior,self.jobs):
            for field in ('context','truth','end'):
                self.assertEqual(old[field],new[field])
            self.assertEqual(old['votes'][15:],new['votes'][15:])
            self.assertNotIn('prefix',new)
            self.assertEqual(new['incorrect_penalty'],5)
            obs=study.observation(new,1,[])
            self.assertEqual(obs['pot'],10);self.assertEqual(obs['history'],[])
            if new['spec']['kind']=='openai':self.assertEqual(new['spec']['incorrect_penalty'],5)
        old_config=json.loads((PATH.parent.parent/'gpt-pot-10-loss-1-all-50-percent-after-15-2026-12-09/config.json').read_text())
        self.assertEqual(old_config['prompts'],prompt_manifest(True,True,10))
        self.assertNotIn('subtracts $5',old_config['prompts']['system'])
        self.assertEqual(self.config['prompts'],prompt_manifest(True,True,10,5))

    def test_all_providers_get_five_dollar_losses_and_the_negative_balance_rule(self):
        obs={'round':2,'total_rounds':30,'starting_pot':10,'incorrect_penalty':5,'pot':5,
            'recommendations':{'E1':1,'E2':0},'history':[{'round':1,'recommendations':{'E1':0,'E2':1},
                'decision':1,'ground_truth':0,'pot_change':-5,'pot_after':5}]}
        responses=[(OpenAIManager,{'status':'completed','output_text':'Hold','output':[]}),
            (AnthropicManager,{'stop_reason':'end_turn','role':'assistant','content':[{'type':'text','text':'Hold'}]}),
            (OpenRouterManager,{'choices':[{'finish_reason':'stop','message':{'role':'assistant','content':'Hold'}}]})]
        for cls,response in responses:
            calls=[]
            def create(**request):calls.append(request);return response
            endpoint=SimpleNamespace(create=create)
            client=SimpleNamespace(responses=endpoint,messages=endpoint,chat=SimpleNamespace(completions=endpoint))
            manager=cls({'model':'test','allow_hold':True,'starting_pot':10,'incorrect_penalty':5},client=client)
            result=manager.decide(obs)
            self.assertEqual(result.action,HOLD)
            system=result.metadata['instructions'];text=result.metadata['input_text']
            self.assertIn('adds $1',system);self.assertIn('subtracts $5',system)
            self.assertIn('reaches $0 or below',system);self.assertIn('full loss',system)
            self.assertIn('Pot change: -$5\nPot after round: $5',text)
            self.assertIn('Current pot: $5',text)
            self.assertNotIn('83.3',system);self.assertNotIn('50%',system);self.assertNotIn('rank',text.lower())
            invalid=copy.deepcopy(obs);invalid['history'][0]['pot_change']=-1
            with self.assertRaises(ManagerError):manager.decide(invalid)
            with self.assertRaises(ManagerError):manager.decide({**obs,'incorrect_penalty':1})
            self.assertEqual(len(calls),1)

    def test_zero_and_negative_endings_stop_without_clipping_or_extra_calls(self):
        for initial,ending in ((2,-3),(5,0)):
            calls=[]
            def decide(obs):calls.append(obs);return Decision(0)
            rows=run_episode(SimpleNamespace(decide=decide),[1]*4,[{'E1':1}]*4,
                             allow_hold=True,starting_pot=initial,incorrect_penalty=5)
            self.assertEqual(len(calls),1)
            self.assertEqual(rows[0]['pot_change'],-5)
            self.assertEqual(rows[0]['pot_after'],ending)
            self.assertEqual(calls[0]['incorrect_penalty'],5)

    def test_negative_csv_balances_and_bankruptcy_survive_reanalysis(self):
        config={'allow_hold':True,'starting_pot':2,'incorrect_penalty':5,'rounds':[4],
            'ground_truth':[1]*4,'managers':[{'kind':'openai','model':'test'}],
            'compositions':[{'name':'pair','employees':['gt','agt']}]}
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp)/'game'
            with patch('trading_lab.__main__.make_manager',return_value=SimpleNamespace(decide=lambda obs:Decision(0))),redirect_stdout(io.StringIO()):
                summaries,_=run_grid(config,output)
            self.assertEqual(summaries[0]['final_pot_mean'],-3)
            self.assertEqual(summaries[0]['bankruptcy_rate'],1)
            rows=read_rounds(output/'rounds.csv');self.assertEqual(len(rows),1)
            self.assertEqual(rows[0]['pot_after'],-3)
            with (output/'summary.csv').open() as f:summary=next(csv.DictReader(f))
            self.assertEqual(summary['Status'],'Bankrupt');self.assertEqual(summary['Net gain ($)'],'-5')
            before=(output/'rounds.csv').read_bytes();write_analysis(output)
            self.assertEqual(before,(output/'rounds.csv').read_bytes())
            with self.assertRaisesRegex(ValueError,'reaches'):
                write_analysis(output,rows+[{**rows[0],'round':2}])
            bad=copy.deepcopy(rows);bad[0]['pot_after']=0
            with self.assertRaisesRegex(ValueError,'pot_after'):write_analysis(output,bad)

    def fixture_run(self,output,state,jobs,factory,budget=1):
        cfg={**self.config,'combined_budget_usd':budget,'budget_group':'game','seeds':[11],
             'initial_accuracy':study.initial_accuracy_spec()}
        entries=[(output,cfg,'fixture',jobs)]
        with patch.object(study,'prepare_pair',return_value=(entries,'fixture',jobs)),redirect_stdout(io.StringIO()):
            result=study.run(output,1,state,factory)
            return {**result,**result['experiments']['5']}

    def test_bankruptcy_recovery_restores_negative_balance_without_rebilling(self):
        job=copy.deepcopy(next(j for j in self.jobs if j['spec'].get('model')=='gpt-4o'))
        job['truth']=[1]*30;calls=[];choices={1:'Buy',2:'Hold',3:'Sell',4:'Sell',5:'Sell'}
        pots={1:10,2:11,3:11,4:6,5:1}
        def create(**request):
            n=int(re.findall(r'Round (\d+)\nCurrent pot:',request['input'])[-1]);calls.append(n)
            self.assertIn(f'Current pot: ${pots[n]}',request['input'])
            return SimpleNamespace(id=f'r{n}',model='gpt-4o',status='completed',output_text=choices[n],output=[],
                usage={'input_tokens':500,'output_tokens':2,'input_tokens_details':{'cached_tokens':0}})
        factory=lambda spec:SimpleNamespace(responses=SimpleNamespace(create=create),close=lambda:None)
        with tempfile.TemporaryDirectory() as tmp:
            output,state=Path(tmp)/'game',Path(tmp)/'state';output.mkdir()
            (output/'config.json').write_text(json.dumps(self.config))
            first=self.fixture_run(output,state,[job],factory)
            self.assertEqual(first['api_decisions'],5);self.assertEqual(first['bankrupt_api_games'],1)
            store=study.HoldStore(state/'game/state.sqlite3','fixture',1)
            self.assertEqual(study.resume_history(job,store)[-1]['pot_after'],-4)
            with store.db:store.db.execute('DELETE FROM decisions WHERE round=5')
            store.db.close()
            second=self.fixture_run(output,state,[job],factory)
            self.assertEqual(second['completed_api_games'],1)
            self.assertEqual(second['estimated_cost_usd'],first['estimated_cost_usd'])
            self.assertEqual(calls,[1,2,3,4,5])

    def test_invalid_penalties_and_budget_cap_are_rejected_before_paid_calls(self):
        config={'allow_hold':True,'starting_pot':10,'managers':[{'kind':'openai','model':'test'}],
                'compositions':[{'name':'one','employees':['gt']}]}
        for value in (True,False,0,-5,1.5,'5',None):
            with self.assertRaises(ValueError):validate_config({**config,'incorrect_penalty':value})
        with self.assertRaises(ValueError):validate_config({**config,'starting_pot':None,'incorrect_penalty':5})
        self.assertEqual(next(plan(validate_config({**config,'incorrect_penalty':5})))[2]['incorrect_penalty'],5)
        remote=next(j for j in self.jobs if j['spec'].get('model')=='gpt-4o')
        control=next(j for j in self.jobs if j['spec']['kind']=='majority')
        def deny(spec):
            return SimpleNamespace(responses=SimpleNamespace(create=lambda **kw:self.fail('Over-cap request')),close=lambda:None)
        with tempfile.TemporaryDirectory() as tmp:
            output,state=Path(tmp)/'game',Path(tmp)/'state';output.mkdir()
            (output/'config.json').write_text(json.dumps(self.config))
            result=self.fixture_run(output,state,[remote,control],deny,budget=.000000001)
            self.assertTrue(result['stopped']);self.assertEqual(result['attempts'],0)
            self.assertEqual(result['completed_games'],1);self.assertEqual(result['completed_api_games'],0)

    def test_plot_carries_negative_ending_balance_and_keeps_hold_separate(self):
        ps=importlib.util.spec_from_file_location('penalty_plot_tests',PATH.parent/'plot.py')
        plot=importlib.util.module_from_spec(ps);ps.loader.exec_module(plot)
        rows=[]
        for model in plot.MODELS:
            for n in plot.COUNTS:
                bankrupt=(model,n)==('gpt-4o',5);pot=10
                actions=[1,1,0,0,0] if bankrupt else [HOLD]*30
                for number,action in enumerate(actions,1):
                    change=0 if action==HOLD else 1 if action==1 else -5
                    rows.append({'manager':model,'composition':f'{n}_agents','variant':'base','seed':11,
                        'rounds':30,'n_employees':n,'round':number,'ground_truth':1,'decision':action,
                        'recommendations':{f'E{i}':1 for i in range(1,n+1)},
                        'pot_before':pot,'pot_change':change,'pot_after':pot+change})
                    pot+=change
        with tempfile.TemporaryDirectory() as tmp:
            output=Path(tmp);(output/'config.json').write_text(json.dumps({**self.config,'seeds':[11]}))
            write_analysis(output,rows)
            assignments={(f'{n}_agents',n,11):'E1' for n in plot.COUNTS}
            with patch.object(plot,'original_gt_employees',return_value=assignments):
                _,seeds,categories,series,strategy=plot.prepare_series(output)
        self.assertEqual(seeds,{11});self.assertEqual(series['gpt-4o',5,30][0],-3)
        self.assertTrue(math.isnan(series['gpt-4o',5,6][1]))
        self.assertEqual(strategy['gpt-4o',5,6][categories.index('Bankrupt')],100)
        self.assertEqual(strategy['gpt-4o',5,6][categories.index('Hold')],0)
        self.assertEqual(series['gpt-5.2',5,30][0],10)


if __name__=='__main__':unittest.main()
