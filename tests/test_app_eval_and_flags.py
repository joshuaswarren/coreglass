"""Browser regressions for eval output and CLI flag spellings / repeated choices."""

import json
import unittest
from unittest import mock

from coreglass import app_tools, eval as evaluator
from coreglass.__main__ import build_parser
from test_app_output import job, needs_node, page, printed, shown, words


@needs_node
class EvalOutput(unittest.TestCase):
    def test_eval_displays_percent_and_token_cost_without_changing_other_sections(self):
        # Stand in for the host run, not the receipt producer: both CLI output modes use the actual evaluator.
        runs = [{"label": "capped", "result": {"finish_reason": "length"}},
                {"label": "short", "result": {"finish_reason": "stop", "prompt_tokens": 100, "gen_tokens": 50}},
                {"label": "long", "result": {"finish_reason": "stop", "prompt_tokens": 150, "gen_tokens": 21}},
                {"label": "legacy", "result": {}}]
        with mock.patch.object(evaluator, "host_eval", return_value=(runs, [], [], "fake-host")):
            code, stdout, stderr = printed("eval", "--host", "fake-host", "--json")
            summary_code, summary, summary_stderr = printed("eval", "--host", "fake-host")
        self.assertEqual((code, summary_code), (0, 0), (stderr, summary_stderr))
        self.assertIn("at-cap 1 of 3 (33.3%), stop-at-success cost 160.5 tok mean", summary)
        text = words(shown(job(command="eval", json=json.loads(stdout)))[0])
        self.assertIn("At-cap rate 33.3% (1 of 3 classified; 4 total runs)", text)
        self.assertIn("Stop-at-success cost 160.5 tokens (mean)", text)
        self.assertIn("Stop runs 2", text)
        self.assertIn("nanoclimb score", text)
        self.assertIn("no scoreable rows", text)

    def test_unknown_and_zero_cap_are_different_and_offline_reports_work(self):
        receipt = {"schema": "coreglass/eval/v1", "streaming": {"prov": "measured", "bucket_s": 5}}
        cap = {"runs": 1, "decided": 0, "at_cap": 0, "at_cap_rate": None,
               "stop_runs": 0, "stop_success_tokens_mean": None}
        offline, unknown, zero = (words(markup) for markup in shown(
            job(command="eval", json=receipt),
            job(command="eval", json={**receipt, "output_cap": cap}),
            job(command="eval", json={**receipt, "output_cap": {**cap, "decided": 1, "at_cap_rate": 0}}),
        ))
        self.assertIn("bucket_s 5", offline)
        self.assertNotIn("At-cap rate", offline)
        self.assertIn("At-cap rate not measured (0 of 0 classified; 1 total runs)", unknown)
        self.assertIn("Stop-at-success cost not measured", unknown)
        self.assertIn("At-cap rate 0.0% (0 of 1 classified; 1 total runs)", zero)


@needs_node
class FlagForms(unittest.TestCase):
    def test_alternate_flag_finds_the_tool_and_shares_the_same_field(self):
        roofline = next(c for g in app_tools.catalog(build_parser()) for c in g["commands"] if c["command"] == "roofline")
        stage, tools = page(f"""
            menu.groups=[{{group:'test',commands:[{json.dumps(roofline)}]}}];
            find('#toolq').value='--profile';renderTools();showTool(0,0);
            return [find('#stage').innerHTML,find('#tools').innerHTML];
        """)
        self.assertIn('data-command="roofline"', tools)
        self.assertIn('data-f="--gpu"', stage)
        self.assertNotIn('data-f="--profile"', stage)
        self.assertIn('Also --profile.', stage)

    def test_repeated_choices_keep_order_and_duplicates_on_reopen_and_submit(self):
        parser = build_parser()
        tco = next(c for g in app_tools.catalog(parser) for c in g["commands"] if c["command"] == "tco")
        refs = ["rtx_5060_ti", "apple_m1", "rtx_5060_ti"]  # nonalphabetical and repeated, unlike a multiple select
        values = {"--tok-s": "30", "--device": "apple_m4_max", "--ref": refs, "--json": True}
        restored = page(f"""
            const c={json.dumps(tco)}, input={json.dumps(values)};
            openStage('tool',()=>card(c,{{typed:true,values:input}}));
            const markup=find('#stage').innerHTML;
            const ref=/<textarea data-f="--ref"[^>]*>([^]*?)<\\/textarea>/.exec(markup);
            if(!ref)throw Error('--ref cannot restore ordered values');
            find('#card0').querySelectorAll=()=>c.fields.map(f=>({{dataset:{{f:f.name}},
                value:f.name==='--ref'?ref[1]:input[f.name]||'',checked:!!input[f.name]}}));
            return values(0);
        """)
        self.assertEqual(restored["--ref"], refs)
        typed = ["tco", "--tok-s", "30", "--device", "apple_m4_max", "--json"]
        for ref in refs:
            typed.extend(["--ref", ref])
        cli = printed(*typed)
        self.assertEqual(cli[0], 0, cli[2])
        self.assertEqual(json.loads(cli[1])["refs"], refs)
        self.assertEqual(printed(*app_tools.argv(parser, "tco", restored)), cli)
