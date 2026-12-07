# Copyright 2026 Marvin Salimi. Licensed under the Apache License, Version 2.0 (see LICENSE).
"""CPU tests for the frame-weighted loss patch (docs/FINETUNE.md section 4).

The tests exercise the patched upstream trainer. Either put a patched copy named sft_candidate.py next to this
file, or set MOSS_TTS_DIR to a MOSS-TTS checkout at commit 934d6826; the upstream sft.py is then patched in
memory (prepare_training_patch.patch verifies its SHA-256 first). Needs torch.

  MOSS_TTS_DIR=/path/to/MOSS-TTS python -m unittest discover -s finetune/patches -p 'test_*.py'
"""
import ast
import os
import types
import unittest
from pathlib import Path
import torch
from prepare_training_patch import patch

HERE=Path(__file__).resolve().parent


def _candidate_source():
    local=HERE/'sft_candidate.py'
    if local.exists():
        return local.read_text()
    root=os.environ.get('MOSS_TTS_DIR')
    if not root:
        raise RuntimeError('Set MOSS_TTS_DIR to a MOSS-TTS checkout at 934d6826, or place sft_candidate.py here')
    return patch((Path(root)/'moss_tts_local_v1.5'/'finetuning'/'sft.py').read_text())


TREE=ast.parse(_candidate_source())
MAIN=next(n for n in TREE.body if isinstance(n,ast.FunctionDef) and n.name=='main')

def run_preflight(lengths,mode='frames',required=0,batch=1,sharded=False):
    start=next(i for i,n in enumerate(MAIN.body) if isinstance(n,ast.If) and ast.unparse(n.test)=='args.require_target_seconds < 0')
    end=next(i for i,n in enumerate(MAIN.body) if isinstance(n,ast.Assign) and any(isinstance(t,ast.Name) and t.id=='need_audio_tokenizer' for t in n.targets))
    env={'args':types.SimpleNamespace(require_target_seconds=required,loss_weighting=mode,per_device_batch_size=batch),'records':[{'audio_codes':[0]*n} for n in lengths], 'using_pre_sharded_files':sharded,'accelerator':types.SimpleNamespace(print=lambda *a:None)}
    exec(compile(ast.Module(body=MAIN.body[start:end],type_ignores=[]),'preflight','exec'),env)
    return env['mean_target_frames']

def scale(loss,labels,mean,mode='frames'):
    node=next(n for n in ast.walk(MAIN) if isinstance(n,ast.If) and ast.unparse(n.test)=="args.loss_weighting == 'frames'")
    env={'args':types.SimpleNamespace(loss_weighting=mode),'loss':loss,'batch':{'labels':labels},'mean_target_frames':mean}
    exec(compile(ast.Module(body=[node],type_ignores=[]),'scale','exec'),env)
    return env['loss']

class TrainingPatchTests(unittest.TestCase):
    def test_frame_objective_and_gradient_match_direct_pooling(self):
        # Different lengths and gradients: old row averaging differs; corrected
        # gradients match pooling all frames in this simple per-frame loss.
        p=torch.tensor(.4,requires_grad=True)
        lengths=[2,10];means=[(p-1)**2,(p+2)**2]
        weighted=[]
        for n,loss in zip(lengths,means):
            labels=torch.zeros((1,n+3,2),dtype=torch.long);labels[:,:3,:]=-100
            weighted.append(scale(loss,labels,sum(lengths)/2))
        actual=sum(weighted)/2
        direct=(lengths[0]*means[0]+lengths[1]*means[1])/sum(lengths)
        self.assertTrue(torch.allclose(actual,direct))
        a=torch.autograd.grad(actual,p,retain_graph=True)[0]
        b=torch.autograd.grad(direct,p)[0]
        self.assertTrue(torch.allclose(a,b))
    def test_prompt_padding_and_stop_are_excluded(self):
        labels=torch.full((1,15,2),-100,dtype=torch.long)
        labels[:,4:9,:]=0;labels[:,9,0]=1
        self.assertEqual(scale(torch.tensor(2.),labels,5).item(),2.)
    def test_original_mode_is_unchanged(self):
        loss=torch.tensor(2.)
        self.assertIs(scale(loss,torch.zeros(1,10,2),2,mode='rows'),loss)
    def test_duration_guard_rejects_short_only_curriculum(self):
        with self.assertRaisesRegex(ValueError,'No target reaches'):
            run_preflight([50,1124],required=210)
        self.assertEqual(run_preflight([50,3000],required=210),1525)
    def test_unsupported_batch_and_shards_fail(self):
        for kwargs in [{'batch':2},{'sharded':True}]:
            with self.assertRaisesRegex(ValueError,'batch size 1'):
                run_preflight([50,3000],**kwargs)
    def test_unknown_source_is_rejected(self):
        with self.assertRaises(ValueError):patch('unreviewed source')

if __name__=='__main__':unittest.main()
