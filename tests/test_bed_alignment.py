"""CPU regression tests for BED window alignment; no model weights needed.

A deterministic mock model encodes each token index in its logits, so any
coordinate mismatch is observable. Uses the real scorer module.
"""
import importlib.util
import inspect
import os
import random
import sys
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np
import pandas as pd
import torch
from Bio.Seq import Seq
from Bio.SeqRecord import SeqRecord
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
SOURCE = Path(os.environ.get("PLANTCAD_SCORER", ROOT / "src" / "zero_shot_score.py"))
spec = importlib.util.spec_from_file_location("scorer_under_test", SOURCE)
scorer = importlib.util.module_from_spec(spec)
spec.loader.exec_module(scorer)
scorer.tqdm = lambda x, **kw: x

class Tokenizer:
    mask_token_id = 5
    def get_vocab(self):
        return dict(zip("acgtn", range(5)))
    def encode_plus(self, seq, **kw):
        return {"input_ids": torch.tensor([[self.get_vocab().get(x.lower(), 4) for x in seq]])}

class PositionModel:
    def __call__(self, input_ids):
        b, length = input_ids.shape
        logits = torch.zeros(b, length, 6)
        logits[:, :, 0] = torch.arange(length) / 10
        return SimpleNamespace(logits=logits)

class Alignment(unittest.TestCase):
    def check_window(self, genome, start, end, step, masking):
        args = SimpleNamespace(contextSize=16, tokenIdx=7, stepSize=step, useMasking=masking)
        fasta = {"chr1": SeqRecord(Seq(genome), id="chr1")}
        bed = pd.DataFrame([("chr1", start, end)], columns=["chr", "start", "end"])
        seqs, info, windows, ctx = scorer.extract_sequences_from_bed(args, bed, fasta, markov_k=2)
        expected_indices, expected_positions, expected_seqs, expected_ctx = [], [], [], []
        for s in range(start, end, step):
            e = min(s + step, end)
            valid = [p for p in range(s,e) if genome[p].upper() in "ACGT"]
            if not valid:
                continue
            center = (s + e - 1) // 2
            left = center - args.tokenIdx
            seq = "".join(genome[p].upper() if 0 <= p < len(genome) else "N"
                          for p in range(left,left+args.contextSize))
            indices = [p-left for p in valid]
            expected_indices.append(indices)
            expected_positions.extend(valid)
            expected_seqs.append(seq)
            expected_ctx.extend((seq[max(0,j-2):j],seq[j+1:j+3]) for j in indices)
        self.assertEqual([x["pos"] for x in info], expected_positions)
        self.assertEqual(seqs, expected_seqs)
        self.assertEqual(ctx, expected_ctx)
        if not seqs:
            return
        tok = Tokenizer()
        kwargs = {}
        if "window_token_indices" in inspect.signature(scorer.create_dataloader).parameters:
            kwargs["window_token_indices"] = windows
        loader = scorer.create_dataloader(seqs, tok, 2, args.tokenIdx, step, masking, **kwargs)
        probs = scorer.extract_logits(PositionModel(), loader, "cpu", args.tokenIdx, tok, step, windows)
        expected_probs = []
        for indices in expected_indices:
            for j in indices:
                expected_probs.append(torch.softmax(torch.tensor([j/10,0.,0.,0.]),dim=0).numpy())
        np.testing.assert_allclose(probs, expected_probs, rtol=1e-6, atol=1e-7)
        if masking:
            for i, indices in enumerate(expected_indices):
                tokens = loader.dataset[i]["input_ids"][0]
                self.assertEqual(torch.where(tokens == tok.mask_token_id)[0].tolist(), indices)

    def test_regular_even_window(self):
        self.check_window("ACGT"*15, 20, 24, 4, True)
    def test_regular_odd_window(self):
        self.check_window("ACGT"*15, 20, 25, 5, True)
    def test_internal_n(self):
        self.check_window("ACGT"*5+"ANCG"+"ACGT"*9,20,24,4,False)
    def test_leading_n(self):
        self.check_window("ACGT"*5+"NACG"+"ACGT"*9,20,24,4,True)
    def test_trailing_n(self):
        self.check_window("ACGT"*5+"ACGN"+"ACGT"*9,20,24,4,True)
    def test_partial_window(self):
        self.check_window("ACGT"*15,20,31,8,False)
    def test_partial_masked_window(self):
        self.check_window("ACGT"*15,20,29,8,True)
    def test_single_base(self):
        self.check_window("ACGT"*15,20,24,1,True)
    def test_all_n_skipped_across_batches(self):
        self.check_window("ACGT"*5+"NNNN"+"ANCG"+"ACGT"*9,20,40,4,True)
    def test_short_contig_both_edges(self):
        self.check_window("ACGT",0,4,4,False)
    def test_chromosome_start(self):
        self.check_window("ACGT"*15,0,4,4,True)
    def test_chromosome_end(self):
        self.check_window("ACGT"*15,55,60,4,True)

    def test_all_ambiguous(self):
        self.check_window("NNNNNNNN", 0, 8, 4, True)

    def test_lowercase_and_iupac(self):
        self.check_window("acgt"*5+"aRcy"+"acgt"*9, 20, 24, 4, True)

    def test_seeded_irregular_windows(self):
        rng = random.Random(726)
        genome = "".join(rng.choice("AACCGGTTNN") for _ in range(73))
        for step in (1, 2, 3, 4, 5, 8, 15, 16):
            for masking in (False, True):
                with self.subTest(step=step, masking=masking):
                    self.check_window(genome, 0, 73, step, masking)

if __name__ == "__main__":
    unittest.main(verbosity=2)
