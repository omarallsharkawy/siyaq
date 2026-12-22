"""Causality, padding, initialization, weight tying, Pre-Norm and decoding tests."""

import sys
import unittest
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from models.transformer import SelfAttention, SinusoidalPositionalEncoding, Transformer
from evaluation.decoding import beam_search_decode, greedy_decode


def tiny_model(**kwargs):
    return Transformer(24, 24, embed_size=16, num_layers=1, heads=4, dropout=0.0, max_length=12, **kwargs)


class TransformerTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = tiny_model().eval()
        self.source = torch.tensor([[2, 4, 5, 3]])
        self.target = torch.tensor([[2, 6, 7]])

    def test_forward_backward_and_zero_padding_gradient(self):
        logits = self.model(self.source, self.target)
        self.assertEqual(tuple(logits.shape), (1, 3, 24))
        logits.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters() if p.grad is not None))
        self.assertEqual(self.model.encoder.word_embedding.weight.grad[0].abs().sum(), 0)

    def test_future_target_tokens_cannot_change_past_outputs(self):
        changed = self.target.clone()
        changed[:, -1] = 12
        with torch.no_grad():
            original = self.model(self.source, self.target)
            alternative = self.model(self.source, changed)
        torch.testing.assert_close(original[:, :2], alternative[:, :2])

    def test_appended_source_padding_does_not_change_outputs(self):
        padded = torch.cat((self.source, torch.zeros(1, 3, dtype=torch.long)), 1)
        with torch.no_grad():
            torch.testing.assert_close(self.model(self.source, self.target), self.model(padded, self.target))

    def test_masks_match_blocked_polarity(self):
        self.assertEqual(self.model.make_src_mask(torch.tensor([[2, 3, 0]])).tolist(), [[[[False, False, True]]]])
        actual = self.model.make_trg_mask(torch.tensor([[2, 5, 0]]))[0, 0]
        expected = torch.tensor([[False, True, True], [False, False, True], [False, False, True]])
        self.assertTrue(torch.equal(actual, expected))

    def test_fully_blocked_attention_has_finite_backward(self):
        attention = SelfAttention(16, 4)
        x = torch.randn(1, 2, 16, requires_grad=True)
        output = attention(x, x, x, torch.ones(1, 1, 2, 2, dtype=torch.bool))
        output.sum().backward()
        self.assertTrue(torch.isfinite(output).all())
        self.assertTrue(torch.isfinite(x.grad).all())

    def test_odd_positional_width_and_capacity(self):
        encoding = SinusoidalPositionalEncoding(7, 4)
        actual = encoding(torch.zeros(1, 4, 7))
        torch.testing.assert_close(actual[0, 0, 0::2], torch.zeros(4))
        torch.testing.assert_close(actual[0, 0, 1::2], torch.ones(3))
        with self.assertRaises(ValueError):
            encoding(torch.zeros(1, 5, 7))

    def test_invalid_heads_and_empty_source_rejected(self):
        with self.assertRaises(ValueError):
            SelfAttention(15, 4)
        with self.assertRaises(ValueError):
            self.model(torch.zeros(1, 4, dtype=torch.long), self.target)

    def test_greedy_stops_at_eos_and_restores_mode(self):
        self.model.train()
        with torch.no_grad():
            self.model.decoder.fc_out.weight.zero_()
            self.model.decoder.fc_out.bias.zero_()
            self.model.decoder.fc_out.bias[3] = 100
        ids = greedy_decode(self.model, self.source, max_new_tokens=5)
        self.assertEqual(ids.tolist(), [[2, 3]])
        self.assertTrue(self.model.training)
        with self.assertRaises(ValueError):
            greedy_decode(self.model, self.source, max_new_tokens=12)

    def test_prenorm_weight_tying_and_beam_search(self):
        model = tiny_model(tie_weights=True, pre_norm=True)
        self.assertIs(model.encoder.word_embedding.weight, model.decoder.word_embedding.weight)
        self.assertIs(model.decoder.fc_out.weight, model.decoder.word_embedding.weight)
        self.assertEqual(model.encoder.word_embedding.weight[0].abs().sum().item(), 0.0)
        logits = model(self.source, self.target)
        self.assertEqual(tuple(logits.shape), (1, 3, 24))
        logits.square().mean().backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None))
        model.train()
        with torch.no_grad():
            model.decoder.fc_out.bias.zero_()
            model.decoder.fc_out.bias[3] = 100
        ids = beam_search_decode(model, self.source, beam_size=3, max_new_tokens=5)
        self.assertEqual(ids.tolist(), [[2, 3]])
        self.assertTrue(model.training)


if __name__ == "__main__":
    unittest.main()
