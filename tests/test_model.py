"""Double-precision mechanism checks for the finite-grid RSNN."""

import math
import unittest
from dataclasses import replace

import torch
import torch.nn.functional as F

from nsan.model import Condition, ModelConfig, RSNN, SimulationResult, moore_matrix


D64 = torch.float64


class ModelTests(unittest.TestCase):
    def close(self, actual, expected):
        torch.testing.assert_close(actual, expected, atol=1e-12, rtol=1e-12)

    def toy(self, shape=(5, 5), **overrides):
        cfg = replace(ModelConfig(grid_shape=shape, n_inputs=4, update_steps=4,
                                  in_density=1, rec_density=1, out_density=1,
                                  alif_fraction=0), **overrides)
        model = RSNN(cfg, 8, dtype=D64)
        model.w_in.zero_()
        model.w_rec.zero_()
        model.w_out.zero_()
        model.b.zero_()
        model.w_in[0, 0] = 1.2
        model.w_in[1:, 1] = 0.8
        model.w_in[:, 3] = 1.6
        spikes = torch.zeros(1, 12, cfg.n_inputs, dtype=D64)
        spikes[0, 0, 0] = 1
        spikes[0, 1, 1] = 1
        return model, spikes

    def test_moore_grid_edges_mass_and_nonperiodicity(self):
        m = moore_matrix((3, 3), dtype=D64)
        self.close(m, m.T)
        self.close(m.sum(0), torch.ones(9, dtype=D64))
        self.close(m.sum(1), torch.ones(9, dtype=D64))
        self.close(m[:, 4], torch.full((9,), 1 / 9, dtype=D64))
        self.close(m[:, 0], torch.tensor([6, 1, 0, 1, 1, 0, 0, 0, 0], dtype=D64) / 9)
        self.close(m @ torch.full((9,), -3.0, dtype=D64), torch.full((9,), -3.0, dtype=D64))
        rectangular = moore_matrix((3, 5), dtype=D64)
        self.assertEqual(rectangular[4, 0].item(), 0)
        self.assertEqual(rectangular[5, 4].item(), 0)
        self.close(rectangular.sum(0), torch.ones(15, dtype=D64))
        self.close(moore_matrix((1, 1), dtype=D64), torch.ones((1, 1), dtype=D64))

    def test_signed_teaching_travel_and_actual_update_hand_calculation(self):
        model, spikes = self.toy()
        # Only the corner receives nonzero direct feedback. The opposite-label
        # cross-entropy gradients yield teaching -1 and +1 respectively.
        model.b[0] = torch.tensor([1.0, -1.0], dtype=D64)
        y = torch.tensor([0])
        result = model.simulate(spikes, y, decision_idx=1, diagnostics=True)
        d = result.diagnostics
        self.assertEqual(d.decision_idx, 1)
        self.assertEqual(d.injection_idx, 1)
        expected_injection = torch.zeros(25, dtype=D64)
        expected_injection[0] = -1
        self.close(d.teaching[0, 0], expected_injection)
        expected_next = torch.zeros_like(expected_injection)
        expected_next[0] = -6 / 9 * model.config.lambda_m
        expected_next[[1, 5, 6]] = -model.config.lambda_m / 9
        self.close(d.teaching[0, 1], expected_next)
        self.assertEqual(d.teaching[0, 1, 2].item(), 0)
        self.assertLess(d.teaching[0, 2, 2].item(), 0)
        self.assertEqual(d.teaching[0, :, 24].count_nonzero().item(), 0)
        self.close(d.teaching.sum(dim=-1)[0],
                   -torch.tensor([model.config.lambda_m**k for k in range(4)], dtype=D64))
        self.assertEqual(d.feedback_support.count_nonzero().item(), 1)
        self.assertTrue(d.feedback_support[0])
        edge = (model.rec_dst == 1) & (model.rec_src == 0)
        self.close(d.decision_trace[:, edge], torch.tensor([[0.24]], dtype=D64))
        self.close(result.g_rec[:, edge],
                   (0.24 * (d.teaching[0, :, 1] * d.trace_decay).sum()).reshape(1, 1))
        self.assertLess(result.g_rec[:, edge].item(), 0)
        self.assertEqual(result.g_rec[:, model.rec_dst == 24].count_nonzero().item(), 0)
        simple, _ = self.toy(update_steps=2)
        simple.b.copy_(model.b)
        two_steps = simple.simulate(spikes, y, decision_idx=1)
        hand_update = -0.24 * simple.config.lambda_e * simple.config.lambda_m / 9
        self.close(two_steps.g_rec[:, edge], torch.tensor([[hand_update]], dtype=D64))
        direct = model.simulate(spikes, y, decision_idx=1, condition=Condition.for_group('A0'))
        retained = model.simulate(spikes, y, decision_idx=1, condition=Condition.for_group('A-ret'))
        self.assertEqual(direct.g_rec[:, ~d.feedback_support[model.rec_dst]].count_nonzero().item(), 0)
        self.assertEqual(retained.g_rec[:, ~d.feedback_support[model.rec_dst]].count_nonzero().item(), 0)
        opposite = model.simulate(spikes, 1 - y, decision_idx=1)
        self.close(opposite.g_rec, -result.g_rec)
        no_feedback = model.simulate(spikes, y, decision_idx=1, condition=Condition(feedback='off', gamma=None))
        self.assertEqual(no_feedback.g_rec.count_nonzero().item(), 0)

    def test_local_alif_eligibility_with_two_inputs_matches_autograd(self):
        cfg = ModelConfig(grid_shape=(1, 3), n_inputs=6, update_steps=1, in_density=1,
                          rec_density=1, out_density=1, alif_fraction=1)
        model = RSNN(cfg, 19, dtype=D64)
        model.w_in.zero_()
        model.w_rec.zero_()
        model.w_out.zero_()
        model.b.zero_()
        model.b[2] = torch.tensor([1.0, -1.0], dtype=D64)
        model.w_in[0, 0] = model.w_in[1, 1] = 1.4
        dst_drives = torch.tensor([0.9, 0.7, 0.3, 0.5], dtype=D64)
        model.w_in[2, 2:] = dst_drives
        spikes = torch.zeros(1, 4, 6, dtype=D64)
        spikes[0, [0, 2], 0] = spikes[0, [1, 3], 1] = 1
        spikes[0, :, 2:] = torch.eye(4, dtype=D64)
        condition = Condition.for_group('A0', beta=None)
        result = model.simulate(spikes, torch.tensor([0]), decision_idx=3, condition=condition, diagnostics=True)
        d = result.diagnostics
        src_spikes = torch.tensor([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=D64)
        self.close(d.spikes[0, :, :2], src_spikes)
        self.close(d.spikes[0, :, 2], torch.tensor([0, 1, 0, 0], dtype=D64))

        # Independent scalar-cell graph with external pre-synaptic and receptor
        # trajectories held fixed. Differentiate a primitive of the triangle,
        # replacing only its forward value by a hard spike.
        weights = torch.zeros(2, dtype=D64, requires_grad=True)
        v = a = z = q = torch.zeros((), dtype=D64)
        for t in range(4):
            prev_src = src_spikes[t - 1] if t else torch.zeros(2, dtype=D64)
            v = cfg.lambda_v * v + weights.dot(prev_src) + dst_drives[t] - cfg.theta_b * z
            a = cfg.lambda_a * a + z
            margin = v - cfg.theta_b - cfg.kappa_alif * a - cfg.beta * d.receptor[0, t, 2]
            u = (margin / cfg.theta_b).clamp(-1, 1)
            primitive = 0.3 * (u - 0.5 * u * u.abs())
            z = (margin >= 0).to(D64) + (primitive - primitive.detach())
            q = cfg.lambda_o * q + z
        (reference,) = torch.autograd.grad(q, weights)
        edges = model.rec_dst == 2
        self.close(reference, d.decision_trace[0, edges])
        self.assertGreater(abs(reference[0] - reference[1]).item(), 1e-3)
        self.close(result.g_rec[0, edges], -reference)
        doubled = model.simulate(spikes, torch.tensor([0]), decision_idx=3,
                                 condition=replace(condition, constant_gate=2))
        self.close(doubled.g_rec, 2 * result.g_rec)

    def test_endogenous_release_lag_mass_decay_and_shared_readout(self):
        model, spikes = self.toy((3, 3))
        spikes[:, 1:] = 0
        local = model.simulate(spikes, decision_idx=3, condition=Condition.for_group('C-L'), diagnostics=True).diagnostics
        shared = model.simulate(spikes, decision_idx=3, condition=Condition.for_group('C-S'), diagnostics=True).diagnostics
        identity = model.simulate(spikes, decision_idx=3, condition=Condition.for_group('C-I'), diagnostics=True).diagnostics
        cfg = model.config
        pulse = torch.zeros(9, dtype=D64)
        pulse[0] = cfg.alpha
        self.close(local.spikes.sum(), torch.ones((), dtype=D64))
        self.close(local.concentration[0, 0], torch.zeros(9, dtype=D64))
        self.close(local.receptor[0, 0], torch.zeros(9, dtype=D64))
        self.close(local.concentration[0, 1], pulse)
        self.close(local.receptor[0, 1], cfg.rho * pulse / (cfg.k + pulse))
        expected_mixture = torch.tensor([6, 1, 0, 1, 1, 0, 0, 0, 0], dtype=D64) * (cfg.alpha / 9)
        self.close(local.concentration[0, 2], cfg.lambda_c * ((1 - cfg.mu_c) * pulse + cfg.mu_c * expected_mixture))
        self.close(identity.concentration[0, 2], cfg.lambda_c * pulse)
        self.close(local.concentration[0, 1:].sum(dim=-1),
                   torch.tensor([cfg.alpha * cfg.lambda_c**k for k in range(11)], dtype=D64))
        self.close(shared.concentration, local.concentration)
        # Build the scalar well-mixed reference directly from total spikes.
        c = r = 0.0
        for t in range(spikes.shape[1]):
            self.close(shared.receptor[0, t], torch.full((9,), r, dtype=D64))
            c = cfg.lambda_c * c + cfg.alpha * local.spikes[0, t].mean().item()
            r = (1 - cfg.rho) * r + cfg.rho * c / (cfg.k + c)
        self.assertTrue(torch.all(local.concentration >= 0))
        self.assertTrue(torch.all((local.receptor >= 0) & (local.receptor <= 1)))
        self.assertTrue(torch.isfinite(local.receptor).all())
        quiet_model, _ = self.toy((3, 3), alpha=0)
        quiet = quiet_model.simulate(spikes, decision_idx=3, condition=Condition.for_group('C-L'), diagnostics=True).diagnostics
        self.assertEqual(quiet.concentration.count_nonzero().item(), 0)
        self.assertEqual(quiet.receptor.count_nonzero().item(), 0)

    def test_decision_invariant_under_labels_injection_and_future_input(self):
        model, spikes = self.toy((3, 3))
        model.w_out[:, 0] = torch.tensor([0.4, -0.2], dtype=D64)
        model.b[0] = torch.tensor([1, -1], dtype=D64)
        spikes[0, 3, 3] = 1
        y = torch.tensor([0])
        condition = Condition.for_group('B3')
        first = model.simulate(spikes, y, decision_idx=1, condition=condition, diagnostics=True)
        delayed = model.simulate(spikes, y, decision_idx=1, injection_idx=4, condition=condition, diagnostics=True)
        swapped = model.simulate(spikes, 1 - y, decision_idx=1, injection_idx=4, condition=condition, diagnostics=True)
        inference = model.simulate(spikes, decision_idx=1, condition=condition, diagnostics=True)
        learning_off = model.simulate(spikes, y, decision_idx=1, condition=replace(condition, teaching='off'), diagnostics=True)
        no_future = model.simulate(spikes[:, :2], decision_idx=1, condition=condition)
        short = model.simulate(spikes[:, :8], y, decision_idx=1, injection_idx=4, condition=condition, diagnostics=True)
        self.assertTrue(torch.equal(delayed.logits, short.logits))
        self.assertTrue(torch.equal(delayed.diagnostics.decision_trace, short.diagnostics.decision_trace))
        no_future_input = spikes.clone()
        no_future_input[:, 2:] = 0
        future = model.simulate(no_future_input, y, decision_idx=1, condition=condition, diagnostics=True)
        self.assertGreater(first.logits.abs().sum().item(), 0)
        for trial in (delayed, swapped, inference, learning_off, no_future, future):
            self.close(trial.logits, first.logits)
        for trial in (delayed, swapped, inference, learning_off):
            for field in ('spikes', 'concentration', 'receptor', 'threshold', 'voltage'):
                self.close(getattr(trial.diagnostics, field), getattr(first.diagnostics, field))
        self.close(first.diagnostics.decision_trace, delayed.diagnostics.decision_trace)
        self.close(first.diagnostics.decision_trace, future.diagnostics.decision_trace)
        self.close(first.diagnostics.epsilon, delayed.diagnostics.epsilon)
        self.close(first.g_out, delayed.g_out)
        self.close(first.g_out, future.g_out)
        self.assertFalse(torch.equal(first.g_out, swapped.g_out))
        self.assertFalse(torch.equal(first.diagnostics.spikes, future.diagnostics.spikes))
        self.assertEqual(learning_off.g_rec.count_nonzero().item(), 0)
        self.assertIsNone(inference.g_rec)
        self.assertIsNone(inference.g_out)
        self.assertIsNone(inference.diagnostics.epsilon)
        self.assertIsNone(inference.diagnostics.teaching)
        self.assertIsNone(inference.diagnostics.decision_trace)
        with self.assertRaises(ValueError):
            model.simulate(spikes[:, :2], y, decision_idx=1)
        with self.assertRaises(ValueError):
            model.simulate(spikes, y, decision_idx=1, injection_idx=0)

    def test_geometric_delay_direct_and_retention_equivalences(self):
        model, spikes = self.toy((3, 3))
        # Inject into a cell with nonzero decision eligibility.
        model.b[1] = torch.tensor([-1.0, 1.0], dtype=D64)
        y = torch.tensor([0])
        a0 = model.simulate(spikes, y, decision_idx=1, condition=Condition.for_group('A0'), diagnostics=True)
        zero_lambda = model.simulate(spikes, y, decision_idx=1, condition=Condition(lambda_m=0), diagnostics=True)
        self.assertGreater(a0.g_rec.norm().item(), 0)
        self.close(zero_lambda.g_rec, a0.g_rec)
        self.close(zero_lambda.diagnostics.teaching, a0.diagnostics.teaching)
        retained = model.simulate(spikes, y, decision_idx=1, condition=Condition.for_group('A-ret'))
        geom_sum = sum((model.config.lambda_e * model.config.lambda_m)**k for k in range(model.config.update_steps))
        self.close(retained.g_rec, a0.g_rec * geom_sum)
        scaled = model.simulate(spikes, y, decision_idx=1, condition=Condition.for_group('A-scale', teaching_scale=2.1))
        self.close(scaled.g_rec, a0.g_rec * 2.1)
        early = model.simulate(spikes, y, decision_idx=1, diagnostics=True)
        late = model.simulate(spikes, y, decision_idx=1, injection_idx=5, diagnostics=True)
        self.close(late.g_rec, early.g_rec * model.config.lambda_e**4)
        self.close(late.diagnostics.teaching, early.diagnostics.teaching)
        self.close(late.diagnostics.decision_trace, early.diagnostics.decision_trace)

    def test_gate_controls_and_path_replay(self):
        model, spikes = self.toy((1, 3), tau_r=1, alpha=6, beta=0.8, mu_c=0.5)
        model.w_in[0, 2] = 1.07
        model.w_out[:, 0] = torch.tensor([0.4, -0.2], dtype=D64)
        model.b[0] = torch.tensor([1.0, -1.0], dtype=D64)
        spikes[0, 1, 2] = 1  # would fire a second time without threshold feedback
        spikes[0, 3, 3] = 1
        labels = torch.tensor([1])
        names = ('A0', 'A1', 'A-ret', 'A-scale', 'A-dense', 'B1', 'B2', 'B3', 'C-L', 'C-S', 'C-I')
        results = {}
        for name in names:
            with self.subTest(group=name):
                condition = Condition.for_group(name)
                diag = model.simulate(spikes, labels, decision_idx=1, condition=condition, diagnostics=True)
                fast = model.simulate(spikes, labels, decision_idx=1, condition=condition)
                self.close(diag.logits, fast.logits)
                self.close(diag.g_rec, fast.g_rec)
                self.close(diag.g_out, fast.g_out)
                self.close(model.replay_gate(diag), diag.g_rec)
                results[name] = diag
        for forward, gated in (('A1', 'B2'), ('B1', 'B3')):
            self.close(results[forward].logits, results[gated].logits)
            self.close(results[forward].diagnostics.spikes, results[gated].diagnostics.spikes)
            self.assertTrue(torch.all(results[forward].diagnostics.gate == 1))
            self.assertTrue(torch.all(results[gated].diagnostics.gate >= 1))
            self.assertTrue(torch.all(results[gated].diagnostics.gate <= 1.5))
        self.assertNotEqual(results['B1'].diagnostics.spikes[0, 1, 0].item(), results['A1'].diagnostics.spikes[0, 1, 0].item())
        self.close(results['B3'].g_rec, results['C-L'].g_rec)
        fixed = results['B2']  # beta=0 means alternatives keep identical forward activity.
        for name in ('C-S', 'C-I'):
            condition = Condition.for_group(name, beta=0)
            fresh = model.simulate(spikes, labels, decision_idx=1, condition=condition, diagnostics=True)
            self.close(fixed.diagnostics.spikes, fresh.diagnostics.spikes)
            self.close(model.replay_gate(fixed, condition), fresh.g_rec)
        shuffle = Condition.for_group('B2', shuffle_gate=True)
        shuffled = model.simulate(spikes, labels, decision_idx=1, condition=shuffle, diagnostics=True)
        self.assertTrue(torch.all(model.gate_permutation != torch.arange(3)))
        self.close(shuffled.diagnostics.gate, fixed.diagnostics.gate[:, :, model.gate_permutation])
        self.close(shuffled.diagnostics.threshold, fixed.diagnostics.threshold)
        self.close(shuffled.g_rec, model.replay_gate(fixed, shuffle))
        self.close(shuffled.g_rec, model.replay_gate(fixed, gate=shuffled.diagnostics.gate))
        constant = Condition.for_group('B2', constant_gate=1.25)
        self.close(model.replay_gate(fixed, constant), results['A1'].g_rec * 1.25)

    def test_batch_mean_update_frozen_weights_and_trial_reset(self):
        model, spikes = self.toy((3, 3))
        model.w_out[:, 0] = torch.tensor([0.4, -0.2], dtype=D64)
        model.b[1] = torch.tensor([-1.0, 1.0], dtype=D64)
        second = spikes.clone()
        second[0, 3, 3] = 1
        inputs = torch.cat((spikes, second))
        labels = torch.tensor([0, 0])
        args = dict(decision_idx=1, condition=Condition.for_group('B3'), diagnostics=True)
        w_in, w_rec, w_out, b = (t.clone() for t in (model.w_in, model.w_rec, model.w_out, model.b))
        first = model.simulate(spikes, labels[:1], **args)
        batch = model.simulate(inputs, labels, **args)
        alone = model.simulate(second, labels[1:], **args)
        reordered = model.simulate(inputs.flip(0), labels.flip(0), **args)
        for field in ('logits', 'g_rec', 'g_out'):
            self.close(getattr(batch, field)[:1], getattr(first, field))
            self.close(getattr(batch, field)[1:], getattr(alone, field))
            self.close(getattr(batch, field), getattr(reordered, field).flip(0))
        for field in ('spikes', 'concentration', 'receptor', 'decision_trace', 'teaching', 'gate'):
            self.close(getattr(batch.diagnostics, field)[1:], getattr(alone.diagnostics, field))
        self.close(model.w_rec, w_rec)
        self.close(model.w_out, w_out)
        expected_rec = w_rec.clone()
        expected_rec[model.rec_dst, model.rec_src] -= 0.1 * batch.g_rec.mean(0)
        expected_out = w_out - 0.2 * batch.g_out.mean(0)
        model.step(batch, lr_rec=0.1, lr_out=0.2)
        self.close(model.w_rec, expected_rec)
        self.close(model.w_out, expected_out)
        self.assertFalse(torch.equal(model.w_rec, w_rec))
        self.assertFalse(torch.equal(model.w_out, w_out))
        self.close(model.b, b)
        self.close(model.w_in, w_in)
        with self.assertRaises(ValueError):
            model.step(model.simulate(spikes, decision_idx=1), 0.1, 0.2)

    def test_seed_and_mask_invariants(self):
        cfg = ModelConfig(grid_shape=(3, 3), n_inputs=4, update_steps=2,
                          in_density=0.25, rec_density=0.33, out_density=0.44)
        model = RSNN(cfg, 12, dtype=D64)
        clone = RSNN(cfg, 12, dtype=D64)
        for name, value in model.state_dict().items():
            self.close(value, clone.state_dict()[name])
        self.assertEqual(model.m_rec.diag().count_nonzero().item(), 0)
        self.assertEqual(model.m_rec.count_nonzero().item(), round(9 * 8 * 0.33))
        self.assertEqual(model.m_in.count_nonzero().item(), round(9 * 4 * 0.25))
        self.assertEqual(model.m_out.count_nonzero().item(), round(2 * 9 * 0.44))
        self.assertTrue(model.m_rec[model.rec_dst, model.rec_src].all())
        self.close(model.b, model.w_out.T)
        self.close(model.b.norm(dim=0), model.b_dense.norm(dim=0))
        self.assertFalse(model.b.requires_grad)
        for values, mask in ((model.w_rec, model.m_rec), (model.w_out, model.m_out), (model.w_in, model.m_in)):
            self.assertEqual(values[~mask].count_nonzero().item(), 0)
        spikes = torch.ones(2, 6, cfg.n_inputs, dtype=D64)
        labels = torch.tensor([0, 1])
        first = model.simulate(spikes, labels, decision_idx=4, diagnostics=True)
        model.w_rec[~model.m_rec] = 500
        model.w_out[~model.m_out] = 500
        masked = model.simulate(spikes, labels, decision_idx=4, diagnostics=True)
        self.close(first.logits, masked.logits)
        self.close(first.g_rec, masked.g_rec)
        self.close(first.g_out, masked.g_out)
        self.assertEqual(masked.g_out[:, ~model.m_out].count_nonzero().item(), 0)
        # Even an externally produced, dense output gradient cannot grow an edge.
        synthetic = SimulationResult(first.logits, torch.ones_like(first.g_rec), torch.ones_like(first.g_out))
        model.step(synthetic, 0.1, 0.2)
        self.assertEqual(model.w_rec[~model.m_rec].count_nonzero().item(), 0)
        self.assertEqual(model.w_out[~model.m_out].count_nonzero().item(), 0)
        self.close(model.b, clone.b)

    def test_bptt_forward_and_readout_derivative_agree(self):
        model, spikes = self.toy((3, 3))
        model.w_out[:, 0] = torch.tensor([0.4, -0.2], dtype=D64)
        model.w_rec[1, 0] = 0.15
        condition = Condition.for_group('B3')
        labels = torch.tensor([0])
        simulation = model.simulate(spikes, labels, decision_idx=2, condition=condition, diagnostics=True)
        rec = model.w_rec.clone().requires_grad_()
        out = model.w_out.clone().requires_grad_()
        logits = model.bptt_logits(spikes, decision_idx=2, condition=condition, w_rec=rec, w_out=out)
        self.close(logits, simulation.logits)
        drec, dout = torch.autograd.grad(F.cross_entropy(logits, labels), (rec, out))
        self.close(dout, simulation.g_out[0])
        self.assertTrue(torch.isfinite(drec).all())
        self.assertEqual(drec[~model.m_rec].count_nonzero().item(), 0)
        q = simulation.diagnostics.decision_q
        self.close(simulation.logits, q @ model.w_out.T)
        self.assertEqual(simulation.diagnostics.decision_spike_counts[0, 0].item(), 1)


if __name__ == '__main__':
    unittest.main()
