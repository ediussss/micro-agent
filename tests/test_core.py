"""Comprehensive unit tests for micro-agent core architecture, tokenizer, QAT/INT8, Muon, sandbox, and FSM."""

import os
import sys
import tempfile
import unittest

import torch

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from microagent.config import get_model_preset
from microagent.data.agent_gen import encode_sft_trajectory
from microagent.fsm import AgentFSM
from microagent.model import MicroAgentLM
from microagent.optim import HybridMuonAdamW, zeropower_via_newtonschulz5
from microagent.quantize import (
    convert_to_int8_packed,
    load_int8_checkpoint,
    save_int8_checkpoint,
    set_qat_mode,
)
from microagent.runtime import AgentRuntime, DEFAULT_SYSTEM_PROMPT
from microagent.tokenizer import ByteBPETokenizer
from microagent.tools import build_default_tools, run_calc, run_python


class TestTokenizer(unittest.TestCase):
    def test_train_roundtrip_and_single_digit_split(self):
        corpus = [
            "Once upon a time 12345 apples cost 42000 dollars.\n" * 40,
            "<|bos|><|sys|>Tools: calc, python, files, memory.<|user|>What is 847 * 29?<|think|>calc<|call|>calc: 847 * 29<|end_call|><|obs|>24563<|ans|>24563<|eos|>\n" * 30,
            "import math; print(math.factorial(10))\n" * 30,
        ]
        tok = ByteBPETokenizer()
        tok.train(corpus, vocab_size=360, verbose=False)

        sample = "<|bos|><|user|>Compute 2026 + 8473 in calc!<|think|>calc<|call|>calc: 2026 + 8473<|end_call|><|obs|>10499<|ans|>10499<|eos|>"
        ids = tok.encode(sample)
        self.assertEqual(tok.decode(ids), sample)

        # Single-digit invariant: '2026' MUST encode to 4 individual single-byte digit tokens
        digit_ids = tok.encode("2026", allow_special=False)
        self.assertEqual(len(digit_ids), 4)
        for tid, ch in zip(digit_ids, "2026"):
            self.assertEqual(tok.decode([tid]), ch)

        # Save/load exact parity
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "tok.json")
            tok.save(path)
            tok2 = ByteBPETokenizer.load(path)
            self.assertEqual(tok2.encode(sample), ids)
            self.assertEqual(tok2.vocab_size, tok.vocab_size)

    def test_ascii_only_english_tokenizer(self):
        corpus = [
            "fn binary_search(arr: &[i32], target: i32) -> Option<usize> { None }\n" * 40,
            "Use parameterized queries and Argon2id for passwords.\n" * 40,
        ]
        tok = ByteBPETokenizer(ascii_only=True)
        tok.train(corpus, vocab_size=150, verbose=False)
        self.assertTrue(tok.ascii_only)
        self.assertEqual(tok.base_vocab_size, 97)
        self.assertEqual(tok.vocab_size, 150)
        # Single-digit invariant preserved
        self.assertEqual(len(tok.encode("2026", allow_special=False)), 4)
        # Non-English chars stripped cleanly, smart quotes normalized
        dirty = "It\u2019s Rust \u2014 safe! \u4e2d\u6587 \u00fc"
        self.assertEqual(tok.decode(tok.encode(dirty, allow_special=False)), "It's Rust - safe!  ")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "tok_en.json")
            tok.save(p)
            tok2 = ByteBPETokenizer.load(p)
            self.assertTrue(tok2.ascii_only)
            self.assertEqual(tok2.vocab_size, 150)
            self.assertEqual(tok2.encode(dirty, allow_special=False), tok.encode(dirty, allow_special=False))


class TestModelAndKVCache(unittest.TestCase):
    def test_param_count_and_recurrent_depth_kv_parity(self):
        torch.manual_seed(0)
        cfg = get_model_preset("cpu-micro")
        model = MicroAgentLM(cfg).eval()
        stats = model.count_parameters()
        self.assertEqual(stats["unique_layers"], 6)
        self.assertEqual(stats["effective_layers"], 10)
        self.assertGreater(stats["unique_params"], 1_200_000)
        self.assertLess(stats["unique_params"], 1_550_000)

        idx = torch.randint(0, cfg.vocab_size, (1, 24))
        with torch.no_grad():
            full_logits, _ = model(idx)

            # 1) Token-by-token incremental decode parity
            cache1 = model.create_kv_cache(batch_size=1)
            step_logits = []
            for t in range(idx.size(1)):
                out, _ = model(idx[:, t : t + 1], kv_cache=cache1)
                step_logits.append(out)
            cat_logits = torch.cat(step_logits, dim=1)
            max_diff_1 = (full_logits - cat_logits).abs().max().item()
            self.assertLess(max_diff_1, 1e-4, f"Token-by-token KV mismatch: {max_diff_1}")

            # 2) Static prefix clone + multi-token obs append + single-token decode parity
            prefix_cache = model.create_kv_cache(batch_size=1)
            l0, _ = model(idx[:, :6], kv_cache=prefix_cache)
            cloned = prefix_cache.clone()
            l1, _ = model(idx[:, 6:14], kv_cache=cloned)  # multi-token into non-empty cache!
            l2, _ = model(idx[:, 14:20], kv_cache=cloned)  # another multi-token append (simulating <|obs|>)
            l3_list = []
            for t in range(20, 24):
                lt, _ = model(idx[:, t : t + 1], kv_cache=cloned)
                l3_list.append(lt)
            chunked = torch.cat([l0, l1, l2] + l3_list, dim=1)
            max_diff_2 = (full_logits - chunked).abs().max().item()
            self.assertLess(max_diff_2, 1e-4, f"Chunked multi-turn KV mismatch: {max_diff_2}")

    def test_muon_and_qat_training_step(self):
        torch.manual_seed(1)
        cfg = get_model_preset("cpu-micro")
        cfg.vocab_size = 320
        model = MicroAgentLM(cfg)
        opt = HybridMuonAdamW(model, muon_lr=0.02, adam_lr=2e-3)

        # Verify Newton-Schulz orthogonalization
        G = torch.randn(32, 64)
        O = zeropower_via_newtonschulz5(G, steps=5)
        gram = O @ O.T
        err = (gram - torch.eye(32)).abs().mean().item()
        self.assertLess(err, 0.15)

        # Verify QAT STE gradient flow and loss decrease
        set_qat_mode(model, True)
        x = torch.randint(0, cfg.vocab_size, (4, 32))
        y = torch.randint(0, cfg.vocab_size, (4, 32))

        _, loss0 = model(x, y)
        for _ in range(4):
            opt.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            self.assertIsNotNone(model.val_lambdas.grad)
            self.assertGreater(model.val_lambdas.grad.abs().sum().item(), 0.0)
            opt.step()
        _, loss1 = model(x, y)
        self.assertLess(loss1.item(), loss0.item())

    def test_int8_checkpoint_size_and_inference(self):
        torch.manual_seed(2)
        cfg = get_model_preset("cpu-micro")
        model = MicroAgentLM(cfg).eval()
        idx = torch.randint(0, cfg.vocab_size, (1, 16))
        with torch.no_grad():
            fp32_logits, _ = model(idx)

        with tempfile.TemporaryDirectory() as tmp:
            p_int8 = os.path.join(tmp, "model_int8.pt")
            mb = save_int8_checkpoint(model, p_int8)
            self.assertLess(mb, 2.0, f"INT8 checkpoint unexpectedly large: {mb:.2f} MB")
            qmodel, _ = load_int8_checkpoint(MicroAgentLM, p_int8)
            with torch.no_grad():
                q_logits, _ = qmodel(idx)
            # Cosine similarity of logits should be very close to 1.0
            cos = torch.nn.functional.cosine_similarity(
                fp32_logits.flatten(), q_logits.flatten(), dim=0
            ).item()
            self.assertGreater(cos, 0.995)

    def test_v3_apex_canon_kv_parity_and_q4_qat(self):
        torch.manual_seed(3)
        cfg = get_model_preset("cpu-micro-v3")
        cfg.vocab_size = 320
        model = MicroAgentLM(cfg).eval()
        stats = model.count_parameters()
        self.assertEqual(stats["unique_layers"], 5)
        self.assertEqual(stats["effective_layers"], 8)

        # Verify exact KVCache + Canon-A/C streaming & static prefix clone parity
        idx = torch.randint(0, cfg.vocab_size, (1, 20))
        with torch.no_grad():
            full_logits, _ = model(idx)

            cache1 = model.create_kv_cache(batch_size=1)
            step_outs = [model(idx[:, t : t + 1], kv_cache=cache1)[0] for t in range(idx.size(1))]
            diff_step = (full_logits - torch.cat(step_outs, dim=1)).abs().max().item()
            self.assertLess(diff_step, 1e-4, f"v3 token-by-token Canon+KV mismatch: {diff_step}")

            pre = model.create_kv_cache(batch_size=1)
            l0, _ = model(idx[:, :6], kv_cache=pre)
            cl = pre.clone()
            l1, _ = model(idx[:, 6:14], kv_cache=cl)
            l2 = [model(idx[:, t : t + 1], kv_cache=cl)[0] for t in range(14, 20)]
            diff_chunk = (full_logits - torch.cat([l0, l1] + l2, dim=1)).abs().max().item()
            self.assertLess(diff_chunk, 1e-4, f"v3 chunked clone Canon+KV mismatch: {diff_chunk}")

        # Verify NorMuon + Polar Express + MTP + Z-Loss + Q4_0 STE QAT backward & loss decrease
        model.train()
        set_qat_mode(model, True, bits=4)
        opt = HybridMuonAdamW(model, muon_lr=0.015, adam_lr=1.5e-3)
        x = torch.randint(0, cfg.vocab_size, (4, 24))
        y = torch.randint(0, cfg.vocab_size, (4, 24))
        _, loss0 = model(x, y)
        for _ in range(3):
            opt.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            opt.step()
        _, loss1 = model(x, y)
        self.assertLess(loss1.item(), loss0.item())

    def test_v6_pro_moe_engram_hybrid_kv_parity(self):
        torch.manual_seed(6)
        # Verify production preset parameter budget (8.13M unique / 2.35M active)
        prod_cfg = get_model_preset("cpu-micro-v6-pro")
        prod_model = MicroAgentLM(prod_cfg)
        stats = prod_model.count_parameters()
        self.assertGreater(stats["unique_params"], 8_000_000)
        self.assertLess(stats["unique_params"], 8_300_000)
        self.assertGreater(stats["engram_params"], 2_000_000)
        self.assertGreater(stats["pointer_copy_params"], 10_000)
        self.assertEqual(stats["unique_layers"], 5)
        self.assertEqual(stats["effective_layers"], 8)
        del prod_model

        # Compact v6-Pro config with small sliding window W=10 to test ring-buffer wrap fast
        cfg = get_model_preset("cpu-micro-v6-pro")
        cfg.vocab_size = 160
        cfg.d_model = 64
        cfg.n_heads = 4
        cfg.n_kv_heads = 2
        cfg.n_routed_experts = 4
        cfg.n_active_experts = 2
        cfg.d_shared_ff = 64
        cfg.d_expert_ff = 32
        cfg.engram_buckets = 127
        cfg.engram_heads = 4
        cfg.engram_dim = 8
        cfg.local_window = 10
        cfg.max_seq_len = 48
        model = MicroAgentLM(cfg).eval()

        # Sequence length 22 > local_window_size=10 exercises ring-buffer wraparound
        idx = torch.randint(0, cfg.vocab_size, (1, 22))
        with torch.no_grad():
            full_logits, _ = model(idx)

            cache1 = model.create_kv_cache(batch_size=1)
            step_outs = [model(idx[:, t : t + 1], kv_cache=cache1)[0] for t in range(idx.size(1))]
            diff_step = (full_logits - torch.cat(step_outs, dim=1)).abs().max().item()
            self.assertLess(diff_step, 1e-4, f"v6-Pro token-by-token hybrid KV mismatch: {diff_step}")

            pre = model.create_kv_cache(batch_size=1)
            l0, _ = model(idx[:, :7], kv_cache=pre)
            cl = pre.clone()
            l1, _ = model(idx[:, 7:15], kv_cache=cl)
            l2 = [model(idx[:, t : t + 1], kv_cache=cl)[0] for t in range(15, 22)]
            diff_chunk = (full_logits - torch.cat([l0, l1] + l2, dim=1)).abs().max().item()
            self.assertLess(diff_chunk, 1e-4, f"v6-Pro chunked clone hybrid KV mismatch: {diff_chunk}")

            # Verify Rollout Routing Replay (R3) captures all 8 MoE exec steps and replays bit-exactly
            routes = []
            l_rec, _ = model(idx, routing_out=routes)
            self.assertEqual(len(routes), 8)
            l_rep, _ = model(idx, forced_routing=routes)
            self.assertLess((l_rec - l_rep).abs().max().item(), 1e-6)

        # Verify INT8 STE QAT + aux-loss-free MoE bias update + Engram gradient flow
        model.train()
        set_qat_mode(model, True, bits=8)
        opt = HybridMuonAdamW(model, muon_lr=0.015, adam_lr=2e-3)
        x = torch.randint(0, cfg.vocab_size, (2, 20))
        y = torch.randint(0, cfg.vocab_size, (2, 20))
        _, loss0 = model(x, y)
        for _ in range(3):
            opt.zero_grad()
            _, loss = model(x, y)
            loss.backward()
            opt.step()
            model.update_moe_biases(gamma=0.01)
        _, loss1 = model(x, y)
        self.assertLess(loss1.item(), loss0.item())




class TestToolsAndSandbox(unittest.TestCase):
    def test_calc_safe(self):
        out, ok = run_calc("sqrt(144) + 2 ** 3")
        self.assertTrue(ok)
        self.assertEqual(out, "20")

        out_bad, ok_bad = run_calc("__import__('os').system('echo hi')")
        self.assertFalse(ok_bad)

        out_exp, ok_exp = run_calc("2 ** 100000")
        self.assertFalse(ok_exp)

    def test_python_sandbox(self):
        out, ok = run_python("import math; print(math.factorial(6))")
        self.assertTrue(ok)
        self.assertEqual(out, "720")

        out_os, ok_os = run_python("import os; print(os.listdir('.'))")
        self.assertFalse(ok_os)
        self.assertIn("blocked", out_os.lower())

        out_to, ok_to = run_python("while True: pass", timeout=0.6)
        self.assertFalse(ok_to)
        self.assertIn("timeout", out_to.lower())

    def test_files_jail_and_memory(self):
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, "budget.txt"), "w", encoding="utf-8") as f:
                f.write("Q3 budget: 42000\n")
            tools = build_default_tools(tmp)

            _, _, out, ok = tools.execute("files: list")
            self.assertTrue(ok)
            self.assertIn("budget.txt", out)

            _, _, out, ok = tools.execute("files: search 42000")
            self.assertTrue(ok)
            self.assertIn("42000", out)

            # Path traversal MUST be blocked
            _, _, out, ok = tools.execute("files: read ../../etc/passwd")
            self.assertFalse(ok)
            self.assertIn("denied", out.lower())

            # Memory roundtrip
            _, _, _, ok = tools.execute("memory: set k1=48300")
            self.assertTrue(ok)
            _, _, val, ok = tools.execute("memory: get k1")
            self.assertTrue(ok)
            self.assertEqual(val, "48300")
            _, _, _, ok = tools.execute("memory: delete k1")
            self.assertTrue(ok)
            _, _, _, ok = tools.execute("memory: get k1")
            self.assertFalse(ok)


class TestFSMAndLossMasking(unittest.TestCase):
    def test_fsm_and_sft_masking(self):
        tok = ByteBPETokenizer()
        tok.train(
            [
                "calc: 42 * 2 python: print(1) files: list memory: set a=1\n" * 40,
                "The result is 84 and done.\n" * 40,
            ],
            vocab_size=340,
            verbose=False,
        )
        fsm = AgentFSM(tok, ["calc", "python", "files", "memory"], max_tool_calls=2)

        # START must forbid <|obs|>, <|user|>, <|sys|>, <|pad|>
        m0 = fsm.allowed_mask(torch.device("cpu"))
        self.assertFalse(m0[tok.token_id("<|obs|>")].item())
        self.assertFalse(m0[tok.token_id("<|user|>")].item())
        self.assertTrue(m0[tok.token_id("<|think|>")].item())
        self.assertTrue(m0[tok.token_id("<|call|>")].item())
        self.assertTrue(m0[tok.token_id("<|ans|>")].item())

        # Transition into CALL_PREFIX -> must only allow exact tool prefix tokens
        fsm.advance(tok.token_id("<|call|>"))
        self.assertEqual(fsm.state, "CALL_PREFIX")
        calc_prefix_ids = tok.encode("calc:", allow_special=False)
        for tid in calc_prefix_ids:
            m = fsm.allowed_mask(torch.device("cpu"))
            self.assertTrue(m[tid].item())
            fsm.advance(tid)
        self.assertEqual(fsm.state, "IN_CALL_ARGS")

        # Verify SFT loss masking hides sys/user/obs and exposes think/call/end_call/ans/eos
        traj = (
            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>What is 2+2?"
            f"<|think|>calc<|call|>calc: 2+2<|end_call|><|obs|>4"
            f"<|think|>done<|ans|>4<|eos|>"
        )
        x, y = encode_sft_trajectory(tok, traj, max_seq_len=256)
        obs_id = tok.token_id("<|obs|>")
        think_id = tok.token_id("<|think|>")
        end_call_id = tok.token_id("<|end_call|>")
        eos_id = tok.eos_id

        # <|obs|> must NEVER be an unmasked target
        self.assertNotIn(obs_id, y)
        # <|think|>, <|end_call|>, <|eos|> MUST be unmasked targets
        self.assertIn(think_id, y)
        self.assertIn(end_call_id, y)
        self.assertIn(eos_id, y)

        # Smoke test AgentRuntime with untrained tiny model under FSM
        cfg = get_model_preset("cpu-micro")
        cfg.vocab_size = tok.vocab_size
        model = MicroAgentLM(cfg).eval()
        with tempfile.TemporaryDirectory() as tmp:
            tools = build_default_tools(tmp)
            rt = AgentRuntime(model, tok, tools, max_tool_calls=1, constrained=True)
            res = rt.run("What is 2+2?", temperature=0.0)
            self.assertTrue(res.valid_syntax)
            self.assertLessEqual(res.tool_calls_made, 1)


if __name__ == "__main__":
    unittest.main(verbosity=2)
