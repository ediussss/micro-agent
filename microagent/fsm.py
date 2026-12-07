"""Finite-State Machine (FSM) Constrained Decoder with Tool-Prefix Trie & Forced-Token Fast-Forward."""

from typing import Dict, List, Optional, Set, Tuple

import torch

from .tokenizer import ByteBPETokenizer


class _TrieNode:
    def __init__(self) -> None:
        self.children: Dict[int, "_TrieNode"] = {}
        self.is_terminal: bool = False


class AgentFSM:
    """Enforces valid MicroAgent protocol transitions and tool names during decoding.

    States:
      - START: right after <|user|>... or <|obs|>...
      - IN_THINK: inside compressed symbolic <|think|>...
      - CALL_PREFIX: right after <|call|>, matching exact tokenized `tool_name:` via prefix trie
      - IN_CALL_ARGS: generating tool argument until <|end_call|>
      - IN_ANS: generating final answer until <|eos|>
      - DONE: generation complete for this step (either <|end_call|> or <|eos|>)
    """

    def __init__(
        self,
        tokenizer: ByteBPETokenizer,
        tool_names: List[str],
        max_tool_calls: int = 4,
        max_think_tokens: int = 36,
        max_call_tokens: int = 128,
        max_ans_tokens: int = 420,
    ):
        self.tok = tokenizer
        self.vocab_size = tokenizer.vocab_size
        self.max_tool_calls = max_tool_calls
        self.max_think_tokens = max_think_tokens
        self.max_call_tokens = max_call_tokens
        self.max_ans_tokens = max_ans_tokens

        # Cache special token IDs
        self.pad_id = tokenizer.token_id("<|pad|>")
        self.bos_id = tokenizer.token_id("<|bos|>")
        self.eos_id = tokenizer.token_id("<|eos|>")
        self.sys_id = tokenizer.token_id("<|sys|>")
        self.user_id = tokenizer.token_id("<|user|>")
        self.think_id = tokenizer.token_id("<|think|>")
        self.call_id = tokenizer.token_id("<|call|>")
        self.end_call_id = tokenizer.token_id("<|end_call|>")
        self.obs_id = tokenizer.token_id("<|obs|>")
        self.ans_id = tokenizer.token_id("<|ans|>")

        self.special_ids: Set[int] = set(range(len(tokenizer.special_tokens)))
        self.domain_ids: Set[int] = {
            i for i, t in enumerate(tokenizer.special_tokens) if t.startswith("<|dom:")
        }
        self.content_mask = torch.ones(self.vocab_size, dtype=torch.bool)
        for sid in self.special_ids:
            self.content_mask[sid] = False

        # Build exact token-ID prefix trie for `tool_name:` (no trailing space so BPE word boundaries match!)
        self.prefix_root = _TrieNode()
        for name in tool_names:
            ids = tokenizer.encode(f"{name}:", allow_special=False)
            node = self.prefix_root
            for tid in ids:
                if tid not in node.children:
                    node.children[tid] = _TrieNode()
                node = node.children[tid]
            node.is_terminal = True

        self.reset_turn()

    def reset_turn(self, calls_used: int = 0) -> None:
        self.state = "START"
        self.calls_used = calls_used
        self.think_len = 0
        self.arg_len = 0
        self.ans_len = 0
        self.has_thought = False
        self.trie_node: _TrieNode = self.prefix_root

    def on_observation_injected(self) -> None:
        """Reset step state after external tool observation `<|obs|>...` is appended."""
        self.state = "START"
        self.think_len = 0
        self.arg_len = 0
        self.has_thought = False
        self.trie_node = self.prefix_root

    def forced_token_sequence(self) -> List[int]:
        """Return any deterministic chain of forced single-choice tokens (fast-forward optimization)."""
        forced: List[int] = []
        if self.state == "CALL_PREFIX":
            node = self.trie_node
            while not node.is_terminal and len(node.children) == 1:
                tid, nxt = next(iter(node.children.items()))
                forced.append(tid)
                node = nxt
        elif self.state == "IN_THINK" and self.think_len >= self.max_think_tokens:
            if self.calls_used >= self.max_tool_calls:
                forced.append(self.ans_id)
        elif self.state == "IN_CALL_ARGS" and self.arg_len >= self.max_call_tokens:
            forced.append(self.end_call_id)
        elif self.state == "IN_ANS" and self.ans_len >= self.max_ans_tokens:
            forced.append(self.eos_id)
        return forced

    def allowed_mask(self, device: torch.device) -> torch.Tensor:
        """Return boolean mask of shape (vocab_size,) where True = legal next token."""
        if self.state == "START":
            mask = torch.zeros(self.vocab_size, dtype=torch.bool)
            if not self.has_thought:
                mask[self.think_id] = True
            if self.calls_used < self.max_tool_calls:
                mask[self.call_id] = True
            mask[self.ans_id] = True
            return mask.to(device)

        if self.state == "IN_THINK":
            if self.think_len >= self.max_think_tokens:
                mask = torch.zeros(self.vocab_size, dtype=torch.bool)
                if self.calls_used < self.max_tool_calls:
                    mask[self.call_id] = True
                mask[self.ans_id] = True
                return mask.to(device)
            mask = self.content_mask.clone()
            if self.think_len == 0:
                for did in self.domain_ids:
                    mask[did] = True
            if self.think_len >= 1:
                if self.calls_used < self.max_tool_calls:
                    mask[self.call_id] = True
                mask[self.ans_id] = True
            return mask.to(device)

        if self.state == "CALL_PREFIX":
            mask = torch.zeros(self.vocab_size, dtype=torch.bool)
            for tid in self.trie_node.children.keys():
                mask[tid] = True
            return mask.to(device)

        if self.state == "IN_CALL_ARGS":
            if self.arg_len >= self.max_call_tokens:
                mask = torch.zeros(self.vocab_size, dtype=torch.bool)
                mask[self.end_call_id] = True
                return mask.to(device)
            mask = self.content_mask.clone()
            if self.arg_len >= 1:
                mask[self.end_call_id] = True
            return mask.to(device)

        if self.state == "IN_ANS":
            if self.ans_len >= self.max_ans_tokens:
                mask = torch.zeros(self.vocab_size, dtype=torch.bool)
                mask[self.eos_id] = True
                return mask.to(device)
            mask = self.content_mask.clone()
            if self.ans_len >= 1:
                mask[self.eos_id] = True
            return mask.to(device)

        # DONE fallback
        mask = torch.zeros(self.vocab_size, dtype=torch.bool)
        mask[self.eos_id] = True
        return mask.to(device)

    def apply_mask(self, logits: torch.Tensor) -> torch.Tensor:
        """Mask illegal tokens to -inf on logits tensor of shape (..., vocab_size)."""
        mask = self.allowed_mask(logits.device)
        return logits.masked_fill(~mask, float("-inf"))

    def advance(self, token_id: int) -> str:
        """Update FSM state given the emitted token ID and return resulting state."""
        if self.state == "START":
            if token_id == self.think_id:
                self.state = "IN_THINK"
                self.think_len = 0
                self.has_thought = True
            elif token_id == self.call_id:
                self.state = "CALL_PREFIX"
                self.trie_node = self.prefix_root
            elif token_id == self.ans_id:
                self.state = "IN_ANS"
                self.ans_len = 0
        elif self.state == "IN_THINK":
            if token_id == self.call_id:
                self.state = "CALL_PREFIX"
                self.trie_node = self.prefix_root
            elif token_id == self.ans_id:
                self.state = "IN_ANS"
                self.ans_len = 0
            else:
                self.think_len += 1
        elif self.state == "CALL_PREFIX":
            if token_id in self.trie_node.children:
                self.trie_node = self.trie_node.children[token_id]
                if self.trie_node.is_terminal:
                    self.state = "IN_CALL_ARGS"
                    self.arg_len = 0
        elif self.state == "IN_CALL_ARGS":
            if token_id == self.end_call_id:
                self.calls_used += 1
                self.state = "DONE_CALL"
            else:
                self.arg_len += 1
        elif self.state == "IN_ANS":
            if token_id == self.eos_id:
                self.state = "DONE_ANS"
            else:
                self.ans_len += 1
        return self.state
