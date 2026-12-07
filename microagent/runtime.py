"""Multi-step KV-cached Agent Runtime with Static Prefix Reuse and FSM Fast-Forwarding."""

import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn.functional as F

from .fsm import AgentFSM
from .model import KVCache, MicroAgentLM
from .tokenizer import ByteBPETokenizer
from .tools import ToolRegistry

DEFAULT_SYSTEM_PROMPT = "Tools: calc, python, files, memory."


@dataclass
class AgentStep:
    thought: str = ""
    tool_name: Optional[str] = None
    tool_arg: Optional[str] = None
    observation: Optional[str] = None
    tool_ok: Optional[bool] = None


@dataclass
class AgentResult:
    answer: str
    steps: List[AgentStep] = field(default_factory=list)
    raw_trace: str = ""
    tokens_generated: int = 0
    forced_tokens: int = 0
    elapsed_ms: float = 0.0
    tokens_per_sec: float = 0.0
    valid_syntax: bool = True
    tool_calls_made: int = 0


def _sample_next_token(
    logits: torch.Tensor, temperature: float = 0.0, top_p: float = 0.9
) -> int:
    if temperature <= 1e-5:
        return int(torch.argmax(logits, dim=-1).item())
    scaled = logits / temperature
    probs = F.softmax(scaled, dim=-1)
    if top_p < 1.0:
        sorted_probs, sorted_idx = torch.sort(probs, descending=True)
        cumsum = torch.cumsum(sorted_probs, dim=-1)
        remove = cumsum > top_p
        remove[..., 1:] = remove[..., :-1].clone()
        remove[..., 0] = False
        sorted_probs = sorted_probs.masked_fill(remove, 0.0)
        sorted_probs = sorted_probs / sorted_probs.sum(dim=-1, keepdim=True).clamp(min=1e-8)
        choice = torch.multinomial(sorted_probs, num_samples=1)
        return int(sorted_idx.gather(-1, choice).item())
    return int(torch.multinomial(probs, num_samples=1).item())


class AgentRuntime:
    """Executes fast KV-cached multi-tool reasoning loops with static prefix reuse."""

    def __init__(
        self,
        model: MicroAgentLM,
        tokenizer: ByteBPETokenizer,
        tools: ToolRegistry,
        system_prompt: str = DEFAULT_SYSTEM_PROMPT,
        max_tool_calls: int = 4,
        constrained: bool = True,
        device: Optional[torch.device] = None,
    ):
        self.model = model
        self.model.eval()
        self.tok = tokenizer
        self.tools = tools
        self.system_prompt = system_prompt
        self.max_tool_calls = max_tool_calls
        self.constrained = constrained
        if device is not None:
            self.device = device
        else:
            params = list(model.parameters())
            if params:
                self.device = params[0].device
            else:
                bufs = list(model.buffers())
                self.device = bufs[0].device if bufs else torch.device("cpu")

        # Static System-Prompt Prefix KV-Cache: prefilled ONCE, cloned in microseconds per session!
        self._prefix_ids = self.tok.encode(
            f"<|bos|><|sys|>{self.system_prompt}", allow_special=True
        )
        self._prefix_cache = self._build_prefix_cache()

    @torch.no_grad()
    def _build_prefix_cache(self) -> KVCache:
        cache = self.model.create_kv_cache(batch_size=1, device=self.device)
        idx = torch.tensor([self._prefix_ids], dtype=torch.long, device=self.device)
        self.model(idx, kv_cache=cache)
        return cache

    def new_session(self) -> "AgentSession":
        return AgentSession(self)

    def run(
        self,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.9,
        constrained: Optional[bool] = None,
        on_event: Optional[Callable[[str, str], None]] = None,
    ) -> AgentResult:
        """Run a single standalone user prompt from a fresh static-prefix clone."""
        session = self.new_session()
        return session.ask(
            user_prompt,
            temperature=temperature,
            top_p=top_p,
            constrained=constrained,
            on_event=on_event,
        )


class AgentSession:
    """Stateful multi-turn KV-cached agent session (preserves conversation + memory across turns)."""

    def __init__(self, runtime: AgentRuntime):
        self.rt = runtime
        self.cache: KVCache = runtime._prefix_cache.clone()
        self.history_ids: List[int] = list(runtime._prefix_ids)

    @torch.no_grad()
    def _prefill_tokens(self, token_ids: List[int]) -> torch.Tensor:
        """Append token_ids into KV-cache and return last-position logits of shape (vocab_size,)."""
        max_len = self.rt.model.config.max_seq_len
        if self.cache.seq_len + len(token_ids) >= max_len - 4:
            # Sliding fallback: keep static prefix + most recent tail that fits
            keep_tail = max(32, max_len // 2 - len(self.rt._prefix_ids))
            trimmed = self.rt._prefix_ids + self.history_ids[-keep_tail:]
            self.cache = self.rt.model.create_kv_cache(batch_size=1, device=self.rt.device)
            self.history_ids = list(trimmed)
            idx_all = torch.tensor([trimmed], dtype=torch.long, device=self.rt.device)
            self.rt.model(idx_all, kv_cache=self.cache)
            if self.cache.seq_len + len(token_ids) >= max_len:
                token_ids = token_ids[-(max_len - self.cache.seq_len - 1) :]

        idx = torch.tensor([token_ids], dtype=torch.long, device=self.rt.device)
        logits, _ = self.rt.model(idx, kv_cache=self.cache)
        self.history_ids.extend(token_ids)
        return logits[0, -1, :]

    @torch.no_grad()
    def ask(
        self,
        user_prompt: str,
        temperature: float = 0.0,
        top_p: float = 0.9,
        constrained: Optional[bool] = None,
        on_event: Optional[Callable[[str, str], None]] = None,
    ) -> AgentResult:
        t0 = time.perf_counter()
        use_fsm = self.rt.constrained if constrained is None else constrained
        tok = self.rt.tok
        max_len = self.rt.model.config.max_seq_len

        user_ids = tok.encode(f"<|user|>{user_prompt.strip()}", allow_special=True)
        last_logits = self._prefill_tokens(user_ids)

        fsm = AgentFSM(
            tokenizer=tok,
            tool_names=self.rt.tools.tool_names,
            max_tool_calls=self.rt.max_tool_calls,
            max_ans_tokens=min(300, max(64, max_len - self.cache.seq_len - 64)),
        )

        steps: List[AgentStep] = []
        turn_token_ids: List[int] = list(user_ids)
        tokens_generated = 0
        forced_tokens = 0
        valid_syntax = True
        final_answer = ""
        tool_calls_made = 0

        eos_id = tok.eos_id
        end_call_id = tok.token_id("<|end_call|>")
        call_id = tok.token_id("<|call|>")
        think_id = tok.token_id("<|think|>")
        ans_id = tok.token_id("<|ans|>")
        obs_id = tok.token_id("<|obs|>")
        user_id = tok.token_id("<|user|>")

        max_loops = self.rt.max_tool_calls + 2
        for _ in range(max_loops):
            segment_ids: List[int] = []
            step_budget = min(320, max(16, max_len - self.cache.seq_len - 4))
            fsm.max_ans_tokens = min(300, max(8, step_budget - 36))
            stopped_on: Optional[int] = None

            while len(segment_ids) < step_budget and self.cache.seq_len < max_len - 2:
                # Forced-token fast-forward optimization (batched single forward pass!)
                if use_fsm:
                    forced = fsm.forced_token_sequence()
                    if forced and (self.cache.seq_len + len(forced) < max_len - 1):
                        for fid in forced:
                            fsm.advance(fid)
                        segment_ids.extend(forced)
                        turn_token_ids.extend(forced)
                        tokens_generated += len(forced)
                        forced_tokens += len(forced)
                        if forced[-1] in (eos_id, end_call_id):
                            stopped_on = forced[-1]
                            last_logits = self._prefill_tokens(forced)
                            break
                        last_logits = self._prefill_tokens(forced)
                        continue

                logits_step = fsm.apply_mask(last_logits) if use_fsm else last_logits
                # Lightweight anti-loop guard: block 3+ consecutive identical non-digit tokens
                # or repeated 2-token cycles (prevents OOD `vvvvv` / `TheTheThe` stalls without touching digits)
                if len(segment_ids) >= 3:
                    last_tok = segment_ids[-1]
                    b = tok.decode_token_bytes(last_tok)
                    is_digit_or_space = bool(b) and all(c in b"0123456789 " for c in b)
                    if not is_digit_or_space and segment_ids[-2] == last_tok and segment_ids[-3] == last_tok:
                        logits_step = logits_step.clone()
                        logits_step[last_tok] = float("-inf")
                if len(segment_ids) >= 6 and segment_ids[-2:] == segment_ids[-4:-2] == segment_ids[-6:-4]:
                    cyc_tok = segment_ids[-2]
                    b2 = tok.decode_token_bytes(cyc_tok)
                    if not (b2 and all(c in b"0123456789 " for c in b2)):
                        logits_step = logits_step.clone()
                        logits_step[cyc_tok] = float("-inf")
                nxt = _sample_next_token(logits_step, temperature=temperature, top_p=top_p)

                segment_ids.append(nxt)
                turn_token_ids.append(nxt)
                tokens_generated += 1

                if use_fsm:
                    fsm.advance(nxt)

                # Feed token into KV cache
                last_logits = self._prefill_tokens([nxt])

                if nxt == eos_id:
                    stopped_on = eos_id
                    break
                if nxt == end_call_id:
                    stopped_on = end_call_id
                    break
                if not use_fsm and nxt in (obs_id, user_id):
                    # Unconstrained model hallucinated an observation/user turn -> syntax failure
                    valid_syntax = False
                    stopped_on = nxt
                    break

            # Parse thought / call / answer from this generated segment
            thought_txt, call_txt, ans_txt, seg_valid = self._parse_segment(
                segment_ids, think_id, call_id, end_call_id, ans_id, eos_id
            )
            if not seg_valid:
                valid_syntax = False

            if thought_txt and on_event:
                on_event("think", thought_txt)

            if stopped_on == end_call_id and call_txt is not None:
                tool_calls_made += 1
                if on_event:
                    on_event("call", call_txt)
                t_name, t_arg, obs_str, ok = self.rt.tools.execute(call_txt)
                if t_name not in self.rt.tools.tools:
                    valid_syntax = False
                if on_event:
                    on_event("obs", obs_str)
                steps.append(
                    AgentStep(
                        thought=thought_txt,
                        tool_name=t_name,
                        tool_arg=t_arg,
                        observation=obs_str,
                        tool_ok=ok,
                    )
                )
                obs_ids = tok.encode(f"<|obs|>{obs_str}", allow_special=True)
                turn_token_ids.extend(obs_ids)
                last_logits = self._prefill_tokens(obs_ids)
                fsm.on_observation_injected()
                continue

            # Otherwise turn finished (answer emitted or hit budget)
            if thought_txt and not steps:
                steps.append(AgentStep(thought=thought_txt))
            elif thought_txt and steps and steps[-1].tool_name is not None:
                steps.append(AgentStep(thought=thought_txt))

            if ans_txt is not None:
                final_answer = ans_txt.strip()
            else:
                valid_syntax = False
                final_answer = tok.decode(segment_ids, skip_special=True).strip()

            if on_event:
                on_event("ans", final_answer)
            break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        tps = (tokens_generated / (elapsed_ms / 1000.0)) if elapsed_ms > 0 else 0.0

        return AgentResult(
            answer=final_answer,
            steps=steps,
            raw_trace=tok.decode(turn_token_ids, skip_special=False),
            tokens_generated=tokens_generated,
            forced_tokens=forced_tokens,
            elapsed_ms=elapsed_ms,
            tokens_per_sec=tps,
            valid_syntax=valid_syntax,
            tool_calls_made=tool_calls_made,
        )

    def _parse_segment(
        self,
        ids: List[int],
        think_id: int,
        call_id: int,
        end_call_id: int,
        ans_id: int,
        eos_id: int,
    ) -> Tuple[str, Optional[str], Optional[str], bool]:
        tok = self.rt.tok
        thought_buf: List[int] = []
        call_buf: Optional[List[int]] = None
        ans_buf: Optional[List[int]] = None
        mode: Optional[str] = None
        valid = True

        for tid in ids:
            if tid == think_id:
                mode = "think"
            elif tid == call_id:
                mode = "call"
                call_buf = []
            elif tid == end_call_id:
                if mode != "call":
                    valid = False
                mode = None
            elif tid == ans_id:
                mode = "ans"
                ans_buf = []
            elif tid == eos_id:
                if mode != "ans":
                    valid = False
                mode = None
            else:
                if mode == "think":
                    thought_buf.append(tid)
                elif mode == "call" and call_buf is not None:
                    call_buf.append(tid)
                elif mode == "ans" and ans_buf is not None:
                    ans_buf.append(tid)
                else:
                    valid = False

        thought_str = tok.decode(thought_buf, skip_special=True).strip() if thought_buf else ""
        call_str = tok.decode(call_buf, skip_special=True).strip() if call_buf is not None else None
        ans_str = tok.decode(ans_buf, skip_special=True).strip() if ans_buf is not None else None
        return thought_str, call_str, ans_str, valid
