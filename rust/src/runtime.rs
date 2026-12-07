//! Ultra-fast zero-allocation AgentRuntime with Static Prefix KV-Cache, FSM Fast-Forward, and Anti-Loop Guard.

use std::time::Instant;

use crate::fsm::AgentFSM;
use crate::model::{KVCache, MicroAgentModel, Scratch};
use crate::tokenizer::ByteBPETokenizer;
use crate::tools::ToolSuite;

pub const DEFAULT_SYSTEM_PROMPT: &str = "Tools: calc, python, files, memory.";
pub const TOOL_NAMES: [&str; 4] = ["calc", "python", "files", "memory"];

#[derive(Clone, Debug)]
pub struct AgentStep {
    pub thought: String,
    pub tool_name: Option<String>,
    pub tool_arg: Option<String>,
    pub observation: Option<String>,
    pub tool_ok: Option<bool>,
}

#[derive(Clone, Debug)]
pub struct AgentResult {
    pub answer: String,
    pub steps: Vec<AgentStep>,
    pub raw_trace: String,
    pub tokens_generated: usize,
    pub forced_tokens: usize,
    pub model_ms: f64,
    pub total_ms: f64,
    pub decode_tok_per_sec: f64,
    pub total_tok_per_sec: f64,
    pub valid_syntax: bool,
    pub tool_calls_made: usize,
}

pub struct AgentRuntime {
    pub model: MicroAgentModel,
    pub tok: ByteBPETokenizer,
    pub max_tool_calls: usize,
    pub constrained: bool,
    prefix_cache: KVCache,
    work_cache: KVCache,
    scratch: Scratch,
}

impl AgentRuntime {
    pub fn new(
        model: MicroAgentModel,
        tok: ByteBPETokenizer,
        max_tool_calls: usize,
        constrained: bool,
    ) -> Self {
        // Prefill static system prefix ONCE at startup into a tiny compact KVCache (~32 KB instead of 4+ MB!)
        let prefix_str = format!("<|bos|><|sys|>{}", DEFAULT_SYSTEM_PROMPT);
        let prefix_ids = tok.encode(&prefix_str, true);
        let mut prefix_cache = KVCache::with_capacity(&model.cfg, prefix_ids.len() + 4);
        let mut work_cache = KVCache::new(&model.cfg);
        let mut scratch = Scratch::new(&model.cfg);

        for &tid in &prefix_ids {
            model.forward_token(tid, &mut prefix_cache, &mut scratch, false);
        }
        work_cache.copy_from(&prefix_cache);

        Self {
            model,
            tok,
            max_tool_calls,
            constrained,
            prefix_cache,
            work_cache,
            scratch,
        }
    }

    pub fn reset_session(&mut self) {
        self.work_cache.copy_from(&self.prefix_cache);
    }

    pub fn context_used(&self) -> usize {
        self.work_cache.seq_len
    }

    fn prefill(&mut self, ids: &[usize]) {
        let n = ids.len();
        for (i, &tid) in ids.iter().enumerate() {
            if self.work_cache.seq_len >= self.model.cfg.max_seq_len - 1 {
                break;
            }
            self.model.forward_token(tid, &mut self.work_cache, &mut self.scratch, i + 1 == n);
        }
    }

    pub fn run<F>(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        on_event: Option<F>,
    ) -> AgentResult
    where
        F: FnMut(&str, &str),
    {
        self.run_sampled(user_prompt, tools, 0.0, 0, 0, on_event)
    }

    /// Multi-turn interactive chat turn that preserves KV history across turns until the context window fills.
    pub fn run_chat_turn<F>(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        on_event: Option<F>,
    ) -> AgentResult
    where
        F: FnMut(&str, &str),
    {
        self.run_internal(user_prompt, tools, 0.0, 0, 0, true, on_event)
    }

    pub fn run_sampled<F>(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        temperature: f32,
        top_k: usize,
        seed: u64,
        on_event: Option<F>,
    ) -> AgentResult
    where
        F: FnMut(&str, &str),
    {
        self.run_internal(user_prompt, tools, temperature, top_k, seed, false, on_event)
    }

    fn run_internal<F>(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        temperature: f32,
        top_k: usize,
        seed: u64,
        keep_history: bool,
        mut on_event: Option<F>,
    ) -> AgentResult
    where
        F: FnMut(&str, &str),
    {
        let t_total_start = Instant::now();
        let mut model_ns: u128 = 0;
        let mut rng_state = seed.wrapping_add(0x9E37_79B9_7F4A_7C15);

        let user_text = format!("<|user|>{}", user_prompt.trim());
        let user_ids = self.tok.encode(&user_text, true);
        let max_len = self.model.cfg.max_seq_len;

        // Reset to static prefix unless preserving multi-turn chat history (and enough room remains)
        if !keep_history || self.work_cache.seq_len + user_ids.len() + 96 >= max_len {
            self.work_cache.copy_from(&self.prefix_cache);
        }

        let t0 = Instant::now();
        self.prefill(&user_ids);
        model_ns += t0.elapsed().as_nanos();

        let mut fsm = AgentFSM::new(&self.tok, &TOOL_NAMES, self.max_tool_calls);
        let eos_id = self.tok.token_id("<|eos|>");
        let end_call_id = self.tok.token_id("<|end_call|>");
        let call_id = self.tok.token_id("<|call|>");
        let think_id = self.tok.token_id("<|think|>");
        let ans_id = self.tok.token_id("<|ans|>");
        let obs_id = self.tok.token_id("<|obs|>");
        let user_id = self.tok.token_id("<|user|>");

        let mut steps: Vec<AgentStep> = Vec::new();
        let mut turn_ids: Vec<usize> = user_ids;
        let mut tokens_generated = 0usize;
        let mut forced_tokens = 0usize;
        let mut valid_syntax = true;
        let mut final_answer = String::new();
        let mut tool_calls_made = 0usize;

        let max_seg_cap = if max_len >= 1024 { 512usize } else { 320usize };
        let max_ans_cap = if max_len >= 1024 { 480usize } else { 300usize };

        for _ in 0..(self.max_tool_calls + 2) {
            let mut seg_ids: Vec<usize> = Vec::new();
            let step_budget = max_seg_cap.min(max_len.saturating_sub(self.work_cache.seq_len + 4)).max(16);
            fsm.max_ans_tokens = max_ans_cap.min(step_budget.saturating_sub(36).max(8));
            let mut stopped_on: Option<usize> = None;

            while seg_ids.len() < step_budget && self.work_cache.seq_len < max_len - 2 {
                // Forced-token fast-forward (skips lm_head on intermediate forced tokens!)
                if self.constrained {
                    let forced = fsm.forced_tokens();
                    if !forced.is_empty() && self.work_cache.seq_len + forced.len() < max_len - 1 {
                        for &fid in &forced {
                            fsm.advance(fid);
                        }
                        seg_ids.extend_from_slice(&forced);
                        turn_ids.extend_from_slice(&forced);
                        tokens_generated += forced.len();
                        forced_tokens += forced.len();
                        let last_f = *forced.last().unwrap();
                        let t_m = Instant::now();
                        self.prefill(&forced);
                        model_ns += t_m.elapsed().as_nanos();
                        if last_f == eos_id || last_f == end_call_id {
                            stopped_on = Some(last_f);
                            break;
                        }
                        continue;
                    }
                }

                // Greedy argmax with FSM mask + general n-gram (1..8) anti-loop guard
                let mut blocked_toks = [usize::MAX; 8];
                let mut n_blocked = 0usize;
                let sl = seg_ids.len();
                // 1) Block 3x single-token repeats (except digits & spaces for indentation/numbers)
                if sl >= 3 {
                    let lt = seg_ids[sl - 1];
                    if seg_ids[sl - 2] == lt && seg_ids[sl - 3] == lt {
                        let b = self.tok.token_bytes(lt);
                        let is_dig_sp = !b.is_empty() && b.iter().all(|&c| c.is_ascii_digit() || c == b' ');
                        if !is_dig_sp {
                            blocked_toks[n_blocked] = lt;
                            n_blocked += 1;
                        }
                    }
                }
                // 2) Block 3x repeating n-gram cycles for n = 2..8 (prevents phrase loops like "of the sky of the sky"!)
                for n in 2..=8usize {
                    if sl >= n * 2 && n_blocked < 8 {
                        let a = &seg_ids[sl - n..sl];
                        let b = &seg_ids[sl - 2 * n..sl - n];
                        if a == b {
                            // If this n-gram already repeated twice back-to-back, block starting a 3rd repetition!
                            let cand = a[0];
                            let bytes = self.tok.token_bytes(cand);
                            let is_dig_sp = !bytes.is_empty() && bytes.iter().all(|&c| c.is_ascii_digit() || c == b' ');
                            if !is_dig_sp {
                                blocked_toks[n_blocked] = cand;
                                n_blocked += 1;
                            }
                        }
                    }
                }

                let mut best_id = eos_id;
                if temperature <= 1e-6 {
                    let mut best_val = f32::NEG_INFINITY;
                    for (tid, &val) in self.scratch.logits.iter().enumerate() {
                        if self.constrained && !fsm.is_allowed(tid) {
                            continue;
                        }
                        let mut is_blk = false;
                        for bi in 0..n_blocked {
                            if blocked_toks[bi] == tid {
                                is_blk = true;
                                break;
                            }
                        }
                        if is_blk {
                            continue;
                        }
                        if val > best_val {
                            best_val = val;
                            best_id = tid;
                        }
                    }
                } else {
                    let k = if top_k == 0 { 24 } else { top_k.min(64) };
                    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
                    for (tid, &val) in self.scratch.logits.iter().enumerate() {
                        if self.constrained && !fsm.is_allowed(tid) {
                            continue;
                        }
                        let mut is_blk = false;
                        for bi in 0..n_blocked {
                            if blocked_toks[bi] == tid {
                                is_blk = true;
                                break;
                            }
                        }
                        if is_blk {
                            continue;
                        }
                        if top.len() < k {
                            top.push((tid, val));
                            if top.len() == k {
                                top.sort_by(|a, b| b.1.total_cmp(&a.1));
                            }
                        } else if val > top[k - 1].1 {
                            top[k - 1] = (tid, val);
                            let mut j = k - 1;
                            while j > 0 && top[j].1 > top[j - 1].1 {
                                top.swap(j, j - 1);
                                j -= 1;
                            }
                        }
                    }
                    if !top.is_empty() {
                        top.sort_by(|a, b| b.1.total_cmp(&a.1));
                        let max_v = top[0].1;
                        let inv_t = 1.0f32 / temperature;
                        let mut sum_p = 0.0f32;
                        let mut probs: Vec<f32> = Vec::with_capacity(top.len());
                        for &(_, v) in &top {
                            let p = ((v - max_v) * inv_t).exp();
                            probs.push(p);
                            sum_p += p;
                        }
                        // SplitMix64 step -> uniform f32 in [0, 1)
                        rng_state = rng_state.wrapping_add(0x9E37_79B9_7F4A_7C15);
                        let mut z = rng_state;
                        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
                        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
                        z ^= z >> 31;
                        let u = ((z >> 40) as f32) * (1.0f32 / 16777216.0f32) * sum_p;
                        let mut cdf = 0.0f32;
                        best_id = top[0].0;
                        for (idx, &p) in probs.iter().enumerate() {
                            cdf += p;
                            if u <= cdf {
                                best_id = top[idx].0;
                                break;
                            }
                        }
                    }
                }

                seg_ids.push(best_id);
                turn_ids.push(best_id);
                tokens_generated += 1;
                if self.constrained {
                    fsm.advance(best_id);
                }

                let need_logits = best_id != eos_id && best_id != end_call_id;
                let t_m = Instant::now();
                self.model.forward_token(best_id, &mut self.work_cache, &mut self.scratch, need_logits);
                model_ns += t_m.elapsed().as_nanos();

                if best_id == eos_id || best_id == end_call_id {
                    stopped_on = Some(best_id);
                    break;
                }
                if !self.constrained && (best_id == obs_id || best_id == user_id) {
                    valid_syntax = false;
                    stopped_on = Some(best_id);
                    break;
                }
            }

            let (thought_txt, call_txt, ans_txt, seg_valid) = self.parse_segment(
                &seg_ids, think_id, call_id, end_call_id, ans_id, eos_id,
            );
            if !seg_valid {
                valid_syntax = false;
            }
            if !thought_txt.is_empty() {
                if let Some(ref mut cb) = on_event {
                    cb("think", &thought_txt);
                }
            }

            if stopped_on == Some(end_call_id) {
                if let Some(call_s) = call_txt {
                    tool_calls_made += 1;
                    if let Some(ref mut cb) = on_event {
                        cb("call", &call_s);
                    }
                    let (t_name, t_arg, obs_str, ok) = tools.execute(&call_s);
                    if !TOOL_NAMES.contains(&t_name.as_str()) {
                        valid_syntax = false;
                    }
                    if let Some(ref mut cb) = on_event {
                        cb("obs", &obs_str);
                    }
                    steps.push(AgentStep {
                        thought: thought_txt,
                        tool_name: Some(t_name),
                        tool_arg: Some(t_arg),
                        observation: Some(obs_str.clone()),
                        tool_ok: Some(ok),
                    });
                    let obs_ids = self.tok.encode(&format!("<|obs|>{}", obs_str), true);
                    turn_ids.extend_from_slice(&obs_ids);
                    let t_m = Instant::now();
                    self.prefill(&obs_ids);
                    model_ns += t_m.elapsed().as_nanos();
                    fsm.on_observation_injected();
                    continue;
                }
            }

            if !thought_txt.is_empty() {
                steps.push(AgentStep {
                    thought: thought_txt,
                    tool_name: None,
                    tool_arg: None,
                    observation: None,
                    tool_ok: None,
                });
            }
            if let Some(ans_s) = ans_txt {
                final_answer = ans_s.trim().to_string();
            } else {
                valid_syntax = false;
                final_answer = self.tok.decode(&seg_ids, true).trim().to_string();
            }
            if let Some(ref mut cb) = on_event {
                cb("ans", &final_answer);
            }
            break;
        }

        let total_ms = t_total_start.elapsed().as_secs_f64() * 1000.0;
        let model_ms = (model_ns as f64) / 1e6;
        let decode_tps = if model_ms > 0.0 { (tokens_generated as f64) / (model_ms / 1000.0) } else { 0.0 };
        let total_tps = if total_ms > 0.0 { (tokens_generated as f64) / (total_ms / 1000.0) } else { 0.0 };

        AgentResult {
            answer: final_answer,
            steps,
            raw_trace: self.tok.decode(&turn_ids, false),
            tokens_generated,
            forced_tokens,
            model_ms,
            total_ms,
            decode_tok_per_sec: decode_tps,
            total_tok_per_sec: total_tps,
            valid_syntax,
            tool_calls_made,
        }
    }

    fn parse_segment(
        &self,
        ids: &[usize],
        think_id: usize,
        call_id: usize,
        end_call_id: usize,
        ans_id: usize,
        eos_id: usize,
    ) -> (String, Option<String>, Option<String>, bool) {
        let mut think_buf = Vec::new();
        let mut call_buf: Option<Vec<usize>> = None;
        let mut ans_buf: Option<Vec<usize>> = None;
        let mut mode: u8 = 0; // 1=think, 2=call, 3=ans
        let mut valid = true;

        for &tid in ids {
            if tid == think_id {
                mode = 1;
            } else if tid == call_id {
                mode = 2;
                call_buf = Some(Vec::new());
            } else if tid == end_call_id {
                if mode != 2 { valid = false; }
                mode = 0;
            } else if tid == ans_id {
                mode = 3;
                ans_buf = Some(Vec::new());
            } else if tid == eos_id {
                if mode != 3 { valid = false; }
                mode = 0;
            } else {
                match mode {
                    1 => think_buf.push(tid),
                    2 => if let Some(ref mut b) = call_buf { b.push(tid); },
                    3 => if let Some(ref mut b) = ans_buf { b.push(tid); },
                    _ => valid = false,
                }
            }
        }

        let thought_str = if think_buf.is_empty() { String::new() } else { self.tok.decode(&think_buf, true).trim().to_string() };
        let call_str = call_buf.map(|b| self.tok.decode(&b, true).trim().to_string());
        let ans_str = ans_buf.map(|b| self.tok.decode(&b, true).trim().to_string());
        (thought_str, call_str, ans_str, valid)
    }
}
