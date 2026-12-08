//! Ultra-fast zero-allocation AgentRuntime with Static Prefix KV-Cache, FSM Fast-Forward, and Anti-Loop Guard.

use std::fs;
use std::process::Command;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use crate::fsm::AgentFSM;
use crate::model::{KVCache, MicroAgentModel, Scratch};
use crate::tokenizer::ByteBPETokenizer;
use crate::tools::ToolSuite;

static VERIFY_SEQ: AtomicU64 = AtomicU64::new(1);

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
        self.run_internal(user_prompt, tools, 0.0, 0, 0.0, 1.0, 0, false, "", on_event)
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
        self.run_internal(user_prompt, tools, 0.0, 0, 0.0, 1.0, 0, true, "", on_event)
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
        let mp = if temperature > 1e-6 { 0.08 } else { 0.0 };
        self.run_internal(user_prompt, tools, temperature, top_k, mp, 1.0, seed, false, "", on_event)
    }

    /// Extended sampler supporting min-p filtering, gentle repetition penalty, and persistent multi-turn KV history.
    pub fn run_sampled_ex<F>(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        temperature: f32,
        top_k: usize,
        min_p: f32,
        rep_penalty: f32,
        seed: u64,
        keep_history: bool,
        on_event: Option<F>,
    ) -> AgentResult
    where
        F: FnMut(&str, &str),
    {
        self.run_internal(user_prompt, tools, temperature, top_k, min_p, rep_penalty, seed, keep_history, "", on_event)
    }

    /// Extended sampler with optional forced assistant prefix (for Prefix-RFT & Step-Branching in Self-Training v3).
    pub fn run_sampled_prefix<F>(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        temperature: f32,
        top_k: usize,
        min_p: f32,
        rep_penalty: f32,
        seed: u64,
        keep_history: bool,
        forced_prefix: &str,
        on_event: Option<F>,
    ) -> AgentResult
    where
        F: FnMut(&str, &str),
    {
        self.run_internal(
            user_prompt,
            tools,
            temperature,
            top_k,
            min_p,
            rep_penalty,
            seed,
            keep_history,
            forced_prefix,
            on_event,
        )
    }

    /// Opt-in `--verify` mode: runs 1-shot greedy, syntax/compile-checks fenced Python/Rust/C++ output,
    /// and if an error is found, feeds the concise compiler diagnostic back for a 1-turn 2K self-repair.
    /// Returns `(final_result, status_label)` where status_label is `"ok"`, `"repaired"`, or `"unchanged"`.
    pub fn run_verified(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        keep_history: bool,
    ) -> (AgentResult, &'static str) {
        let first = self.run_internal(user_prompt, tools, 0.0, 0, 0.0, 1.0, 0, keep_history, "", None::<fn(&str, &str)>);
        match verify_answer_code(&first.answer) {
            Ok(_) => (first, "ok"),
            Err((lang, diag)) => {
                let fix_prompt = format!(
                    "Fix this {} error:\n{}\nWrite the corrected {} code.",
                    lang, diag, lang
                );
                let second = self.run_internal(&fix_prompt, tools, 0.0, 0, 0.0, 1.0, 0, true, "", None::<fn(&str, &str)>);
                if verify_answer_code(&second.answer).is_ok() {
                    (second, "repaired")
                } else {
                    (first, "unchanged")
                }
            }
        }
    }

    fn run_internal<F>(
        &mut self,
        user_prompt: &str,
        tools: &mut ToolSuite,
        temperature: f32,
        top_k: usize,
        min_p: f32,
        rep_penalty: f32,
        seed: u64,
        keep_history: bool,
        forced_prefix: &str,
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
        let mut init_seg_ids: Vec<usize> = Vec::new();

        // Optional forced assistant prefix (for Prefix-RFT code completion & Step-Branching after <|obs|>!)
        if !forced_prefix.is_empty() {
            let pref_ids = self.tok.encode(forced_prefix, true);
            if !pref_ids.is_empty() && self.work_cache.seq_len + pref_ids.len() + 8 < max_len {
                let t_p = Instant::now();
                self.prefill(&pref_ids);
                model_ns += t_p.elapsed().as_nanos();
                turn_ids.extend_from_slice(&pref_ids);
                forced_tokens += pref_ids.len();
                let mut in_obs = false;
                for &pid in &pref_ids {
                    if pid == obs_id {
                        let (th, call_opt, _, _) = self.parse_segment(
                            &init_seg_ids, think_id, call_id, end_call_id, ans_id, eos_id,
                        );
                        if let Some(call_s) = call_opt {
                            let t_name = call_s.split(':').next().unwrap_or("").trim().to_string();
                            let t_arg = call_s.split_once(':').map(|x| x.1.trim().to_string()).unwrap_or_default();
                            tool_calls_made += 1;
                            steps.push(AgentStep {
                                thought: th,
                                tool_name: if t_name.is_empty() { None } else { Some(t_name) },
                                tool_arg: Some(t_arg),
                                observation: None,
                                tool_ok: Some(true),
                            });
                        }
                        init_seg_ids.clear();
                        fsm.on_observation_injected();
                        in_obs = true;
                    } else if in_obs && (pid == think_id || pid == call_id || pid == ans_id) {
                        in_obs = false;
                        init_seg_ids.push(pid);
                        if self.constrained {
                            fsm.advance(pid);
                        }
                    } else if !in_obs {
                        init_seg_ids.push(pid);
                        if self.constrained {
                            fsm.advance(pid);
                        }
                    }
                }
            }
        }

        let max_seg_cap = if max_len >= 1024 { 512usize } else { 320usize };
        let max_ans_cap = if max_len >= 1024 { 480usize } else { 300usize };

        for seg_iter in 0..(self.max_tool_calls + 2) {
            let mut seg_ids: Vec<usize> = if seg_iter == 0 { std::mem::take(&mut init_seg_ids) } else { Vec::new() };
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
                // 2) Block 3x repeating n-gram cycles for n = 2..8 (prevents phrase & identifier loops like "1040_2_1040_2"!)
                for n in 2..=8usize {
                    if sl >= n * 2 && n_blocked < 8 {
                        let a = &seg_ids[sl - n..sl];
                        let b = &seg_ids[sl - 2 * n..sl - n];
                        if a == b {
                            // If this n-gram already repeated twice back-to-back, block starting a 3rd repetition!
                            // Only exempt spaces/digits for short n=2 cycles (like "00" or "  "); for n>=3 always break loops.
                            let cand = a[0];
                            let bytes = self.tok.token_bytes(cand);
                            let is_sp = !bytes.is_empty() && bytes.iter().all(|&c| c == b' ');
                            let is_dig_sp = !bytes.is_empty() && bytes.iter().all(|&c| c.is_ascii_digit() || c == b' ');
                            if (n >= 3 && !is_sp) || (n == 2 && !is_dig_sp) {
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
                    let recent_start = sl.saturating_sub(32);
                    let recent_slice = &seg_ids[recent_start..sl];
                    let apply_rep = rep_penalty > 1.001;
                    let mut top: Vec<(usize, f32)> = Vec::with_capacity(k + 1);
                    for (tid, &raw_val) in self.scratch.logits.iter().enumerate() {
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
                        let mut val = raw_val;
                        if apply_rep && tid >= self.model.cfg.special_token_cutoff && recent_slice.contains(&tid) {
                            let bytes = self.tok.token_bytes(tid);
                            let safe_struct = !bytes.is_empty()
                                && bytes.iter().all(|&c| {
                                    c.is_ascii_whitespace()
                                        || c.is_ascii_digit()
                                        || matches!(c, b'(' | b')' | b'{' | b'}' | b'[' | b']' | b';' | b',' | b':' | b'.')
                                });
                            if !safe_struct {
                                val = if val > 0.0 { val / rep_penalty } else { val * rep_penalty };
                            }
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
                        let mp_thresh = min_p.clamp(0.0, 0.99);
                        let mut sum_p = 0.0f32;
                        let mut probs: Vec<f32> = Vec::with_capacity(top.len());
                        for (idx, &(_, v)) in top.iter().enumerate() {
                            let p = ((v - max_v) * inv_t).exp();
                            // Min-p truncation: drop garbage tail tokens with p < min_p * p_max (always keep top-1)
                            if idx > 0 && mp_thresh > 0.0 && p < mp_thresh {
                                break;
                            }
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

/// Extract the first fenced code block and its normalized language (`"python"`, `"rust"`, or `"cpp"`).
pub fn extract_fenced_code(answer: &str) -> Option<(&'static str, String)> {
    let start = answer.find("```")?;
    let after = &answer[start + 3..];
    let nl = after.find('\n')?;
    let lang_raw = after[..nl].trim().to_ascii_lowercase();
    let lang = match lang_raw.as_str() {
        "python" | "py" => "python",
        "rust" | "rs" => "rust",
        "cpp" | "c++" | "cc" | "cxx" => "cpp",
        _ => return None,
    };
    let rest = &after[nl + 1..];
    let body = match rest.find("```") {
        Some(end) => &rest[..end],
        None => rest,
    };
    let trimmed = body.trim();
    if trimmed.is_empty() {
        return None;
    }
    Some((lang, trimmed.to_string()))
}

fn compact_diag(stderr: &str) -> String {
    let mut picked = String::new();
    for line in stderr.lines() {
        let l = line.trim();
        if l.is_empty() || l.starts_with("-->") || l.starts_with('|') || l.starts_with("For more information") {
            continue;
        }
        if l.contains("error") || l.contains("Error") || l.contains("SyntaxError") || picked.is_empty() {
            if !picked.is_empty() {
                picked.push_str(" | ");
            }
            picked.push_str(l);
            if picked.len() >= 150 {
                break;
            }
        }
    }
    if picked.len() > 160 {
        picked.truncate(160);
    }
    if picked.is_empty() {
        "syntax/compile error".to_string()
    } else {
        picked
    }
}

/// Fast local syntax/compile verifier for `--verify` mode (Python AST, Rust rustc --crate-type lib, C++17 g++ -fsyntax-only).
/// Returns `Ok(None)` if no code block is present, `Ok(Some(lang))` if valid, or `Err((lang, concise_error))`.
pub fn verify_answer_code(answer: &str) -> Result<Option<&'static str>, (String, String)> {
    let Some((lang, code)) = extract_fenced_code(answer) else {
        return Ok(None);
    };
    let seq = VERIFY_SEQ.fetch_add(1, Ordering::Relaxed);
    let pid = std::process::id();
    let tmp_dir = std::env::temp_dir();

    match lang {
        "python" => {
            let path = tmp_dir.join(format!("microagent_verify_{}_{}.py", pid, seq));
            if fs::write(&path, &code).is_err() {
                return Ok(Some("python"));
            }
            let out = Command::new("python3")
                .args(["-I", "-c", "import ast, sys; ast.parse(open(sys.argv[1]).read())"])
                .arg(&path)
                .output();
            let _ = fs::remove_file(&path);
            match out {
                Ok(o) if o.status.success() => Ok(Some("python")),
                Ok(o) => Err(("Python".to_string(), compact_diag(&String::from_utf8_lossy(&o.stderr)))),
                Err(_) => Ok(Some("python")),
            }
        }
        "rust" => {
            let path = tmp_dir.join(format!("microagent_verify_{}_{}.rs", pid, seq));
            let rmeta = tmp_dir.join(format!("microagent_verify_{}_{}.rmeta", pid, seq));
            let wrapped = format!("#![allow(dead_code, unused_variables, unused_imports)]\n{}\n", code);
            if fs::write(&path, &wrapped).is_err() {
                return Ok(Some("rust"));
            }
            let out = Command::new("rustc")
                .args(["--edition=2021", "--crate-type", "lib", "--emit=metadata", "-o"])
                .arg(&rmeta)
                .arg(&path)
                .output();
            let _ = fs::remove_file(&path);
            let _ = fs::remove_file(&rmeta);
            match out {
                Ok(o) if o.status.success() => Ok(Some("rust")),
                Ok(o) => Err(("Rust".to_string(), compact_diag(&String::from_utf8_lossy(&o.stderr)))),
                Err(_) => Ok(Some("rust")),
            }
        }
        "cpp" => {
            let path = tmp_dir.join(format!("microagent_verify_{}_{}.cpp", pid, seq));
            let prefix = if code.contains("#include") {
                ""
            } else {
                "#include <vector>\n#include <string>\n#include <unordered_map>\n#include <unordered_set>\n#include <algorithm>\n#include <cmath>\n#include <stack>\n#include <stdexcept>\n#include <cstdint>\n#include <iostream>\n"
            };
            let wrapped = format!("{}{}\n", prefix, code);
            if fs::write(&path, &wrapped).is_err() {
                return Ok(Some("cpp"));
            }
            let out = Command::new("g++")
                .args(["-std=c++17", "-fsyntax-only"])
                .arg(&path)
                .output();
            let _ = fs::remove_file(&path);
            match out {
                Ok(o) if o.status.success() => Ok(Some("cpp")),
                Ok(o) => Err(("C++17".to_string(), compact_diag(&String::from_utf8_lossy(&o.stderr)))),
                Err(_) => Ok(Some("cpp")),
            }
        }
        _ => Ok(None),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_code_verifier_python_rust_cpp() {
        assert_eq!(verify_answer_code("Plain text answer.").unwrap(), None);
        assert_eq!(
            verify_answer_code("```python\ndef add(a, b):\n    return a + b\n```").unwrap(),
            Some("python")
        );
        assert!(verify_answer_code("```python\ndef broken(a, b)\n    return a +\n```").is_err());
        assert_eq!(
            verify_answer_code("```rust\nfn add(a: i32, b: i32) -> i32 { a + b }\n```").unwrap(),
            Some("rust")
        );
        assert!(verify_answer_code("```rust\nfn bad(a: i32) -> i32 { a + \"oops\" }\n```").is_err());
        assert_eq!(
            verify_answer_code("```cpp\nint add(int a, int b) { return a + b; }\n```").unwrap(),
            Some("cpp")
        );
        assert!(verify_answer_code("```cpp\nint bad(int a) { return a + ; }\n```").is_err());
    }
}

