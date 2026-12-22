//! microagent: Zero-dependency AVX2/FMA Rust CLI & benchmark engine for MicroAgentLM.
#![allow(dead_code)]

mod fsm;
mod model;
mod runtime;
mod server;
mod simd;
mod tokenizer;
mod tools;

use std::collections::BTreeMap;
use std::env;
use std::fs;
use std::io::{self, BufRead, Write};
use std::time::Instant;

use model::{KVCache, MicroAgentModel, Scratch};
use runtime::AgentRuntime;
use tools::ToolSuite;

fn get_arg(args: &[String], flag: &str, default: &str) -> String {
    for i in 0..args.len() {
        if args[i] == flag && i + 1 < args.len() {
            return args[i + 1].clone();
        }
    }
    default.to_string()
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

fn read_rss_mb() -> f64 {
    if let Ok(status) = fs::read_to_string("/proc/self/status") {
        for line in status.lines() {
            if let Some(rest) = line.strip_prefix("VmHWM:") {
                let kb: f64 = rest.trim().split_whitespace().next().unwrap_or("0").parse().unwrap_or(0.0);
                return kb / 1024.0;
            }
        }
    }
    0.0
}

fn cmd_chat(args: &[String]) {
    let t_boot = Instant::now();
    let model_path = get_arg(args, "--model", "checkpoints/micro_agent_i8.magent");
    let workspace = get_arg(args, "--workspace", "workspace_sample");
    let unconstrained = has_flag(args, "--unconstrained");
    let verify = has_flag(args, "--verify");

    let (model, tok) = MicroAgentModel::load(&model_path).expect("Failed to load .magent model");
    let quant_str = if model.cfg.quant_mode == 1 { "INT8" } else { "INT4-Q4_0" };
    let n_eff = model.cfg.n_effective_layers();
    let d_model = model.cfg.d_model;
    let max_ctx = model.cfg.max_seq_len;
    let size_mb = fs::metadata(&model_path).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
    let mut rt = AgentRuntime::new(model, tok, 4, !unconstrained);
    let mut tools = ToolSuite::new(&workspace, BTreeMap::new());
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1000.0;

    println!(
        "=== MicroAgent-RS ({}, {:.2} MB, d={} {}L, ctx={} FP16-KV{} | boot {:.1} ms | RSS {:.1} MB) ===",
        quant_str, size_mb, d_model, n_eff, max_ctx, if verify { " --verify" } else { "" }, boot_ms, read_rss_mb()
    );
    println!("Workspace: {} | Tools: calc, python, files, memory", tools.workspace_root.display());
    println!("Type 'quit' or 'reset'.\n");

    let stdin = io::stdin();
    let mut line = String::new();
    loop {
        print!("You> ");
        let _ = io::stdout().flush();
        line.clear();
        if stdin.lock().read_line(&mut line).unwrap_or(0) == 0 {
            break;
        }
        let prompt = line.trim();
        if prompt.is_empty() { continue; }
        if prompt.eq_ignore_ascii_case("quit") || prompt.eq_ignore_ascii_case("exit") { break; }
        if prompt.eq_ignore_ascii_case("reset") {
            tools.memory.clear();
            rt.reset_session();
            println!("Conversation & memory cleared.\n");
            continue;
        }

        let (res, verify_tag) = if verify {
            let (r, status) = rt.run_verified(prompt, &mut tools, true);
            println!("Agent>  {}", r.answer);
            (r, Some(status))
        } else {
            let r = rt.run_chat_turn(
                prompt,
                &mut tools,
                Some(|kind: &str, text: &str| {
                    let lbl = match kind {
                        "think" => "  [think]",
                        "call" => "  [call] ",
                        "obs" => "  [obs]  ",
                        "ans" => "Agent>  ",
                        _ => kind,
                    };
                    println!("{} {}", lbl, text);
                }),
            );
            (r, None)
        };
        let v_str = verify_tag.map(|s| format!(" | verify={}", s)).unwrap_or_default();
        println!(
            "  [stats] {} tok ({} fast-fwd) | model {:.1} ms ({:.0} tok/s) | total {:.1} ms | tools={} | ctx={}/{}{}\n",
            res.tokens_generated, res.forced_tokens, res.model_ms, res.decode_tok_per_sec, res.total_ms, res.tool_calls_made, rt.context_used(), max_ctx, v_str
        );
    }
}

fn cmd_run(args: &[String]) {
    let t_boot = Instant::now();
    let model_path = get_arg(args, "--model", "checkpoints/micro_agent_i8.magent");
    let workspace = get_arg(args, "--workspace", "workspace_sample");
    let prompt = get_arg(args, "--prompt", "What is 37 times 48?");
    let unconstrained = has_flag(args, "--unconstrained");
    let verify = has_flag(args, "--verify");

    let (model, tok) = MicroAgentModel::load(&model_path).expect("Failed to load .magent model");
    let mut rt = AgentRuntime::new(model, tok, 4, !unconstrained);
    let mut tools = ToolSuite::new(&workspace, BTreeMap::new());
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1000.0;

    let (res, v_status) = if verify {
        let (r, st) = rt.run_verified(&prompt, &mut tools, false);
        (r, Some(st))
    } else {
        (rt.run(&prompt, &mut tools, None::<fn(&str, &str)>), None)
    };
    println!("BOOT_MS={:.2}", boot_ms);
    println!("MODEL_MS={:.2}", res.model_ms);
    println!("TOTAL_MS={:.2}", res.total_ms);
    println!("TOKENS={}", res.tokens_generated);
    println!("DECODE_TPS={:.1}", res.decode_tok_per_sec);
    println!("RSS_MB={:.2}", read_rss_mb());
    if let Some(st) = v_status {
        println!("VERIFIED={}", st);
    }
    println!("TRACE={}", res.raw_trace);
    println!("ANSWER={}", res.answer);
}

fn cmd_parity(args: &[String]) {
    let model_path = get_arg(args, "--model", "checkpoints/micro_agent_i8.magent");
    let text = get_arg(args, "--text", "<|bos|><|sys|>Tools: calc, python, files, memory.<|user|>What is 37 times 48?");
    let (model, tok) = MicroAgentModel::load(&model_path).expect("Failed to load .magent model");
    let ids = tok.encode(&text, true);
    let mut cache = KVCache::new(&model.cfg);
    let mut sc = Scratch::new(&model.cfg);
    for (i, &tid) in ids.iter().enumerate() {
        model.forward_token(tid, &mut cache, &mut sc, i + 1 == ids.len());
    }
    let id_str: Vec<String> = ids.iter().map(|i| i.to_string()).collect();
    println!("IDS={}", id_str.join(","));
    let logit_str: Vec<String> = sc.logits.iter().map(|v| format!("{:.6}", v)).collect();
    println!("LOGITS={}", logit_str.join(","));
}

fn cmd_bench_speed(args: &[String]) {
    let t_boot = Instant::now();
    let model_path = get_arg(args, "--model", "checkpoints/micro_agent_i8.magent");
    let steps: usize = get_arg(args, "--steps", "256").parse().unwrap_or(256);
    let prefill_target: usize = get_arg(args, "--prefill", "0").parse().unwrap_or(0);
    let (model, tok) = MicroAgentModel::load(&model_path).expect("Failed to load .magent model");
    let boot_ms = t_boot.elapsed().as_secs_f64() * 1000.0;

    let mut cache = KVCache::new(&model.cfg);
    let mut sc = Scratch::new(&model.cfg);
    let mut prompt_ids = tok.encode("<|bos|><|sys|>Tools: calc, python, files, memory.<|user|>What is 37 times 48?", true);
    if prefill_target > prompt_ids.len() {
        let cap = prefill_target.min(model.cfg.max_seq_len.saturating_sub(steps + 2));
        let pad_src = prompt_ids.clone();
        while prompt_ids.len() < cap {
            for &id in &pad_src {
                if prompt_ids.len() >= cap { break; }
                if id >= model.cfg.special_token_cutoff {
                    prompt_ids.push(id);
                }
            }
        }
    }

    // Warmup / prefill
    for (i, &tid) in prompt_ids.iter().enumerate() {
        model.forward_token(tid, &mut cache, &mut sc, i + 1 == prompt_ids.len());
    }

    let n_decode = steps.min(model.cfg.max_seq_len - cache.seq_len - 1);
    let t0 = Instant::now();
    let mut cur = 42usize;
    for _ in 0..n_decode {
        model.forward_token(cur, &mut cache, &mut sc, true);
        let mut best_i = 0;
        let mut best_v = f32::NEG_INFINITY;
        for (i, &v) in sc.logits.iter().enumerate() {
            if v > best_v { best_v = v; best_i = i; }
        }
        cur = best_i;
    }
    let dt_s = t0.elapsed().as_secs_f64();
    let tps = (n_decode as f64) / dt_s;
    let size_mb = fs::metadata(&model_path).map(|m| m.len() as f64 / (1024.0 * 1024.0)).unwrap_or(0.0);
    println!(
        "model={} | size={:.3} MB | ctx={} (prefill={}) | boot={:.2} ms | decode={} tok in {:.1} ms ({:.1} tok/s, {:.3} ms/tok) | RSS={:.2} MB",
        model_path, size_mb, model.cfg.max_seq_len, prompt_ids.len(), boot_ms, n_decode, dt_s * 1000.0, tps, (dt_s * 1000.0) / (n_decode as f64), read_rss_mb()
    );
}

/// Persistent worker mode for Python eval harness: reads JSON-free tab-separated commands on stdin
/// so we benchmark the EXACT SAME 82 held-out tasks with zero subprocess startup overhead!
fn cmd_worker(args: &[String]) {
    let model_path = get_arg(args, "--model", "checkpoints/micro_agent_i8.magent");
    let unconstrained = has_flag(args, "--unconstrained");
    let (model, tok) = MicroAgentModel::load(&model_path).expect("Failed to load .magent model");
    let mut rt = AgentRuntime::new(model, tok, 4, !unconstrained);

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut tools = ToolSuite::new(".", BTreeMap::new());
    let _ = tools.py.ensure_started();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        if line.trim() == "QUIT" { break; }
        // Protocol: workspace_dir \t k1=v1;k2=v2 \t prompt
        let parts: Vec<&str> = line.splitn(3, '\t').collect();
        if parts.len() < 3 { continue; }
        let ws = parts[0];
        let mut init_mem = BTreeMap::new();
        if !parts[1].is_empty() {
            for kv in parts[1].split(";;") {
                if let Some((k, v)) = kv.split_once('=') {
                    init_mem.insert(k.to_string(), v.to_string());
                }
            }
        }
        let prompt = parts[2];
        tools.reset_env(ws, init_mem);
        let res = rt.run(prompt, &mut tools, None::<fn(&str, &str)>);

        let called: Vec<String> = res.steps.iter().filter_map(|s| s.tool_name.clone()).collect();
        let mem_str: Vec<String> = tools.memory.iter().map(|(k, v)| format!("{}={}", k, v)).collect();
        let ans_clean = res.answer.replace(['\t', '\n', '\r'], " ");
        let trace_clean = res.raw_trace.replace(['\t', '\n', '\r'], " ");

        // Output: valid_syntax \t tokens \t forced \t model_ms \t total_ms \t called_csv \t mem_kv \t answer \t trace
        let _ = writeln!(
            stdout,
            "{}\t{}\t{}\t{:.3}\t{:.3}\t{}\t{}\t{}\t{}",
            if res.valid_syntax { 1 } else { 0 },
            res.tokens_generated,
            res.forced_tokens,
            res.model_ms,
            res.total_ms,
            called.join(","),
            mem_str.join(";;"),
            ans_clean,
            trace_clean
        );
        let _ = stdout.flush();
    }
}

fn escape_field(s: &str) -> String {
    s.replace('\\', "\\\\")
        .replace('\t', "\\t")
        .replace('\n', "\\n")
        .replace('\r', "")
}

/// High-speed RLVR self-play worker: supports per-request temperature, top_k, and seed
/// with lossless newline escaping so Python/Rust/C++ code and full tool traces survive intact!
fn cmd_sample_worker(args: &[String]) {
    let model_path = get_arg(args, "--model", "checkpoints/v5_en/micro_agent_v5_en_i8.magent");
    let unconstrained = has_flag(args, "--unconstrained");
    let (model, tok) = MicroAgentModel::load(&model_path).expect("Failed to load .magent model");
    let mut rt = AgentRuntime::new(model, tok, 4, !unconstrained);

    let stdin = io::stdin();
    let mut stdout = io::stdout();
    let mut tools = ToolSuite::new(".", BTreeMap::new());
    let _ = tools.py.ensure_started();

    for line_res in stdin.lock().lines() {
        let line = match line_res {
            Ok(l) => l,
            Err(_) => break,
        };
        let trimmed = line.trim();
        if trimmed == "QUIT" { break; }
        if trimmed == "RESET" {
            rt.reset_session();
            let _ = writeln!(stdout, "OK");
            let _ = stdout.flush();
            continue;
        }
        // Backward-compatible protocols:
        //   6-field:  workspace \t init_mem \t temp \t top_k \t seed \t prompt
        //   9-field:  workspace \t init_mem \t temp \t top_k \t min_p \t rep_pen \t seed \t keep_hist \t prompt
        //   10-field: workspace \t init_mem \t temp \t top_k \t min_p \t rep_pen \t seed \t keep_hist \t prompt \t forced_prefix
        let raw_parts: Vec<&str> = line.splitn(10, '\t').collect();
        let (ws, mem_field, temp, top_k, min_p, rep_pen, seed, keep_hist, prompt_raw, prefix_raw) = if raw_parts.len() == 10 {
            let t: f32 = raw_parts[2].parse().unwrap_or(0.0);
            let k: usize = raw_parts[3].parse().unwrap_or(24);
            let mp: f32 = raw_parts[4].parse().unwrap_or(if t > 1e-6 { 0.08 } else { 0.0 });
            let rp: f32 = raw_parts[5].parse().unwrap_or(1.0);
            let sd: u64 = raw_parts[6].parse().unwrap_or(0);
            let kh: bool = raw_parts[7].trim() == "1";
            (raw_parts[0], raw_parts[1], t, k, mp, rp, sd, kh, raw_parts[8], raw_parts[9])
        } else if raw_parts.len() == 9 {
            let t: f32 = raw_parts[2].parse().unwrap_or(0.0);
            let k: usize = raw_parts[3].parse().unwrap_or(24);
            let mp: f32 = raw_parts[4].parse().unwrap_or(if t > 1e-6 { 0.08 } else { 0.0 });
            let rp: f32 = raw_parts[5].parse().unwrap_or(1.0);
            let sd: u64 = raw_parts[6].parse().unwrap_or(0);
            let kh: bool = raw_parts[7].trim() == "1";
            (raw_parts[0], raw_parts[1], t, k, mp, rp, sd, kh, raw_parts[8], "")
        } else {
            let parts: Vec<&str> = line.splitn(6, '\t').collect();
            if parts.len() < 6 { continue; }
            let t: f32 = parts[2].parse().unwrap_or(0.0);
            let k: usize = parts[3].parse().unwrap_or(24);
            let sd: u64 = parts[4].parse().unwrap_or(0);
            let mp = if t > 1e-6 { 0.08 } else { 0.0 };
            (parts[0], parts[1], t, k, mp, 1.0f32, sd, false, parts[5], "")
        };

        let mut init_mem = BTreeMap::new();
        if !mem_field.is_empty() {
            for kv in mem_field.split(";;") {
                if let Some((k, v)) = kv.split_once('=') {
                    init_mem.insert(k.to_string(), v.to_string());
                }
            }
        }
        let prompt = prompt_raw.replace("\\n", "\n");
        let forced_prefix = prefix_raw.replace("\\t", "\t").replace("\\n", "\n");

        if !keep_hist {
            tools.reset_env(ws, init_mem);
        }
        let res = rt.run_sampled_prefix(&prompt, &mut tools, temp, top_k, min_p, rep_pen, seed, keep_hist, &forced_prefix, None::<fn(&str, &str)>);

        let called: Vec<String> = res.steps.iter().filter_map(|s| s.tool_name.clone()).collect();
        let mem_str: Vec<String> = tools.memory.iter().map(|(k, v)| format!("{}={}", k, v)).collect();

        // Output: valid_syntax \t tokens \t model_ms \t called_csv \t mem_kv \t escaped_answer \t escaped_trace
        let _ = writeln!(
            stdout,
            "{}\t{}\t{:.3}\t{}\t{}\t{}\t{}",
            if res.valid_syntax { 1 } else { 0 },
            res.tokens_generated,
            res.model_ms,
            called.join(","),
            mem_str.join(";;"),
            escape_field(&res.answer),
            escape_field(&res.raw_trace)
        );
        let _ = stdout.flush();
    }
}

fn main() {
    let args: Vec<String> = env::args().collect();
    let sub = args.get(1).map(|s| s.as_str()).unwrap_or("chat");
    match sub {
        "chat" => cmd_chat(&args[2..]),
        "run" => cmd_run(&args[2..]),
        "parity" => cmd_parity(&args[2..]),
        "bench-speed" => cmd_bench_speed(&args[2..]),
        "worker" => cmd_worker(&args[2..]),
        "sample-worker" => cmd_sample_worker(&args[2..]),
        "serve" => server::cmd_serve(&args[2..]),
        _ => {
            eprintln!("Usage: microagent <chat|run|parity|bench-speed|worker|sample-worker|serve> [--model PATH] [--workspace DIR]");
            std::process::exit(1);
        }
    }
}
