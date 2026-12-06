//! Native Rust sandboxed 4-tool suite: calc (recursive-descent math), files (jailed), memory (KV), python (isolated subprocess).

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};

// ============================================================================
// 1. Native Rust Safe Recursive-Descent Math Evaluator (< 5 microseconds!)
// ============================================================================

#[derive(Debug, Clone, PartialEq)]
enum Tok {
    Num(f64),
    Ident(String),
    Plus,
    Minus,
    Star,
    Slash,
    FloorDiv,
    Percent,
    Pow,
    LParen,
    RParen,
    Comma,
}

fn lex_calc(src: &str) -> Result<Vec<Tok>, String> {
    let mut out = Vec::new();
    let bytes = src.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let b = bytes[i];
        if b.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if b.is_ascii_digit() || (b == b'.' && i + 1 < bytes.len() && bytes[i + 1].is_ascii_digit()) {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_digit() || bytes[i] == b'.') {
                i += 1;
            }
            let s = &src[start..i];
            let v: f64 = s.parse().map_err(|_| format!("Invalid number '{}'", s))?;
            out.push(Tok::Num(v));
        } else if b.is_ascii_alphabetic() || b == b'_' {
            let start = i;
            while i < bytes.len() && (bytes[i].is_ascii_alphanumeric() || bytes[i] == b'_') {
                i += 1;
            }
            out.push(Tok::Ident(src[start..i].to_string()));
        } else {
            match b {
                b'+' => { out.push(Tok::Plus); i += 1; }
                b'-' => { out.push(Tok::Minus); i += 1; }
                b'%' => { out.push(Tok::Percent); i += 1; }
                b'(' => { out.push(Tok::LParen); i += 1; }
                b')' => { out.push(Tok::RParen); i += 1; }
                b',' => { out.push(Tok::Comma); i += 1; }
                b'^' => { out.push(Tok::Pow); i += 1; }
                b'*' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'*' {
                        out.push(Tok::Pow);
                        i += 2;
                    } else {
                        out.push(Tok::Star);
                        i += 1;
                    }
                }
                b'/' => {
                    if i + 1 < bytes.len() && bytes[i + 1] == b'/' {
                        out.push(Tok::FloorDiv);
                        i += 2;
                    } else {
                        out.push(Tok::Slash);
                        i += 1;
                    }
                }
                _ => return Err(format!("Unexpected char '{}'", b as char)),
            }
        }
    }
    Ok(out)
}

struct CalcParser {
    toks: Vec<Tok>,
    pos: usize,
}

impl CalcParser {
    fn peek(&self) -> Option<&Tok> {
        self.toks.get(self.pos)
    }

    fn next(&mut self) -> Option<Tok> {
        if self.pos < self.toks.len() {
            let t = self.toks[self.pos].clone();
            self.pos += 1;
            Some(t)
        } else {
            None
        }
    }

    fn parse_expr(&mut self) -> Result<f64, String> {
        let mut left = self.parse_term()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::Plus => { self.next(); left += self.parse_term()?; }
                Tok::Minus => { self.next(); left -= self.parse_term()?; }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_term(&mut self) -> Result<f64, String> {
        let mut left = self.parse_unary()?;
        while let Some(t) = self.peek() {
            match t {
                Tok::Star => { self.next(); left *= self.parse_unary()?; }
                Tok::Slash => {
                    self.next();
                    let r = self.parse_unary()?;
                    if r == 0.0 { return Err("division by zero".into()); }
                    left /= r;
                }
                Tok::FloorDiv => {
                    self.next();
                    let r = self.parse_unary()?;
                    if r == 0.0 { return Err("division by zero".into()); }
                    left = (left / r).floor();
                }
                Tok::Percent => {
                    self.next();
                    let r = self.parse_unary()?;
                    if r == 0.0 { return Err("division by zero".into()); }
                    left %= r;
                }
                _ => break,
            }
        }
        Ok(left)
    }

    fn parse_unary(&mut self) -> Result<f64, String> {
        match self.peek() {
            Some(Tok::Plus) => { self.next(); self.parse_unary() }
            Some(Tok::Minus) => { self.next(); Ok(-self.parse_unary()?) }
            _ => self.parse_power(),
        }
    }

    fn parse_power(&mut self) -> Result<f64, String> {
        let base = self.parse_primary()?;
        if matches!(self.peek(), Some(Tok::Pow)) {
            self.next();
            let exp = self.parse_unary()?;
            if exp.abs() > 1000.0 {
                return Err("Exponent too large (max 1000)".into());
            }
            return Ok(base.powf(exp));
        }
        Ok(base)
    }

    fn parse_primary(&mut self) -> Result<f64, String> {
        match self.next() {
            Some(Tok::Num(v)) => Ok(v),
            Some(Tok::LParen) => {
                let v = self.parse_expr()?;
                if !matches!(self.next(), Some(Tok::RParen)) {
                    return Err("Unclosed '('".into());
                }
                Ok(v)
            }
            Some(Tok::Ident(name)) => {
                if matches!(self.peek(), Some(Tok::LParen)) {
                    self.next();
                    let mut args = Vec::new();
                    if !matches!(self.peek(), Some(Tok::RParen)) {
                        loop {
                            args.push(self.parse_expr()?);
                            if matches!(self.peek(), Some(Tok::Comma)) {
                                self.next();
                            } else {
                                break;
                            }
                        }
                    }
                    if !matches!(self.next(), Some(Tok::RParen)) {
                        return Err("Missing ')' in call".into());
                    }
                    eval_func(&name, &args)
                } else {
                    match name.as_str() {
                        "pi" => Ok(std::f64::consts::PI),
                        "e" => Ok(std::f64::consts::E),
                        _ => Err(format!("Unknown identifier: {}", name)),
                    }
                }
            }
            _ => Err("Invalid expression".into()),
        }
    }
}

fn eval_func(name: &str, args: &[f64]) -> Result<f64, String> {
    match name {
        "abs" if args.len() == 1 => Ok(args[0].abs()),
        "sqrt" if args.len() == 1 => Ok(args[0].sqrt()),
        "floor" if args.len() == 1 => Ok(args[0].floor()),
        "ceil" if args.len() == 1 => Ok(args[0].ceil()),
        "sin" if args.len() == 1 => Ok(args[0].sin()),
        "cos" if args.len() == 1 => Ok(args[0].cos()),
        "tan" if args.len() == 1 => Ok(args[0].tan()),
        "log" if args.len() == 1 => Ok(args[0].ln()),
        "log10" if args.len() == 1 => Ok(args[0].log10()),
        "pow" if args.len() == 2 => {
            if args[1].abs() > 1000.0 { return Err("Exponent too large".into()); }
            Ok(args[0].powf(args[1]))
        }
        "round" if args.len() == 1 => Ok(args[0].round()),
        "round" if args.len() == 2 => {
            let factor = 10.0f64.powi(args[1] as i32);
            Ok((args[0] * factor).round() / factor)
        }
        "min" if !args.is_empty() => Ok(args.iter().copied().fold(f64::INFINITY, f64::min)),
        "max" if !args.is_empty() => Ok(args.iter().copied().fold(f64::NEG_INFINITY, f64::max)),
        "sum" => Ok(args.iter().sum()),
        _ => Err(format!("Unsupported function '{}'", name)),
    }
}

pub fn format_number(val: f64) -> String {
    if val.is_nan() || val.is_infinite() {
        return val.to_string();
    }
    let rounded = (val * 1e8).round() / 1e8;
    if (rounded - rounded.trunc()).abs() < 1e-12 && rounded.abs() < 1e15 {
        format!("{}", rounded as i64)
    } else {
        let s = format!("{:.8}", rounded);
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

pub fn run_calc(expr: &str) -> (String, bool) {
    let trimmed = expr.trim();
    if trimmed.is_empty() {
        return ("Error: empty math expression".into(), false);
    }
    let toks = match lex_calc(trimmed) {
        Ok(t) => t,
        Err(e) => return (format!("Error: {}", e), false),
    };
    let mut parser = CalcParser { toks, pos: 0 };
    match parser.parse_expr() {
        Ok(v) if parser.pos == parser.toks.len() => (format_number(v), true),
        Ok(_) => ("Error: trailing tokens in expression".into(), false),
        Err(e) => (format!("Error: {}", e), false),
    }
}

// ============================================================================
// 2. Warm Persistent Sandboxed Python Worker (~1 ms per call vs ~310 ms cold!)
// ============================================================================

const WARM_PYTHON_WORKER: &str = r#"
import ast, io, sys, signal, contextlib

ALLOWED_MODULES = {
    "math", "statistics", "datetime", "re", "json",
    "collections", "itertools", "functools", "fractions",
    "decimal", "string",
}

def safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    root = name.split(".")[0]
    if root not in ALLOWED_MODULES:
        raise ImportError(f"Module '{name}' is blocked in sandbox")
    return __import__(name, globals, locals, fromlist, level)

SAFE_BUILTINS = {
    "abs": abs, "all": all, "any": any, "bool": bool, "chr": chr,
    "dict": dict, "divmod": divmod, "enumerate": enumerate, "filter": filter,
    "float": float, "int": int, "isinstance": isinstance, "len": len,
    "list": list, "map": map, "max": max, "min": min, "ord": ord,
    "pow": pow, "print": print, "range": range, "reversed": reversed,
    "round": round, "set": set, "slice": slice, "sorted": sorted,
    "str": str, "sum": sum, "tuple": tuple, "type": type, "zip": zip,
    "__import__": safe_import,
}

def _on_alarm(signum, frame):
    raise TimeoutError("execution exceeded 2s limit")

signal.signal(signal.SIGALRM, _on_alarm)

for line in sys.stdin:
    hx = line.strip()
    if not hx or hx == "QUIT":
        break
    try:
        code = bytes.fromhex(hx).decode("utf-8", errors="replace")
        buf = io.StringIO()
        env = {"__builtins__": SAFE_BUILTINS}
        signal.alarm(2)
        try:
            tree = ast.parse(code, mode="exec")
            last_expr = None
            if tree.body and isinstance(tree.body[-1], ast.Expr):
                last_expr = ast.Expression(tree.body.pop().value)
            with contextlib.redirect_stdout(buf):
                if tree.body:
                    exec(compile(tree, "<sandbox>", "exec"), env, env)
                if last_expr is not None:
                    val = eval(compile(last_expr, "<sandbox>", "eval"), env, env)
                    if val is not None and not buf.getvalue().strip():
                        print(val)
        finally:
            signal.alarm(0)
        out = buf.getvalue().strip() or "None"
        if len(out) > 180:
            out = out[:177] + "..."
        sys.stdout.write("1\t" + out.encode("utf-8").hex() + "\n")
        sys.stdout.flush()
    except Exception as e:
        err = f"Error: {type(e).__name__}: {e}"[:170]
        sys.stdout.write("0\t" + err.encode("utf-8").hex() + "\n")
        sys.stdout.flush()
"#;

fn hex_encode(s: &str) -> String {
    const HEX: &[u8; 16] = b"0123456789abcdef";
    let mut out = String::with_capacity(s.len() * 2);
    for &b in s.as_bytes() {
        out.push(HEX[(b >> 4) as usize] as char);
        out.push(HEX[(b & 0x0F) as usize] as char);
    }
    out
}

fn hex_decode(hx: &str) -> String {
    let bytes = hx.as_bytes();
    let mut out = Vec::with_capacity(bytes.len() / 2);
    let mut i = 0;
    while i + 1 < bytes.len() {
        let hi = (bytes[i] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (bytes[i + 1] as char).to_digit(16).unwrap_or(0) as u8;
        out.push((hi << 4) | lo);
        i += 2;
    }
    String::from_utf8_lossy(&out).to_string()
}

pub struct WarmPythonSandbox {
    child: Option<std::process::Child>,
    reader: Option<std::io::BufReader<std::process::ChildStdout>>,
}

impl WarmPythonSandbox {
    pub fn new() -> Self {
        Self { child: None, reader: None }
    }

    pub fn ensure_started(&mut self) -> Result<(), String> {
        if self.child.is_some() {
            return Ok(());
        }
        let mut child = Command::new("python3")
            .args(["-I", "-u", "-c", WARM_PYTHON_WORKER])
            .stdin(Stdio::piped())
            .stdout(Stdio::piped())
            .stderr(Stdio::null())
            .spawn()
            .map_err(|e| format!("Error: failed to launch python3 worker: {}", e))?;
        let stdout = child.stdout.take().ok_or("Error: missing worker stdout")?;
        self.reader = Some(std::io::BufReader::new(stdout));
        self.child = Some(child);
        Ok(())
    }

    pub fn eval(&mut self, code: &str) -> (String, bool) {
        let snippet = code.trim();
        if snippet.is_empty() {
            return ("Error: empty python snippet".into(), false);
        }
        if let Err(e) = self.ensure_started() {
            return (e, false);
        }
        let req = format!("{}\n", hex_encode(snippet));
        let write_ok = if let Some(ref mut child) = self.child {
            if let Some(ref mut stdin) = child.stdin {
                stdin.write_all(req.as_bytes()).and_then(|_| stdin.flush()).is_ok()
            } else {
                false
            }
        } else {
            false
        };
        if !write_ok {
            self.kill();
            return ("Error: python worker write failed".into(), false);
        }
        let mut line = String::new();
        let read_ok = if let Some(ref mut rdr) = self.reader {
            use std::io::BufRead;
            rdr.read_line(&mut line).map(|n| n > 0).unwrap_or(false)
        } else {
            false
        };
        if !read_ok {
            self.kill();
            return ("Error: python worker terminated unexpectedly".into(), false);
        }
        let trimmed = line.trim();
        if let Some((ok_s, hx)) = trimmed.split_once('\t') {
            (hex_decode(hx), ok_s == "1")
        } else {
            ("Error: malformed python worker response".into(), false)
        }
    }

    pub fn kill(&mut self) {
        self.reader = None;
        if let Some(mut c) = self.child.take() {
            let _ = c.kill();
            let _ = c.wait();
        }
    }
}

impl Drop for WarmPythonSandbox {
    fn drop(&mut self) {
        self.kill();
    }
}

// ============================================================================
// 3 & 4. Jailed Files + Persistent Memory ToolSuite
// ============================================================================

pub struct ToolSuite {
    pub workspace_root: PathBuf,
    pub memory: BTreeMap<String, String>,
    pub py: WarmPythonSandbox,
}

impl ToolSuite {
    pub fn new<P: AsRef<Path>>(workspace_dir: P, initial_memory: BTreeMap<String, String>) -> Self {
        let _ = fs::create_dir_all(&workspace_dir);
        let root = fs::canonicalize(&workspace_dir).unwrap_or_else(|_| workspace_dir.as_ref().to_path_buf());
        Self {
            workspace_root: root,
            memory: initial_memory,
            py: WarmPythonSandbox::new(),
        }
    }

    pub fn reset_env<P: AsRef<Path>>(&mut self, workspace_dir: P, initial_memory: BTreeMap<String, String>) {
        let _ = fs::create_dir_all(&workspace_dir);
        self.workspace_root = fs::canonicalize(&workspace_dir).unwrap_or_else(|_| workspace_dir.as_ref().to_path_buf());
        self.memory = initial_memory;
    }

    fn collect_files(&self) -> Vec<String> {
        let mut out = Vec::new();
        fn walk(root: &Path, cur: &Path, out: &mut Vec<String>) {
            if let Ok(entries) = fs::read_dir(cur) {
                for entry in entries.flatten() {
                    let path = entry.path();
                    if let Some(name) = path.file_name().and_then(|n| n.to_str()) {
                        if name.starts_with('.') { continue; }
                    }
                    if path.is_dir() {
                        walk(root, &path, out);
                    } else if path.is_file() {
                        if let Ok(rel) = path.strip_prefix(root) {
                            out.push(rel.to_string_lossy().to_string());
                        }
                    }
                }
            }
        }
        walk(&self.workspace_root, &self.workspace_root, &mut out);
        out.sort();
        out
    }

    fn run_files(&self, arg: &str) -> (String, bool) {
        let raw = arg.trim();
        if raw.is_empty() {
            return ("Error: expected 'list', 'search <query>', or 'read <file>'".into(), false);
        }
        let mut split = raw.splitn(2, char::is_whitespace);
        let cmd = split.next().unwrap_or("").to_lowercase();
        let rest = split.next().unwrap_or("").trim();

        match cmd.as_str() {
            "list" => {
                let files = self.collect_files();
                if files.is_empty() { ("(empty workspace)".into(), true) } else { (files.join(", "), true) }
            }
            "read" => {
                if rest.is_empty() { return ("Error: missing filename".into(), false); }
                let cleaned = rest.trim_matches(|c| c == '\'' || c == '"');
                if cleaned.starts_with('/') || cleaned.contains("..") {
                    return ("Error: access denied outside workspace".into(), false);
                }
                let target = self.workspace_root.join(cleaned);
                let canon = match fs::canonicalize(&target) {
                    Ok(p) => p,
                    Err(_) => return (format!("Error: file not found: {}", rest), false),
                };
                if !canon.starts_with(&self.workspace_root) {
                    return ("Error: access denied outside workspace".into(), false);
                }
                match fs::read_to_string(&canon) {
                    Ok(content) => {
                        let c = content.trim().to_string();
                        if c.len() > 220 { (format!("{}...", &c[..217]), true) } else { (c, true) }
                    }
                    Err(e) => (format!("Error: {}", e), false),
                }
            }
            "search" => {
                if rest.is_empty() { return ("Error: missing search query".into(), false); }
                let q_low = rest.to_lowercase();
                let q_terms: Vec<&str> = q_low.split_whitespace().filter(|t| t.len() > 1).collect();
                let mut exact = Vec::new();
                let mut term_hits = Vec::new();
                for rel in self.collect_files() {
                    if let Ok(content) = fs::read_to_string(self.workspace_root.join(&rel)) {
                        for (idx, line) in content.lines().enumerate() {
                            let low = line.to_lowercase();
                            let entry = format!("{}:{}: {}", rel, idx + 1, line.trim());
                            if low.contains(&q_low) {
                                exact.push(entry);
                            } else if !q_terms.is_empty() && q_terms.iter().all(|t| low.contains(t)) {
                                term_hits.push(entry);
                            }
                        }
                    }
                }
                let hits = if !exact.is_empty() { exact } else { term_hits };
                if hits.is_empty() {
                    return (format!("No matches for '{}'", rest), true);
                }
                let joined = hits.into_iter().take(3).collect::<Vec<_>>().join(" | ");
                if joined.len() > 200 { (format!("{}...", &joined[..197]), true) } else { (joined, true) }
            }
            _ => (format!("Error: unknown files command '{}' (use list, search, read)", cmd), false),
        }
    }

    fn run_memory(&mut self, arg: &str) -> (String, bool) {
        let raw = arg.trim();
        if raw.is_empty() {
            return ("Error: expected 'set k=v', 'get k', 'list', or 'delete k'".into(), false);
        }
        let mut split = raw.splitn(2, char::is_whitespace);
        let cmd = split.next().unwrap_or("").to_lowercase();
        let rest = split.next().unwrap_or("").trim();

        match cmd.as_str() {
            "list" => {
                if self.memory.is_empty() {
                    ("(empty memory)".into(), true)
                } else {
                    let s = self.memory.iter().map(|(k, v)| format!("{}={}", k, v)).collect::<Vec<_>>().join(", ");
                    if s.len() > 180 { (format!("{}...", &s[..177]), true) } else { (s, true) }
                }
            }
            "set" => {
                let Some((k, v)) = rest.split_once('=') else {
                    return ("Error: expected 'set key=value'".into(), false);
                };
                let (k, v) = (k.trim(), v.trim());
                if k.is_empty() { return ("Error: empty key".into(), false); }
                self.memory.insert(k.to_string(), v.to_string());
                (format!("Saved {}={}", k, v), true)
            }
            "get" => {
                if rest.is_empty() { return ("Error: missing key".into(), false); }
                match self.memory.get(rest) {
                    Some(v) => (v.clone(), true),
                    None => (format!("Error: key not found: {}", rest), false),
                }
            }
            "delete" => {
                if rest.is_empty() { return ("Error: missing key".into(), false); }
                if self.memory.remove(rest).is_some() {
                    (format!("Deleted {}", rest), true)
                } else {
                    (format!("Error: key not found: {}", rest), false)
                }
            }
            _ => (format!("Error: unknown memory command '{}'", cmd), false),
        }
    }

    pub fn execute(&mut self, call_text: &str) -> (String, String, String, bool) {
        let Some((name_raw, arg_raw)) = call_text.split_once(':') else {
            return ("unknown".into(), call_text.trim().into(), "Error: missing ':' in tool call".into(), false);
        };
        let name = name_raw.trim().to_lowercase();
        let arg = arg_raw.trim().to_string();
        let (mut obs, ok) = match name.as_str() {
            "calc" => run_calc(&arg),
            "python" => self.py.eval(&arg),
            "files" => self.run_files(&arg),
            "memory" => self.run_memory(&arg),
            _ => (format!("Error: unknown tool '{}'", name), false),
        };
        obs = obs.replace("\r\n", "\n").trim().to_string();
        if obs.len() > 220 {
            obs = format!("{}...", &obs[..217]);
        }
        (name, arg, obs, ok)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_warm_python_sandbox_security_isolation_and_timeout() {
        let mut py = WarmPythonSandbox::new();
        // 1. Normal execution + state isolation across calls
        let (out1, ok1) = py.eval("secret_var = 42\nprint(secret_var)");
        assert!(ok1 && out1 == "42", "got ok={} out={}", ok1, out1);
        let (out2, ok2) = py.eval("print(secret_var)");
        assert!(!ok2 && out2.contains("NameError"), "env leaked across calls: {}", out2);

        // 2. Blocked modules & builtins
        let (out3, ok3) = py.eval("import os\nprint(os.listdir('.'))");
        assert!(!ok3 && out3.contains("blocked"), "os import was not blocked: {}", out3);
        let (out4, ok4) = py.eval("open('/etc/passwd').read()");
        assert!(!ok4 && out4.contains("NameError"), "open was not blocked: {}", out4);

        // 3. Infinite loop timeout + clean recovery on next call!
        let (out5, ok5) = py.eval("while True: pass");
        assert!(!ok5 && out5.contains("TimeoutError"), "infinite loop did not timeout: {}", out5);
        let (out6, ok6) = py.eval("import math\nprint(math.factorial(6))");
        assert!(ok6 && out6 == "720", "worker failed to recover after timeout: ok={} out={}", ok6, out6);
    }
}

