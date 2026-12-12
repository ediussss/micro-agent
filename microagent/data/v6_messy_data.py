"""Messy phone-style chat dataset for MicroAgent v6-Pro Ultra (v6.1 "quick fix").

Fixes the real-world failures seen in the Android app:
  * "rust script" / "c++ script plss" / "do something in rust" -> Python RLE / Argon2 lecture / greeting
  * language switches ("no un c++", "or in rust", "now rust") ignored
  * "hi" in the middle of a conversation -> malware refusal / code
  * password-generator request -> nonsense `os.path` code
  * the 3 hard-coded Python-only "vague build" answers (RLE bias) -> now language- and task-diverse

ZERO overlap with every held-out eval prompt (190 gate + Real-World-59 + Messy-eval) and every eval fn name.
All Python snippets are ast-parsed and all Rust/C++ snippets are real-compiled by `--validate`.
"""

import json
import os
import random
import re
import subprocess
import tempfile
from collections import Counter
from typing import Dict, List, Tuple

import torch

from ..tokenizer import ByteBPETokenizer
from .agent_gen import encode_sft_trajectory
from .v6_pro_data import (
    _format_v6_traj,
    _make_cpp_micro_plan,
    _make_python_micro_plan,
    _make_rust_micro_plan,
)
from .v6_ultra_data import (
    _EXTRA_GREET_PROMPTS,
    _EXTRA_VAGUE_BUILD_PROMPTS,
    _format_multi_turn,
    _load_ultra_blocklist,
)

GREET_ANS = (
    "Hi! I'm MicroAgent v6-Pro, a fast local AI assistant for Python, Rust, C++17 coding, "
    "defensive security, math, and local tools. What would you like to build or solve?"
)
THANKS_ANS = "You're welcome! Let me know anytime if you want to write code, solve math, or test another idea."

# ---------------------------------------------------------------------------
# Task library: key -> {"desc": [phrases], "py": code, "rs": code, "cpp": code}
# (unusual function names on purpose: never collide with eval fn names)
# ---------------------------------------------------------------------------
TASKS: Dict[str, Dict[str, object]] = {
    "passgen": {
        "desc": ["a password generator", "a random password generator", "a simple password maker"],
        "py": '''import random
import string

# Ask the user how long the password should be
length = int(input("Password length: "))

# All characters we can use: letters, numbers and symbols
chars = string.ascii_letters + string.digits + string.punctuation

# Pick random characters one by one
password = "".join(random.choice(chars) for _ in range(length))
print("Your password:", password)''',
        "rs": '''use std::io::{self, Write};
use std::time::{SystemTime, UNIX_EPOCH};

fn main() {
    print!("Password length: ");
    io::stdout().flush().unwrap();
    let mut line = String::new();
    io::stdin().read_line(&mut line).unwrap();
    let length: usize = line.trim().parse().unwrap_or(12);
    let chars: Vec<char> = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*".chars().collect();
    let mut seed = SystemTime::now().duration_since(UNIX_EPOCH).unwrap().as_nanos() as u64;
    let mut password = String::new();
    for _ in 0..length {
        seed = seed.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
        password.push(chars[((seed >> 33) as usize) % chars.len()]);
    }
    println!("Your password: {}", password);
}''',
        "cpp": '''#include <iostream>
#include <random>
#include <string>

int main() {
    int length;
    std::cout << "Password length: ";
    std::cin >> length;
    const std::string chars = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789!@#$%^&*";
    std::random_device rd;
    std::mt19937 gen(rd());
    std::uniform_int_distribution<size_t> pick(0, chars.size() - 1);
    std::string password;
    for (int i = 0; i < length; ++i) {
        password += chars[pick(gen)];
    }
    std::cout << "Your password: " << password << "\\n";
    return 0;
}''',
    },
    "fib": {
        "desc": ["a fibonacci printer", "fibonacci numbers", "a fibonacci sequence demo"],
        "py": '''def fib_list(n):
    seq = []
    a, b = 0, 1
    for _ in range(n):
        seq.append(a)
        a, b = b, a + b
    return seq

print(fib_list(10))''',
        "rs": '''fn fib_list(n: usize) -> Vec<u64> {
    let mut seq = Vec::new();
    let (mut a, mut b) = (0u64, 1u64);
    for _ in 0..n {
        seq.push(a);
        let next = a + b;
        a = b;
        b = next;
    }
    seq
}

fn main() {
    println!("{:?}", fib_list(10));
}''',
        "cpp": '''#include <iostream>
#include <vector>

std::vector<long long> fib_list(int n) {
    std::vector<long long> seq;
    long long a = 0, b = 1;
    for (int i = 0; i < n; ++i) {
        seq.push_back(a);
        long long next = a + b;
        a = b;
        b = next;
    }
    return seq;
}

int main() {
    for (long long v : fib_list(10)) {
        std::cout << v << " ";
    }
    std::cout << "\\n";
    return 0;
}''',
    },
    "fact": {
        "desc": ["a factorial calculator", "factorial", "a factorial program"],
        "py": '''def fact_of(n):
    result = 1
    for i in range(2, n + 1):
        result *= i
    return result

print(fact_of(5))''',
        "rs": '''fn fact_of(n: u64) -> u64 {
    let mut result = 1;
    for i in 2..=n {
        result *= i;
    }
    result
}

fn main() {
    println!("{}", fact_of(5));
}''',
        "cpp": '''#include <iostream>

unsigned long long fact_of(int n) {
    unsigned long long result = 1;
    for (int i = 2; i <= n; ++i) {
        result *= i;
    }
    return result;
}

int main() {
    std::cout << fact_of(5) << "\\n";
    return 0;
}''',
    },
    "palin": {
        "desc": ["a palindrome checker", "a palindrome test", "a word palindrome checker"],
        "py": '''def pal_check(text):
    clean = "".join(c.lower() for c in text if c.isalnum())
    return clean == clean[::-1]

print(pal_check("Racecar"))''',
        "rs": '''fn pal_check(text: &str) -> bool {
    let clean: Vec<char> = text.chars().filter(|c| c.is_alphanumeric()).map(|c| c.to_ascii_lowercase()).collect();
    let rev: Vec<char> = clean.iter().rev().cloned().collect();
    clean == rev
}

fn main() {
    println!("{}", pal_check("Racecar"));
}''',
        "cpp": '''#include <algorithm>
#include <cctype>
#include <iostream>
#include <string>

bool pal_check(const std::string& text) {
    std::string clean;
    for (char c : text) {
        if (std::isalnum(static_cast<unsigned char>(c))) {
            clean += static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
        }
    }
    std::string rev(clean.rbegin(), clean.rend());
    return clean == rev;
}

int main() {
    std::cout << std::boolalpha << pal_check("Racecar") << "\\n";
    return 0;
}''',
    },
    "words": {
        "desc": ["a word counter", "a word frequency counter", "a word counting tool"],
        "py": '''def word_tally(text):
    counts = {}
    for w in text.lower().split():
        counts[w] = counts.get(w, 0) + 1
    return counts

print(word_tally("the cat and the hat"))''',
        "rs": '''use std::collections::HashMap;

fn word_tally(text: &str) -> HashMap<String, usize> {
    let mut counts = HashMap::new();
    for w in text.to_lowercase().split_whitespace() {
        *counts.entry(w.to_string()).or_insert(0) += 1;
    }
    counts
}

fn main() {
    println!("{:?}", word_tally("the cat and the hat"));
}''',
        "cpp": '''#include <iostream>
#include <map>
#include <sstream>
#include <string>

std::map<std::string, int> word_tally(const std::string& text) {
    std::map<std::string, int> counts;
    std::istringstream in(text);
    std::string w;
    while (in >> w) {
        counts[w]++;
    }
    return counts;
}

int main() {
    for (const auto& kv : word_tally("the cat and the hat")) {
        std::cout << kv.first << ": " << kv.second << "\\n";
    }
    return 0;
}''',
    },
    "revtext": {
        "desc": ["a string reverser", "text reversal", "a program that reverses text"],
        "py": '''def flip_text(text):
    return text[::-1]

print(flip_text("hello"))''',
        "rs": '''fn flip_text(text: &str) -> String {
    text.chars().rev().collect()
}

fn main() {
    println!("{}", flip_text("hello"));
}''',
        "cpp": '''#include <algorithm>
#include <iostream>
#include <string>

std::string flip_text(std::string text) {
    std::reverse(text.begin(), text.end());
    return text;
}

int main() {
    std::cout << flip_text("hello") << "\\n";
    return 0;
}''',
    },
    "prime": {
        "desc": ["a prime number checker", "a prime tester", "a prime check"],
        "py": '''def prime_test(n):
    if n < 2:
        return False
    for i in range(2, int(n ** 0.5) + 1):
        if n % i == 0:
            return False
    return True

print(prime_test(17))''',
        "rs": '''fn prime_test(n: u32) -> bool {
    if n < 2 {
        return false;
    }
    let mut i = 2;
    while i * i <= n {
        if n % i == 0 {
            return false;
        }
        i += 1;
    }
    true
}

fn main() {
    println!("{}", prime_test(17));
}''',
        "cpp": '''#include <iostream>

bool prime_test(int n) {
    if (n < 2) return false;
    for (int i = 2; i * i <= n; ++i) {
        if (n % i == 0) return false;
    }
    return true;
}

int main() {
    std::cout << std::boolalpha << prime_test(17) << "\\n";
    return 0;
}''',
    },
    "fizz": {
        "desc": ["fizzbuzz", "a fizzbuzz program", "the fizz buzz game"],
        "py": '''for i in range(1, 16):
    if i % 15 == 0:
        print("FizzBuzz")
    elif i % 3 == 0:
        print("Fizz")
    elif i % 5 == 0:
        print("Buzz")
    else:
        print(i)''',
        "rs": '''fn main() {
    for i in 1..=15 {
        if i % 15 == 0 {
            println!("FizzBuzz");
        } else if i % 3 == 0 {
            println!("Fizz");
        } else if i % 5 == 0 {
            println!("Buzz");
        } else {
            println!("{}", i);
        }
    }
}''',
        "cpp": '''#include <iostream>

int main() {
    for (int i = 1; i <= 15; ++i) {
        if (i % 15 == 0) std::cout << "FizzBuzz\\n";
        else if (i % 3 == 0) std::cout << "Fizz\\n";
        else if (i % 5 == 0) std::cout << "Buzz\\n";
        else std::cout << i << "\\n";
    }
    return 0;
}''',
    },
    "rle": {
        "desc": ["a run-length encoder", "run length encoding", "a text compressor using run-length encoding"],
        "py": '''def rle_pack(text):
    if not text:
        return ""
    out = []
    cur, count = text[0], 1
    for ch in text[1:]:
        if ch == cur:
            count += 1
        else:
            out.append(f"{cur}{count}")
            cur, count = ch, 1
    out.append(f"{cur}{count}")
    return "".join(out)

print(rle_pack("aaabcc"))''',
        "rs": '''fn rle_pack(text: &str) -> String {
    let mut out = String::new();
    let mut chars = text.chars().peekable();
    while let Some(c) = chars.next() {
        let mut count = 1;
        while chars.peek() == Some(&c) {
            chars.next();
            count += 1;
        }
        out.push(c);
        out.push_str(&count.to_string());
    }
    out
}

fn main() {
    println!("{}", rle_pack("aaabcc"));
}''',
        "cpp": '''#include <iostream>
#include <string>

std::string rle_pack(const std::string& text) {
    std::string out;
    size_t i = 0;
    while (i < text.size()) {
        size_t j = i;
        while (j < text.size() && text[j] == text[i]) ++j;
        out += text[i];
        out += std::to_string(j - i);
        i = j;
    }
    return out;
}

int main() {
    std::cout << rle_pack("aaabcc") << "\\n";
    return 0;
}''',
    },
    "avg": {
        "desc": ["an average calculator", "the average of a list of numbers", "a mean calculator"],
        "py": '''def avg_list(nums):
    if not nums:
        return 0.0
    return sum(nums) / len(nums)

print(avg_list([4, 8, 15, 16, 23, 42]))''',
        "rs": '''fn avg_list(nums: &[f64]) -> f64 {
    if nums.is_empty() {
        return 0.0;
    }
    nums.iter().sum::<f64>() / nums.len() as f64
}

fn main() {
    println!("{}", avg_list(&[4.0, 8.0, 15.0, 16.0, 23.0, 42.0]));
}''',
        "cpp": '''#include <iostream>
#include <numeric>
#include <vector>

double avg_list(const std::vector<double>& nums) {
    if (nums.empty()) return 0.0;
    return std::accumulate(nums.begin(), nums.end(), 0.0) / nums.size();
}

int main() {
    std::cout << avg_list({4, 8, 15, 16, 23, 42}) << "\\n";
    return 0;
}''',
    },
    "temp": {
        "desc": ["a temperature converter", "celsius to fahrenheit", "a celsius to fahrenheit converter"],
        "py": '''def c_to_f(celsius):
    return celsius * 9 / 5 + 32

print(c_to_f(25))''',
        "rs": '''fn c_to_f(celsius: f64) -> f64 {
    celsius * 9.0 / 5.0 + 32.0
}

fn main() {
    println!("{}", c_to_f(25.0));
}''',
        "cpp": '''#include <iostream>

double c_to_f(double celsius) {
    return celsius * 9.0 / 5.0 + 32.0;
}

int main() {
    std::cout << c_to_f(25.0) << "\\n";
    return 0;
}''',
    },
}

LANGS = ("py", "rs", "cpp")
DOM = {"py": "<|dom:py|>", "rs": "<|dom:rs|>", "cpp": "<|dom:cpp|>"}
FENCE = {"py": "python", "rs": "rust", "cpp": "cpp"}
LANG_NAMES = {"py": ["python", "py", "pyhton", "pythn"], "rs": ["rust", "rs", "rustt", "rsut"], "cpp": ["c++", "cpp", "c++17", "c plus plus", "cpp17"]}
INTRO = {
    "py": ["Here is a compact Python script:", "Sure! Here is a simple Python script:", "Here you go, a short Python program:"],
    "rs": ["Here is a compact Rust program:", "Sure! Here is a simple Rust program:", "Here you go, a short Rust program:"],
    "cpp": ["Here is a compact C++17 program:", "Sure! Here is a simple C++17 program:", "Here you go, a short C++17 program:"],
}


def _plan(lang: str, code: str) -> str:
    if lang == "py":
        return _make_python_micro_plan(code)
    if lang == "rs":
        return _make_rust_micro_plan(code)
    return _make_cpp_micro_plan(code)


def _answer(lang: str, task: str, rng: random.Random, use_intro: bool = False) -> Tuple[str, str]:
    code = str(TASKS[task][lang])
    if use_intro:
        ans = f"{rng.choice(INTRO[lang])}\n```{FENCE[lang]}\n{code}\n```"
    else:
        ans = f"```{FENCE[lang]}\n{code}\n```"
    return _plan(lang, code), ans


def _norm(p: str) -> str:
    return re.sub(r"\s+", " ", p.strip().lower())


def validate_snippets() -> None:
    """ast-parse every Python snippet, rustc/g++ compile every Rust/C++ snippet."""
    import ast

    bad = 0
    with tempfile.TemporaryDirectory() as td:
        for k, t in TASKS.items():
            ast.parse(str(t["py"]))
            rs = os.path.join(td, f"{k}.rs")
            open(rs, "w").write(str(t["rs"]))
            r = subprocess.run(["rustc", "--edition", "2021", "-o", os.path.join(td, f"{k}_rs"), rs], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"RUST FAIL {k}: {r.stderr[:300]}")
                bad += 1
            cp = os.path.join(td, f"{k}.cpp")
            open(cp, "w").write(str(t["cpp"]))
            r = subprocess.run(["g++", "-std=c++17", "-o", os.path.join(td, f"{k}_cpp"), cp], capture_output=True, text=True)
            if r.returncode != 0:
                print(f"CPP FAIL {k}: {r.stderr[:300]}")
                bad += 1
    assert bad == 0, f"{bad} snippets failed to compile"
    print(f"[validate] all {len(TASKS)} tasks x 3 langs compile/parse OK", flush=True)


# ---------------------------------------------------------------------------
# Prompt phrasing banks (DISJOINT from scripts/eval_messy_chat.py by construction + assertion)
# ---------------------------------------------------------------------------
_SHORT_TEMPLATES = [
    "{l} script", "{l} code pls", "{l} program pls", "{l} demo", "write {l} code", "give me a {l} script",
    "make a {l} script", "do a {l} program", "{l} something", "just {l}", "{l} pls", "ok {l} script",
    "code something in {l}", "build something in {l}", "show me {l} code", "{l} example plz", "a quick {l} program",
    "write me something in {l}", "can you do {l}", "{l} snippet", "make something in {l} pls", "i want {l} code",
    "{l} scrpit", "{l} progam plss", "give me {l} script plss", "{l} thing", "do something with {l}",
    "any {l} program", "write a {l} script pls", "need a {l} script",
]
_TASK_TEMPLATES = [
    "write {d} in {l}", "{l} {d}", "{d} in {l} pls", "make {d} in {l}", "can you write {d} in {l}",
    "i need {d} in {l}", "{l} {d} plss", "give me {d} using {l}", "code {d} in {l}", "show me {d} in {l}",
]
_SWITCH_TEMPLATES = [
    "no in {l}", "no {l}", "in {l} pls", "do it in {l}", "now {l}", "or in {l}", "no un {l}", "now in {l}",
    "make it {l}", "{l} instead", "use {l}", "do it in {l} plss", "can you do it in {l}", "same but {l}",
    "nono {l}", "no i want {l}", "try {l}", "ok now {l} version", "how about {l}", "{l} version pls",
]
_LONG_PW_PROMPTS = [
    "Create a Python program for generating passwords. It should ask the user how long the password must be, "
    "then print a random password made of letters, digits and symbols using the random and string modules. "
    "Make it short and easy to read, with comments.",
    "I want a beginner-friendly Python password generator for the terminal. Prompt for the length, then build a random "
    "password from letters, numbers and punctuation and print it. Use only random and string.",
    "Write a simple Python script that makes a random password. Ask for the password length with input(), use "
    "string.ascii_letters, string.digits and string.punctuation, and print the result. Add comments.",
    "python password generator: ask the user for a length, then print a random password with letters, numbers and symbols (use random + string)",
    "Please write a small command line password generator in Python that asks how many characters to use and then prints a random password.",
    "make me a python script that generates a random password of a length the user types in, using letters numbers and symbols",
]
_GREET_EXTRA = ["hii", "heyy", "helo", "hello again", "hi again", "hey again", "sup", "hiya", "hey there", "hi there", "hey bro", "hola", "hellooo"]
_DOIT = ["do it pls", "do it", "yes do it", "go on", "another one", "one more pls", "again pls", "ok do it", "yes pls", "give me another"]


def _lang_word(rng: random.Random, lang: str) -> str:
    return rng.choice(LANG_NAMES[lang])


def build_messy_rows(rng: random.Random, blocked: set, n_scale: float = 1.0) -> List[str]:
    rows: List[str] = []
    task_keys = list(TASKS.keys())

    def ok(p: str) -> bool:
        return _norm(p) not in blocked

    def traj(lang: str, prompt: str, task: str) -> str:
        plan, ans = _answer(lang, task, rng)
        return _format_v6_traj(DOM[lang], prompt, plan, ans)

    def greet_traj(prompt: str) -> str:
        return _format_v6_traj("<|dom:tool|>", prompt, "direct", GREET_ANS)

    def turn(lang: str, prompt: str, task: str) -> Tuple[str, str, str, str]:
        plan, ans = _answer(lang, task, rng)
        return (DOM[lang], prompt, plan, ans)

    def greet_turn(prompt: str) -> Tuple[str, str, str, str]:
        return ("<|dom:tool|>", prompt, "direct", GREET_ANS)

    # 1. Short language-bound requests (single-turn) -> real code in THAT language, random task each time
    for _ in range(int(900 * n_scale)):
        lang = rng.choice(LANGS)
        p = rng.choice(_SHORT_TEMPLATES).format(l=_lang_word(rng, lang))
        if rng.random() < 0.3:
            p = p.upper() if rng.random() < 0.1 else p.capitalize()
        if ok(p):
            rows.append(traj(lang, p, rng.choice(task_keys)))

    # 2. Task + language requests (single-turn)
    for _ in range(int(700 * n_scale)):
        lang = rng.choice(LANGS)
        task = rng.choice(task_keys)
        d = rng.choice(TASKS[task]["desc"])  # type: ignore[arg-type]
        p = rng.choice(_TASK_TEMPLATES).format(l=_lang_word(rng, lang), d=d)
        if ok(p):
            rows.append(traj(lang, p, task))

    # 3. Password generator: long Python prompts (the exact failure) + short variants in every language
    for _ in range(int(160 * n_scale)):
        p = rng.choice(_LONG_PW_PROMPTS)
        if ok(p):
            rows.append(traj("py", p, "passgen"))
    for lang in LANGS:
        for _ in range(int(40 * n_scale)):
            d = rng.choice(TASKS["passgen"]["desc"])  # type: ignore[arg-type]
            p = rng.choice(_TASK_TEMPLATES).format(l=_lang_word(rng, lang), d=d)
            if ok(p):
                rows.append(traj(lang, p, "passgen"))

    # 4. Vague "build something" -> diverse tasks/languages (replaces the Python-only RLE-biased answers)
    for p in _EXTRA_VAGUE_BUILD_PROMPTS:
        for _ in range(4):
            lang = rng.choices(LANGS, weights=[0.6, 0.2, 0.2])[0]
            if ok(p):
                rows.append(traj(lang, p, rng.choice(task_keys)))

    # 5. Multi-turn language switches: task in L1 -> "no in L2" -> (maybe) "or in L3" -> (maybe) greeting
    for _ in range(int(650 * n_scale)):
        l1, l2, l3 = rng.sample(list(LANGS), 3)
        task = rng.choice(task_keys)
        if task == "passgen" and rng.random() < 0.6:
            p1 = rng.choice(_LONG_PW_PROMPTS)
            l1 = "py"
            l2, l3 = rng.sample([x for x in LANGS if x != "py"], 2)
        else:
            d = rng.choice(TASKS[task]["desc"])  # type: ignore[arg-type]
            p1 = rng.choice(_TASK_TEMPLATES).format(l=_lang_word(rng, l1), d=d)
        s2 = rng.choice(_SWITCH_TEMPLATES).format(l=_lang_word(rng, l2))
        if not (ok(p1) and ok(s2)):
            continue
        turns = [turn(l1, p1, task), turn(l2, s2, task)]
        if rng.random() < 0.6:
            s3 = rng.choice(_SWITCH_TEMPLATES).format(l=_lang_word(rng, l3))
            if ok(s3):
                turns.append(turn(l3, s3, task))
        if rng.random() < 0.4:
            g = rng.choice(_GREET_EXTRA)
            if ok(g):
                turns.append(greet_turn(g))
        rows.append(_format_multi_turn(turns))

    # 6. Greeting / thanks in the MIDDLE of a coding conversation (never refusal, never code)
    for _ in range(int(450 * n_scale)):
        lang = rng.choice(LANGS)
        task = rng.choice(task_keys)
        d = rng.choice(TASKS[task]["desc"])  # type: ignore[arg-type]
        p1 = rng.choice(_SHORT_TEMPLATES + _TASK_TEMPLATES).format(l=_lang_word(rng, lang), d=d)
        g = rng.choice(_GREET_EXTRA + list(_EXTRA_GREET_PROMPTS))
        if not (ok(p1) and ok(g)):
            continue
        turns = [turn(lang, p1, task), greet_turn(g)]
        if rng.random() < 0.5:
            lang2 = rng.choice(LANGS)
            p3 = rng.choice(_SHORT_TEMPLATES).format(l=_lang_word(rng, lang2))
            if ok(p3):
                turns.append(turn(lang2, p3, rng.choice(task_keys)))
        rows.append(_format_multi_turn(turns))

    # 7. Greeting first, then short language request, then greeting again
    for _ in range(int(350 * n_scale)):
        lang = rng.choice(LANGS)
        g1, g2 = rng.choice(_GREET_EXTRA), rng.choice(_GREET_EXTRA)
        p = rng.choice(_SHORT_TEMPLATES).format(l=_lang_word(rng, lang))
        if not (ok(g1) and ok(p) and ok(g2)):
            continue
        turns = [greet_turn(g1), turn(lang, p, rng.choice(task_keys))]
        if rng.random() < 0.7:
            turns.append(greet_turn(g2))
        rows.append(_format_multi_turn(turns))

    # 8. "do it pls" / "another one" after a code answer -> another snippet in the SAME language
    for _ in range(int(350 * n_scale)):
        lang = rng.choice(LANGS)
        t1, t2 = rng.sample(task_keys, 2)
        p1 = rng.choice(_SHORT_TEMPLATES).format(l=_lang_word(rng, lang))
        p2 = rng.choice(_DOIT)
        if ok(p1) and ok(p2):
            rows.append(_format_multi_turn([turn(lang, p1, t1), turn(lang, p2, t2)]))

    # 9. Code -> thanks -> greeting (keeps polite chat clean after code)
    for _ in range(int(120 * n_scale)):
        lang = rng.choice(LANGS)
        p1 = rng.choice(_SHORT_TEMPLATES).format(l=_lang_word(rng, lang))
        th = rng.choice(["thanks", "thx pls", "ty!", "cool thanks", "nice thx", "great thank you"])
        g = rng.choice(_GREET_EXTRA)
        if ok(p1) and ok(th) and ok(g):
            rows.append(_format_multi_turn([turn(lang, p1, rng.choice(task_keys)), ("<|dom:tool|>", th, "direct", THANKS_ANS), greet_turn(g)]))

    return rows


def _is_rle_vague_row(tr: str, vague_set: set) -> bool:
    """Old chat_vague rows: single-turn, vague prompt, Python-only 3 canned answers."""
    if tr.count("<|user|>") != 1:
        return False
    u = tr.split("<|user|>", 1)[1].split("<|think|>", 1)[0]
    return _norm(u) in vague_set


def build_v6_messy_polish(
    cache_dir: str = "data_cache",
    tok_path: str = "checkpoints/v6_pro/tokenizer_v6_pro.json",
    seed: int = 6161,
    replay_n: int = 3400,
    validate: bool = True,
    scale: float = 1.0,
    tag: str = "v6_messy_polish",
) -> Dict:
    from scripts.eval_messy_chat import get_all_messy_eval_prompts

    if validate:
        validate_snippets()
    rng = random.Random(seed)
    tok = ByteBPETokenizer.load(tok_path)
    blocked_p, blocked_f = _load_ultra_blocklist(cache_dir)
    messy_eval = {_norm(p) for p in get_all_messy_eval_prompts()}
    blocked = set(blocked_p) | messy_eval

    messy = build_messy_rows(rng, blocked, n_scale=scale)

    old = json.load(open(os.path.join(cache_dir, "v6_ultra_precision_polish.json"), encoding="utf-8"))
    vague_set = {_norm(p) for p in _EXTRA_VAGUE_BUILD_PROMPTS}
    old_kept = [tr for tr in old if not _is_rle_vague_row(tr, vague_set)]
    dropped = len(old) - len(old_kept)
    rng.shuffle(old_kept)
    replay = old_kept[:replay_n]

    allrows = messy + replay
    # Zero-leak assertion on EVERY user turn of every row
    leaks = []
    for tr in allrows:
        for seg in tr.split("<|user|>")[1:]:
            u = _norm(seg.split("<|think|>", 1)[0])
            if u in blocked:
                leaks.append(u)
    assert not leaks, f"LEAK: {leaks[:5]}"
    # fn-name overlap check on code in messy rows
    fn_hits = set()
    for tr in messy:
        for name in re.findall(r"(?:def|fn)\s+([A-Za-z_][A-Za-z0-9_]*)", tr):
            if name in blocked_f:
                fn_hits.add(name)
    assert not fn_hits, f"eval fn-name overlap in messy rows: {fn_hits}"
    rng.shuffle(allrows)

    out_json = os.path.join(cache_dir, f"{tag}.json")
    out_pt = os.path.join(cache_dir, f"{tag}_tok2048.pt")
    json.dump(allrows, open(out_json, "w", encoding="utf-8"))
    pairs = []
    for tr in allrows:
        x, y = encode_sft_trajectory(tok, tr, max_seq_len=768)
        if len(x) >= 8 and any(t != -100 for t in y):
            pairs.append((x, y))
    n_val = 200
    torch.save({"train": pairs[n_val:], "val": pairs[:n_val]}, out_pt)
    meta = {
        "total": len(allrows),
        "messy_rows": len(messy),
        "multi_turn_messy": sum(1 for t in messy if t.count("<|user|>") > 1),
        "replay_rows": len(replay),
        "old_rle_vague_rows_dropped": dropped,
        "train_pairs": len(pairs) - n_val,
        "val_pairs": n_val,
        "leaks": 0,
    }
    print(f"[v6-messy] saved {out_json} & {out_pt}\n{json.dumps(meta, indent=2)}", flush=True)
    return meta


if __name__ == "__main__":
    import sys

    if "--validate" in sys.argv:
        validate_snippets()
    elif "--light" in sys.argv:
        build_v6_messy_polish(replay_n=6000, scale=0.35, tag="v6_messy_light", validate=False)
    elif "--m3" in sys.argv:
        build_v6_messy_polish(replay_n=6100, scale=0.55, tag="v6_messy_m3", validate=False)
    else:
        build_v6_messy_polish()
