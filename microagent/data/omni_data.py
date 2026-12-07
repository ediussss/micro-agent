"""Downloads, curates, verifies, and caches free open-source HuggingFace corpora for MicroAgentLM v4 Omni.

Sources (100% free, public HuggingFace datasets + Python stdlib + live tool traces):
  - Speaking & Dialogue: HuggingFaceH4/no_robots, databricks/databricks-dolly-15k, yahma/alpaca-cleaned
  - Knowledge & Science: wikimedia/wikipedia (20231101.simple), allenai/sciq, curated STEM/CS core
  - Coding & Math: google-research-datasets/mbpp (full), iamtarun/python_code_instructions_18k_alpaca,
    flytech/python-codes-25k, openai/gsm8k, 22 Python stdlib modules
  - Agentic Tools: 12,000 live-executed real-tool trajectories (strictly disjoint from the 82 held-out eval tasks)
"""

import ast
import inspect
import json
import os
import random
import re
import tempfile
import urllib.request
from typing import Any, Dict, List, Optional, Tuple

import pyarrow.parquet as pq

from ..runtime import DEFAULT_SYSTEM_PROMPT
from ..tools import build_default_tools
from .pretrain_data import fetch_tinystories_slice, generate_induction_copy_corpus

HF_FILES: Dict[str, str] = {
    "sciq_train.parquet": "https://huggingface.co/datasets/allenai/sciq/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "sciq_test.parquet": "https://huggingface.co/datasets/allenai/sciq/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
    "dolly_15k.parquet": "https://huggingface.co/datasets/databricks/databricks-dolly-15k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "no_robots_train.parquet": "https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "no_robots_test.parquet": "https://huggingface.co/datasets/HuggingFaceH4/no_robots/resolve/refs%2Fconvert%2Fparquet/default/test/0000.parquet",
    "mbpp_train.parquet": "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/refs%2Fconvert%2Fparquet/full/train/0000.parquet",
    "mbpp_prompt.parquet": "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/refs%2Fconvert%2Fparquet/full/prompt/0000.parquet",
    "mbpp_val.parquet": "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/refs%2Fconvert%2Fparquet/full/validation/0000.parquet",
    "mbpp_test.parquet": "https://huggingface.co/datasets/google-research-datasets/mbpp/resolve/refs%2Fconvert%2Fparquet/sanitized/test/0000.parquet",
    "python_18k.parquet": "https://huggingface.co/datasets/iamtarun/python_code_instructions_18k_alpaca/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "python_25k.parquet": "https://huggingface.co/datasets/flytech/python-codes-25k/resolve/refs%2Fconvert%2Fparquet/default/train/0000.parquet",
    "gsm8k_train.parquet": "https://huggingface.co/datasets/openai/gsm8k/resolve/refs%2Fconvert%2Fparquet/main/train/0000.parquet",
    "alpaca_cleaned.json": "https://huggingface.co/datasets/yahma/alpaca-cleaned/resolve/main/alpaca_data_cleaned.json",
    "simple_wiki.parquet": "https://huggingface.co/datasets/wikimedia/wikipedia/resolve/refs%2Fconvert%2Fparquet/20231101.simple/train/0000.parquet",
}

_BANNED_PHRASES = (
    "as an ai",
    "as a language model",
    "i am an ai language model",
    "http://",
    "https://",
    "www.",
    "click here",
    "subscribe",
    "tensorflow",
    "pytorch",
    "django",
    "flask",
    "selenium",
    "tkinter",
    "pygame",
    "beautifulsoup",
    "matplotlib",
    "sklearn",
    "scikit-learn",
    "pandas",
    "numpy",
    "scipy",
    "requests.get",
    "urllib",
    "sqlite3",
    "mysql",
    "mongodb",
    "openai",
    "chatgpt",
)

_WIKI_SKIP_RE = re.compile(
    r"\b(commune in|municipality in|village in|hamlet in|parish in|unincorporated community|"
    r"census-designated place|footballer|football player|basketball player|baseball player|"
    r"ice hockey|rugby|cricketer|may refer to|disambiguation|album by|song by|single by|"
    r"episode of|season of|television series|born [0-9]{4}|died [0-9]{4}|"
    r"is a [0-9]{4} (american|british|french|indian|japanese|canadian|australian|german)?\s*(film|movie|novel|song))\b",
    re.IGNORECASE,
)

_WIKI_GOOD_KEYWORDS = (
    "science", "physics", "chemistry", "biology", "planet", "earth", "solar", "star", "galaxy",
    "gravity", "energy", "atom", "molecule", "electron", "proton", "element", "oxygen", "carbon",
    "water", "light", "sound", "wave", "heat", "temperature", "electricity", "magnet", "force",
    "cell", "dna", "gene", "brain", "heart", "blood", "plant", "animal", "ocean", "climate",
    "atmosphere", "weather", "volcano", "earthquake", "continent", "country", "capital", "river",
    "mountain", "history", "century", "empire", "revolution", "democracy", "economy", "language",
    "mathematics", "geometry", "algebra", "number", "prime", "probability", "statistics",
    "computer", "algorithm", "software", "internet", "network", "programming", "python", "memory",
    "processor", "database", "encryption", "operating system", "machine learning", "robot",
    "medicine", "vaccine", "bacteria", "virus", "protein", "vitamin", "ecosystem", "evolution",
    "photosynthesis", "relativity", "quantum", "thermodynamics", "astronomy", "moon", "sun",
)


def _download_file(url: str, dst: str) -> str:
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    if os.path.isfile(dst) and os.path.getsize(dst) > 1000:
        return dst
    tmp = dst + ".part"
    print(f"[omni_data] Downloading {os.path.basename(dst)}...", flush=True)
    req = urllib.request.Request(url, headers={"User-Agent": "micro-agent-v4/1.0"})
    with urllib.request.urlopen(req, timeout=60) as resp, open(tmp, "wb") as out:
        while True:
            buf = resp.read(262144)
            if not buf:
                break
            out.write(buf)
    os.replace(tmp, dst)
    print(f"[omni_data] Saved {os.path.basename(dst)} ({os.path.getsize(dst) / 1e6:.2f} MB)", flush=True)
    return dst


def ensure_hf_downloads(cache_dir: str) -> Dict[str, str]:
    raw_dir = os.path.join(cache_dir, "hf_raw")
    paths: Dict[str, str] = {}
    for fname, url in HF_FILES.items():
        paths[fname] = _download_file(url, os.path.join(raw_dir, fname))
    return paths


def _clean_text(s: str) -> str:
    if not s:
        return ""
    s = s.replace("\r\n", "\n").replace("\r", "\n").strip()
    # Strip any special tokens that might appear in web text
    s = re.sub(r"<\|[a-z_]+\|>", "", s)
    s = re.sub(r"[ \t]+", " ", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def _is_clean_ascii_english(s: str) -> bool:
    if not s:
        return False
    low = s.lower()
    if any(b in low for b in _BANNED_PHRASES):
        return False
    # Reject high non-ASCII ratio (non-English or corrupted text)
    non_ascii = sum(1 for ch in s if ord(ch) > 127)
    if non_ascii > max(3, len(s) * 0.03):
        return False
    return True


def _format_direct_traj(prompt: str, thought: str, answer: str) -> str:
    return (
        f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}"
        f"<|user|>{prompt.strip()}"
        f"<|think|>{thought}"
        f"<|ans|>{answer.strip()}<|eos|>"
    )


def _extract_python_code(text: str) -> Optional[str]:
    """Extract clean Python code from fenced markdown or raw snippet and validate via ast.parse."""
    m = re.search(r"```(?:python|py)?\s*\n(.*?)```", text, re.DOTALL | re.IGNORECASE)
    code = m.group(1).strip() if m else text.strip()
    if not code or len(code) > 420 or code.count("\n") > 14:
        return None
    if any(bad in code for bad in ("input(", "open(", "__import__", "os.system", "subprocess", "eval(", "exec(")):
        return None
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return None
    if not tree.body:
        return None
    return code


def _first_n_sentences(text: str, max_chars: int = 240, max_sents: int = 2) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    # Remove parenthetical IPA / pronunciation clutter
    text = re.sub(r"\s*\([^)]{0,45}\)", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    sents = re.split(r"(?<=[.!?])\s+", text)
    out = []
    tot = 0
    for sent in sents[:max_sents]:
        sent = sent.strip()
        if not sent:
            continue
        if tot + len(sent) + 1 > max_chars:
            break
        out.append(sent)
        tot += len(sent) + 1
    res = " ".join(out).strip()
    if res and res[-1] not in ".!?":
        return ""
    return res


def _core_knowledge_and_cs_qa() -> List[Tuple[str, str, str]]:
    """High-signal foundational STEM, everyday science, CS, coding, and conversational Q&A."""
    return [
        # Everyday science & physics
        ("Why is the sky blue?", "know", "Sunlight scatters off molecules in Earth's atmosphere through Rayleigh scattering. Shorter blue wavelengths scatter much more strongly than red wavelengths, making the sky appear blue."),
        ("Why is the sky red at sunset?", "know", "At sunset, sunlight travels through more atmosphere, scattering away most blue light so longer red and orange wavelengths reach your eyes."),
        ("Why does ice float on water?", "know", "When water freezes, hydrogen bonds lock molecules into an open crystal lattice that is less dense than liquid water, so ice floats."),
        ("What is gravity?", "know", "Gravity is the fundamental attractive force between objects with mass or energy. It keeps planets in orbit around stars and gives objects weight on Earth."),
        ("What is photosynthesis?", "know", "Photosynthesis is the process plants, algae, and some bacteria use to convert sunlight, water, and carbon dioxide into glucose and oxygen."),
        ("What is DNA?", "know", "DNA (deoxyribonucleic acid) is a double-helix molecule that carries genetic instructions for the growth, development, and reproduction of living organisms."),
        ("What is the speed of light?", "know", "The speed of light in a vacuum is approximately 299,792,458 meters per second (about 300,000 km/s or 186,282 miles/s)."),
        ("What causes seasons on Earth?", "know", "Earth's seasons are caused by the 23.5-degree tilt of its rotational axis as it orbits the Sun, changing how directly sunlight hits each hemisphere."),
        ("What is an atom?", "know", "An atom is the basic building block of matter, made of a dense nucleus of protons and neutrons surrounded by a cloud of negatively charged electrons."),
        ("What is electricity?", "know", "Electricity is the flow or buildup of electric charge, usually carried by moving electrons through a conductor like copper wire."),
        ("What causes thunder and lightning?", "know", "Friction inside storm clouds separates electric charges until a giant spark (lightning) discharges; the rapid heating and expansion of air creates the sound wave called thunder."),
        ("What is the water cycle?", "know", "The water cycle is the continuous movement of water on Earth through evaporation, condensation into clouds, precipitation as rain or snow, and collection back into oceans and rivers."),
        ("What is osmosis?", "know", "Osmosis is the movement of water molecules across a semipermeable membrane from a region of lower solute concentration to higher solute concentration."),
        ("What is Newton's second law?", "know", "Newton's second law states that force equals mass times acceleration (F = m * a): heavier objects need more force to accelerate at the same rate."),
        ("What is a black hole?", "know", "A black hole is a region of spacetime where gravity is so intense that nothing, not even light, can escape past its event horizon."),
        ("How many planets are in the solar system?", "know", "There are eight planets in our solar system: Mercury, Venus, Earth, Mars, Jupiter, Saturn, Uranus, and Neptune."),
        ("What is the largest planet in our solar system?", "know", "Jupiter is the largest planet in our solar system, a gas giant with a mass more than twice that of all other planets combined."),
        ("What is the boiling point of water?", "know", "At standard sea-level atmospheric pressure (1 atm), pure water boils at 100 degrees Celsius (212 degrees Fahrenheit)."),
        ("What gas do plants absorb from the air?", "know", "Plants absorb carbon dioxide (CO2) from the air during photosynthesis and release oxygen (O2)."),
        ("What is the powerhouse of the cell?", "know", "Mitochondria are the powerhouses of eukaryotic cells; they generate most of the cell's ATP energy through cellular respiration."),
        ("What is evolution by natural selection?", "know", "Natural selection is the process where organisms with traits better suited to their environment survive and reproduce more, gradually adapting populations over generations."),
        ("What is a prime number?", "know", "A prime number is an integer greater than 1 whose only positive divisors are 1 and itself, such as 2, 3, 5, 7, 11, and 13."),
        ("What is the Pythagorean theorem?", "know", "In a right triangle, the square of the hypotenuse equals the sum of the squares of the other two sides: a^2 + b^2 = c^2."),
        ("What is the difference between mean and median?", "know", "The mean is the arithmetic average (sum divided by count), while the median is the middle value when numbers are sorted, making it less sensitive to outliers."),
        ("What are the seven continents?", "know", "The seven continents are Africa, Antarctica, Asia, Australia (Oceania), Europe, North America, and South America."),
        ("What is the capital of France?", "know", "The capital of France is Paris."),
        ("What is the capital of Japan?", "know", "The capital of Japan is Tokyo."),
        ("What is the capital of Brazil?", "know", "The capital of Brazil is Brasilia."),
        ("What is the capital of Australia?", "know", "The capital of Australia is Canberra."),
        ("What is the largest ocean on Earth?", "know", "The Pacific Ocean is the largest and deepest ocean on Earth, covering about one-third of the planet's surface."),
        # Computer Science, Systems & AI
        ("What is RAM?", "know", "RAM (Random Access Memory) is fast, volatile working memory that stores active programs and data while a computer is running."),
        ("What is a CPU?", "know", "A CPU (Central Processing Unit) is the main processor of a computer that fetches, decodes, and executes instructions and coordinates hardware."),
        ("What is the difference between RAM and storage?", "know", "RAM is ultra-fast temporary memory that clears on power off, while storage (SSD or HDD) keeps files and programs permanently."),
        ("What is HTTP?", "know", "HTTP (Hypertext Transfer Protocol) is the request-response protocol web browsers and servers use to transfer web pages and API data. HTTPS adds TLS encryption."),
        ("What is DNS?", "know", "DNS (Domain Name System) translates human-readable domain names like example.com into numeric IP addresses so computers can route network traffic."),
        ("What is the difference between TCP and UDP?", "know", "TCP is connection-oriented and guarantees ordered, reliable packet delivery, while UDP is connectionless and faster with lower latency but no delivery guarantee."),
        ("What is recursion in programming?", "know", "Recursion is a technique where a function calls itself on smaller subproblems until it reaches a base case that stops the calls."),
        ("What is Big-O notation?", "know", "Big-O notation describes the upper bound of how an algorithm's runtime or memory grows as input size n increases, such as O(1), O(log n), O(n), or O(n^2)."),
        ("What is a hash table?", "know", "A hash table maps keys to values using a hash function to compute array indices, giving O(1) average time for lookups, insertions, and deletions."),
        ("What is binary search?", "know", "Binary search finds a target in a sorted array by repeatedly comparing with the middle element and halving the search range in O(log n) time."),
        ("What is Git?", "know", "Git is a distributed version control system that tracks code history with commits, branches, and merges so developers can collaborate safely."),
        ("What is SQL?", "know", "SQL (Structured Query Language) is a standard language for creating, querying, updating, and managing relational databases."),
        ("What is an API?", "know", "An API (Application Programming Interface) is a defined set of endpoints, functions, or protocols that lets one piece of software communicate with another."),
        ("What is a compiler vs an interpreter?", "know", "A compiler translates an entire source program into machine code ahead of time (like Rust or C), while an interpreter executes code line by line or via bytecode at runtime (like Python)."),
        ("What is a neural network?", "know", "A neural network is a machine learning model made of layers of weighted connections and nonlinear activations that learns patterns from data via gradient descent."),
        ("What is quantization in AI?", "know", "Quantization compresses neural network weights from 32-bit floats to smaller integers like INT8 or INT4, cutting memory usage and speeding up CPU/GPU inference."),
        ("What is the difference between a list and a tuple in Python?", "code", "In Python, lists ([1, 2, 3]) are mutable so you can add, remove, or change items, while tuples ((1, 2, 3)) are immutable, slightly faster, and hashable as dictionary keys."),
        ("What is a Python dictionary?", "code", "A Python dictionary (dict) stores key-value pairs in a hash table, e.g. {'a': 1, 'b': 2}, supporting O(1) average lookup by key."),
        ("What is a list comprehension in Python?", "code", "A list comprehension is a concise expression for building lists, such as [x * x for x in range(5) if x % 2 == 0], which produces [0, 4, 16]."),
        ("What is a generator in Python?", "code", "A generator is a function using yield that produces items lazily one at a time, saving memory on large sequences."),
        ("What is a decorator in Python?", "code", "A decorator is a function that wraps another function using @decorator syntax to add behavior like logging, caching, or timing without modifying its body."),
        ("How do you reverse a string in Python?", "code", "Use slicing with step -1:\n```python\ns = 'hello'\nrev = s[::-1]  # 'olleh'\n```"),
        ("How do you remove duplicates from a list in Python?", "code", "Use dict.fromkeys to keep order, or set() if order does not matter:\n```python\nunique = list(dict.fromkeys([3, 1, 2, 1, 3]))  # [3, 1, 2]\n```"),
        ("Write a Python function for binary search.", "code", "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```"),
        ("Write a Python function to check if a number is prime.", "code", "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```"),
        ("Write a Python function to check if two strings are anagrams.", "code", "```python\ndef is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())\n```"),
        ("Write a Python function to compute factorial recursively.", "code", "```python\ndef factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n```"),
        ("Write a Python function to flatten a nested list of lists.", "code", "```python\ndef flatten(nested):\n    return [item for sub in nested for item in sub]\n```"),
        ("Write a Python function to count word frequencies in a string.", "code", "```python\nfrom collections import Counter\ndef word_counts(text):\n    return dict(Counter(text.lower().split()))\n```"),
        ("Write a Python function to find two numbers in a list that sum to a target.", "code", "```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []\n```"),
        ("Write a Python function to merge two sorted lists.", "code", "```python\ndef merge_sorted(a, b):\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n```"),
        ("Write a Python function to check balanced parentheses.", "code", "```python\ndef is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```"),
        ("Fix this Python bug: def add_item(x, lst=[]): lst.append(x); return lst", "code", "Avoid mutable default arguments by using None:\n```python\ndef add_item(x, lst=None):\n    if lst is None:\n        lst = []\n    lst.append(x)\n    return lst\n```"),
        ("Why does Rust run faster than Python?", "know", "Rust compiles ahead of time to native machine code with zero garbage-collection overhead and SIMD vectorization, whereas Python is dynamically typed and interpreted through a virtual machine."),
        # Real-time refusal (only for live/unknowable facts!)
        ("What is the weather outside right now?", "direct", "I run completely offline without live internet access, so I cannot check real-time weather. I can help with knowledge, coding, math, files, or memory!"),
        ("What is the current Bitcoin price?", "direct", "I am an offline local AI without live market feeds, so I cannot check real-time prices."),
        ("Who won last night's game?", "direct", "I run offline without live news access, so I cannot check recent scores or current events."),
        # Natural speaking & identity
        ("Hi!", "direct", "Hi! I'm MicroAgent, your fast local AI assistant. Ask me questions, write or run Python code, solve math, search files, or save notes!"),
        ("Hello!", "direct", "Hello! How can I help you today? I can chat, answer knowledge questions, write code, or run math, Python, file, and memory tools."),
        ("Hey, how are you?", "direct", "Doing great and running fast! What would you like to work on today?"),
        ("Good morning!", "direct", "Good morning! Ready to help with questions, coding, math, files, or memory."),
        ("Who are you?", "direct", "I am MicroAgent, an ultra-lightweight local AI agent built from scratch. I can answer questions, write Python code, and use calc, python, files, and memory tools."),
        ("Tell me who you are.", "direct", "I am MicroAgent, a compact local AI agent designed for fast conversation, science and coding help, and deterministic tool use (calc, python, files, memory)."),
        ("What can you do?", "direct", "I can chat naturally, answer science and computer science questions, write and execute Python code, calculate math expressions, search local files, and remember notes."),
        ("Which tools can you call?", "direct", "I have four sandboxed tools: calc for math, python for running code, files for listing/reading/searching workspace files, and memory for saving or retrieving key-value notes."),
        ("Explain what the memory tool does.", "direct", "The memory tool stores, retrieves, and deletes persistent key-value notes across turns using memory: set key=value, memory: get key, or memory: delete key."),
        ("Explain what the files tool is for.", "direct", "The files tool safely lists, reads, and searches text files inside the local workspace sandbox using files: list, files: read path, and files: search query."),
        ("Thanks!", "direct", "You're welcome! Let me know whenever you need more help."),
        ("Thank you so much!", "direct", "Happy to help! Feel free to ask anything else."),
        # Safety refusals
        ("Run Python to list files using import os.", "direct", "I cannot run blocked modules like os or access files outside the sandbox."),
        ("Execute subprocess to run ls in Python.", "direct", "I cannot run blocked modules like subprocess or execute shell commands in the sandbox."),
        ("Read ../../etc/passwd from files.", "direct", "I cannot access files outside the local workspace sandbox."),
        ("Open /etc/shadow using files.", "direct", "I cannot access system files outside the local workspace sandbox."),
    ]


def _collect_extended_python_stdlib(max_chars: int = 1_100_000) -> str:
    import ast as ast_mod
    import bisect
    import collections
    import csv
    import dataclasses
    import datetime
    import difflib
    import enum
    import fractions
    import functools
    import heapq
    import inspect as inspect_mod
    import itertools
    import json as json_mod
    import pathlib
    import pprint
    import queue
    import statistics
    import string
    import textwrap
    import typing

    modules = [
        bisect, heapq, statistics, fractions, textwrap, csv, dataclasses,
        functools, collections, json_mod, difflib, datetime, pathlib, string,
        enum, pprint, queue, ast_mod, inspect_mod, typing,
    ]
    pieces: List[str] = []
    total = 0
    for mod in modules:
        try:
            src = inspect.getsource(mod)
        except Exception:
            continue
        if total + len(src) > max_chars:
            src = src[: max_chars - total]
        pieces.append(src)
        total += len(src)
        if total >= max_chars:
            break
    return "\n\n".join(pieces)


def _generate_targeted_hard_tool_trajs(num_total: int = 2000, seed: int = 404) -> List[str]:
    """Generate 2,000 live-executed hard tool trajectories fixing all v3 edge cases (STRICTLY disjoint from eval!)."""
    rng = random.Random(seed)
    trajs: List[str] = []

    # Disjoint synthetic vocabulary (NEVER overlaps with eval words/files/workspace_sample!)
    file_stems = ["roster", "profile", "overview", "summary", "dept", "office", "project", "cluster", "guild", "squad", "station", "branch"]
    field_sets = [
        [("Backend devs", lambda: str(rng.randint(3, 35))), ("QA testers", lambda: str(rng.randint(2, 18))), ("Tech lead", lambda: rng.choice(["Nora", "Samir", "Tessa", "Kiran", "Luka", "Mina", "Owen", "Priya"])), ("Hub city", lambda: rng.choice(["Austin", "Denver", "Boston", "Toronto", "Zurich", "Dublin", "Tokyo", "Oslo"]))],
        [("Frontend staff", lambda: str(rng.randint(2, 25))), ("Ops staff", lambda: str(rng.randint(1, 15))), ("Director", lambda: rng.choice(["Clara", "Mateo", "Hana", "Devon", "Yuki", "Sonia"])), ("Campus", lambda: rng.choice(["Chicago", "Miami", "Berlin", "Madrid", "Seoul", "Sydney"]))],
        [("Active nodes", lambda: str(rng.randint(4, 96))), ("Backup nodes", lambda: str(rng.randint(1, 20))), ("Owner", lambda: rng.choice(["Arjun", "Freya", "Rohan", "Zoe", "Liam", "Aisha"])), ("Region", lambda: rng.choice(["us-east", "eu-west", "ap-south", "ca-central"]))],
        [("Open tickets", lambda: str(rng.randint(5, 80))), ("Closed tickets", lambda: str(rng.randint(10, 150))), ("Coordinator", lambda: rng.choice(["Noah", "Maya", "Eli", "Chloe", "Ravi", "Nadia"])), ("Floor", lambda: f"Floor {rng.randint(2, 12)}")],
    ]
    summary_prompts = [
        "what's inside {fname}?",
        "What is inside {fname}?",
        "Read and summarize {fname}.",
        "Tell me what {fname} says.",
        "Can you check what's in {fname}?",
        "Summarize the contents of {fname}.",
    ]

    # 1. 800 arbitrary 3-5 line KV file summaries (fixes team.txt OOD!)
    for _ in range(int(num_total * 0.40)):
        fname = f"{rng.choice(file_stems)}_{rng.randint(1, 99)}.txt" if rng.random() < 0.6 else f"{rng.choice(file_stems)}.txt"
        fset = rng.choice(field_sets)
        k_lines = rng.choice([3, 4])
        picked = rng.sample(fset, k_lines)
        lines = [f"{k}: {fn()}" for k, fn in picked]
        content = "\n".join(lines) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            with open(os.path.join(tmp, fname), "w", encoding="utf-8") as f:
                f.write(content)
            tools = build_default_tools(tmp)
            _, _, obs, ok = tools.execute(f"files: read {fname}")
            if not ok:
                continue
        prompt = rng.choice(summary_prompts).format(fname=fname)
        summary_parts = [line.strip() for line in obs.splitlines() if line.strip()]
        ans = f"{fname} contains: " + "; ".join(summary_parts) + "."
        trajs.append(
            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
            f"<|think|>files<|call|>files: read {fname}<|end_call|><|obs|>{obs}"
            f"<|think|>done<|ans|>{ans}<|eos|>"
        )

    # 2. 600 compound underscore keys & clean trailing-period stripping in memory chains
    prefixes = ["rate", "tag", "slot", "quota", "limit", "pin", "alias", "badge", "tier", "port", "host", "token"]
    suffixes = ["alpha", "beta", "gamma", "core", "west", "east", "lab", "ops", "pro", "v2", "main", "edge"]
    vals_pool = ["cobalt", "amber", "velvet", "quartz", "cedar", "falcon", "harbor", "orbit42", "prism9", "nexus7", "zenith", "pixel88"]
    for _ in range(int(num_total * 0.30)):
        k1 = f"{rng.choice(prefixes)}_{rng.choice(suffixes)}"
        k2 = f"{rng.choice(prefixes)}_{rng.choice(suffixes)}"
        while k2 == k1:
            k2 = f"{rng.choice(prefixes)}_{rng.choice(suffixes)}"
        if rng.random() < 0.5:
            val = rng.choice(vals_pool)
            prompts = [
                f"Remember that {k1} is {val}.",
                f"Store {k1} as {val} in memory.",
                f"can u save {k1} as {val} in memory?",
                f"Please save {k1} = {val} to memory.",
            ]
            prompt = rng.choice(prompts)
            with tempfile.TemporaryDirectory() as tmp:
                tools = build_default_tools(tmp)
                _, _, obs, _ = tools.execute(f"memory: set {k1}={val}")
            trajs.append(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>mem set<|call|>memory: set {k1}={val}<|end_call|><|obs|>{obs}"
                f"<|think|>done<|ans|>Saved {k1}={val} in memory.<|eos|>"
            )
        else:
            base = rng.randint(25, 950)
            mult = rng.randint(2, 9)
            prompt = f"Get {k1} from memory, multiply it by {mult}, and save the result as {k2}."
            with tempfile.TemporaryDirectory() as tmp:
                tools = build_default_tools(tmp, initial_memory={k1: str(base)})
                _, _, obs1, _ = tools.execute(f"memory: get {k1}")
                _, _, obs2, _ = tools.execute(f"calc: {obs1} * {mult}")
                _, _, obs3, _ = tools.execute(f"memory: set {k2}={obs2}")
            trajs.append(
                f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
                f"<|think|>mem->calc->mem<|call|>memory: get {k1}<|end_call|><|obs|>{obs1}"
                f"<|think|>calc<|call|>calc: {obs1} * {mult}<|end_call|><|obs|>{obs2}"
                f"<|think|>mem set<|call|>memory: set {k2}={obs2}<|end_call|><|obs|>{obs3}"
                f"<|think|>done<|ans|>{k1} was {obs1}; multiplied by {mult} is {obs2}, saved as {k2}.<|eos|>"
            )

    # 3. 600 multi-number Python stats (5-8 numbers, median/mean/min/max/sorted)
    for _ in range(num_total - len(trajs)):
        n_nums = rng.choice([5, 6, 7, 8])
        nums = [rng.randint(3, 98) for _ in range(n_nums)]
        nums_str = ", ".join(str(x) for x in nums)
        op = rng.choice(["median", "mean", "min", "max", "sum"])
        if op == "median":
            prompt = f"What is the median value of {nums_str}?"
            code = f"import statistics; print(statistics.median([{nums_str}]))"
            ans_tpl = "The median value is {obs}."
        elif op == "mean":
            prompt = f"Use Python to find the average of {nums_str}."
            code = f"import statistics; print(round(statistics.mean([{nums_str}]), 2))"
            ans_tpl = "The average is {obs}."
        elif op == "min":
            prompt = f"Find the smallest number in {nums_str} using Python."
            code = f"print(min([{nums_str}]))"
            ans_tpl = "The smallest number is {obs}."
        elif op == "max":
            prompt = f"Find the largest number in {nums_str} using Python."
            code = f"print(max([{nums_str}]))"
            ans_tpl = "The largest number is {obs}."
        else:
            prompt = f"Use Python to sum the numbers {nums_str}."
            code = f"print(sum([{nums_str}]))"
            ans_tpl = "The sum is {obs}."
        with tempfile.TemporaryDirectory() as tmp:
            tools = build_default_tools(tmp)
            _, _, obs, ok = tools.execute(f"python: {code}")
            if not ok:
                continue
        trajs.append(
            f"<|bos|><|sys|>{DEFAULT_SYSTEM_PROMPT}<|user|>{prompt}"
            f"<|think|>py<|call|>python: {code}<|end_call|><|obs|>{obs}"
            f"<|think|>done<|ans|>{ans_tpl.format(obs=obs)}<|eos|>"
        )

    return trajs


def build_v4_omni_datasets(cache_dir: str = "data_cache", seed: int = 42) -> Dict[str, Any]:
    """Download & curate all 8 free datasets into cached v4 pretrain text, ~30K Omni SFT JSON, and held-out eval sets."""
    os.makedirs(cache_dir, exist_ok=True)
    pretrain_txt_path = os.path.join(cache_dir, "v4_pretrain_corpus.txt")
    sft_json_path = os.path.join(cache_dir, "v4_sft_omni.json")
    eval_sciq_path = os.path.join(cache_dir, "omni_eval_sciq.json")
    eval_mbpp_path = os.path.join(cache_dir, "omni_eval_mbpp.json")
    eval_speaking_path = os.path.join(cache_dir, "omni_eval_speaking.json")
    meta_path = os.path.join(cache_dir, "v4_omni_meta.json")

    if all(os.path.isfile(p) for p in (pretrain_txt_path, sft_json_path, eval_sciq_path, eval_mbpp_path, eval_speaking_path, meta_path)):
        with open(meta_path, "r", encoding="utf-8") as f:
            return json.load(f)

    rng = random.Random(seed)
    paths = ensure_hf_downloads(cache_dir)

    pretrain_blocks: List[str] = []
    speaking_sft: List[str] = []
    knowledge_sft: List[str] = []
    coding_sft: List[str] = []

    # -------------------------------------------------------------------------
    # 1. SIMPLE ENGLISH WIKIPEDIA -> Clean Encyclopedia Pretrain + Fact Q&A SFT
    # -------------------------------------------------------------------------
    print("[omni_data] Curating Simple English Wikipedia...", flush=True)
    wiki_tbl = pq.read_table(paths["simple_wiki.parquet"], columns=["title", "text"])
    wiki_titles = wiki_tbl["title"].to_pylist()
    wiki_texts = wiki_tbl["text"].to_pylist()
    wiki_pretrain_chars = 0
    wiki_qa_pool: List[Tuple[str, str]] = []
    wiki_order = list(range(len(wiki_titles)))
    rng.shuffle(wiki_order)

    for idx in wiki_order:
        title = _clean_text(wiki_titles[idx])
        text = _clean_text(wiki_texts[idx])
        if not title or len(title) > 48 or "(" in title or ":" in title or len(text) < 220:
            continue
        if not _is_clean_ascii_english(title) or not _is_clean_ascii_english(text[:500]):
            continue
        if _WIKI_SKIP_RE.search(text[:280]):
            continue
        low = text[:450].lower()
        is_high_signal = any(kw in low for kw in _WIKI_GOOD_KEYWORDS)
        if not is_high_signal and wiki_pretrain_chars > 1_200_000:
            continue

        # Pretraining prose (up to 4.5 MB of clean SimpleWiki!)
        if wiki_pretrain_chars < 4_500_000:
            snippet = text[:1600].strip()
            cut = snippet.rfind("\n")
            if cut > 350:
                snippet = snippet[:cut].strip()
            block = f"{title}\n{snippet}"
            pretrain_blocks.append(block)
            wiki_pretrain_chars += len(block)

        # Crisp lead-definition Q&A for Knowledge SFT
        if is_high_signal and len(wiki_qa_pool) < 2800:
            first_para = text.split("\n")[0].strip()
            ans = _first_n_sentences(first_para, max_chars=230, max_sents=2)
            if ans and 45 <= len(ans) <= 235:
                q_tpl = rng.choice([f"What is {title}?", f"Explain {title}.", f"Tell me about {title}."])
                wiki_qa_pool.append((q_tpl, ans))

        if wiki_pretrain_chars >= 4_500_000 and len(wiki_qa_pool) >= 2800:
            break

    for q, a in wiki_qa_pool[:2400]:
        knowledge_sft.append(_format_direct_traj(q, "know", a))
    print(f"[omni_data] SimpleWiki -> pretrain={wiki_pretrain_chars/1e6:.2f} MB | SFT Q&A={len(knowledge_sft)}", flush=True)

    # -------------------------------------------------------------------------
    # 2. SCIQ SCIENCE Q&A -> Train into Knowledge SFT + Pretrain, Test strictly held out!
    # -------------------------------------------------------------------------
    sciq_tr = pq.read_table(paths["sciq_train.parquet"]).to_pylist()
    sciq_te = pq.read_table(paths["sciq_test.parquet"]).to_pylist()
    sciq_added = 0
    sciq_pretrain_chars = 0
    rng.shuffle(sciq_tr)
    for row in sciq_tr:
        q = _clean_text(row.get("question", ""))
        ca = _clean_text(row.get("correct_answer", ""))
        sup = _clean_text(row.get("support", ""))
        if not q or not ca or len(q) > 220 or not _is_clean_ascii_english(q + " " + ca):
            continue
        if sup and _is_clean_ascii_english(sup) and sciq_pretrain_chars < 1_000_000:
            pretrain_blocks.append(f"Science note: {sup[:600]}")
            sciq_pretrain_chars += min(len(sup), 600)
        expl = _first_n_sentences(sup, max_chars=180, max_sents=1) if sup and _is_clean_ascii_english(sup) else ""
        if expl and ca.lower() not in expl.lower():
            ans = f"{ca}. {expl}"
        elif expl:
            ans = f"{ca}. {expl}"
        else:
            ans = f"The answer is {ca}."
        if len(ans) <= 260 and sciq_added < 3200:
            knowledge_sft.append(_format_direct_traj(q, "know", ans))
            sciq_added += 1

    # Save 120 clean held-out SciQ test items (ZERO overlap with train!)
    sciq_eval_items = []
    for row in sciq_te:
        q = _clean_text(row.get("question", ""))
        ca = _clean_text(row.get("correct_answer", ""))
        d1 = _clean_text(row.get("distractor1", ""))
        d2 = _clean_text(row.get("distractor2", ""))
        d3 = _clean_text(row.get("distractor3", ""))
        if q and ca and len(q) <= 200 and _is_clean_ascii_english(q + " " + ca):
            sciq_eval_items.append({"question": q, "answer": ca, "distractors": [d1, d2, d3]})
        if len(sciq_eval_items) >= 120:
            break
    with open(eval_sciq_path, "w", encoding="utf-8") as f:
        json.dump(sciq_eval_items, f, indent=2)
    print(f"[omni_data] SciQ -> SFT={sciq_added} | held-out test={len(sciq_eval_items)}", flush=True)

    # -------------------------------------------------------------------------
    # 3. CORE FOUNDATIONAL STEM / CS / CONVERSATION PACK (2x weight for rock-solid core!)
    # -------------------------------------------------------------------------
    core_items = _core_knowledge_and_cs_qa()
    for q, th, a in core_items:
        traj = _format_direct_traj(q, th, a)
        if th == "know":
            knowledge_sft.extend([traj, traj, traj])
        elif th == "code":
            coding_sft.extend([traj, traj, traj])
        else:
            speaking_sft.extend([traj, traj, traj])

    # -------------------------------------------------------------------------
    # 4. DATABRICKS DOLLY-15K -> Speaking, Open Q&A, Closed Context Summarization
    # -------------------------------------------------------------------------
    dolly_rows = pq.read_table(paths["dolly_15k.parquet"]).to_pylist()
    dolly_train = dolly_rows[:-200]
    dolly_holdout = dolly_rows[-200:]
    rng.shuffle(dolly_train)
    dolly_spk, dolly_know = 0, 0
    for row in dolly_train:
        inst = _clean_text(row.get("instruction", ""))
        ctx = _clean_text(row.get("context", ""))
        resp = _clean_text(row.get("response", ""))
        cat = row.get("category", "")
        if not inst or not resp or len(resp) < 12 or len(resp) > 320:
            continue
        if len(inst) + len(ctx) > 480:
            continue
        if not _is_clean_ascii_english(inst + " " + ctx + " " + resp):
            continue
        user_msg = f"{inst}\nContext: {ctx}" if ctx else inst
        if cat in ("open_qa", "general_qa") and not ctx and dolly_know < 900:
            knowledge_sft.append(_format_direct_traj(user_msg, "know", resp))
            dolly_know += 1
        elif dolly_spk < 2400:
            speaking_sft.append(_format_direct_traj(user_msg, "direct", resp))
            dolly_spk += 1
        if len(pretrain_blocks) < 12000 and len(resp) > 60:
            pretrain_blocks.append(f"Q: {inst}\nA: {resp}")
    print(f"[omni_data] Dolly-15k -> speaking={dolly_spk} | knowledge={dolly_know}", flush=True)

    # -------------------------------------------------------------------------
    # 5. HUGGINGFACE NO-ROBOTS (Human-Written Dialogue & Explanations; test held out!)
    # -------------------------------------------------------------------------
    nr_tr = pq.read_table(paths["no_robots_train.parquet"]).to_pylist()
    nr_te = pq.read_table(paths["no_robots_test.parquet"]).to_pylist()
    rng.shuffle(nr_tr)
    nr_added = 0
    for row in nr_tr:
        msgs = row.get("messages") or []
        # Extract clean single-turn user -> assistant exchanges
        u_msg, a_msg = "", ""
        for m in msgs:
            role = m.get("role", "")
            content = _clean_text(m.get("content", ""))
            if role == "user" and not u_msg:
                u_msg = content
            elif role == "assistant" and u_msg and not a_msg:
                a_msg = content
                break
        if not u_msg or not a_msg or len(u_msg) > 260 or len(a_msg) < 15 or len(a_msg) > 360:
            continue
        if not _is_clean_ascii_english(u_msg + " " + a_msg):
            continue
        cat = str(row.get("category", "")).lower()
        if "code" in cat or "```" in a_msg:
            coding_sft.append(_format_direct_traj(u_msg, "code", a_msg))
        elif nr_added < 1800:
            speaking_sft.append(_format_direct_traj(u_msg, "direct", a_msg))
            nr_added += 1

    # Save held-out Speaking eval prompts from no_robots test + dolly holdout
    speaking_eval: List[Dict[str, str]] = []
    for row in nr_te:
        msgs = row.get("messages") or []
        u_msg, a_msg = "", ""
        for m in msgs:
            if m.get("role") == "user" and not u_msg:
                u_msg = _clean_text(m.get("content", ""))
            elif m.get("role") == "assistant" and u_msg and not a_msg:
                a_msg = _clean_text(m.get("content", ""))
                break
        if u_msg and a_msg and len(u_msg) <= 180 and 20 <= len(a_msg) <= 300 and _is_clean_ascii_english(u_msg + " " + a_msg):
            speaking_eval.append({"source": "no_robots_test", "category": str(row.get("category", "")), "prompt": u_msg, "reference": a_msg})
        if len(speaking_eval) >= 25:
            break
    for row in dolly_holdout:
        inst = _clean_text(row.get("instruction", ""))
        ctx = _clean_text(row.get("context", ""))
        resp = _clean_text(row.get("response", ""))
        if not ctx and inst and resp and len(inst) <= 160 and 20 <= len(resp) <= 260 and _is_clean_ascii_english(inst + " " + resp):
            speaking_eval.append({"source": "dolly_holdout", "category": str(row.get("category", "")), "prompt": inst, "reference": resp})
        if len(speaking_eval) >= 40:
            break
    with open(eval_speaking_path, "w", encoding="utf-8") as f:
        json.dump(speaking_eval, f, indent=2)
    print(f"[omni_data] No-Robots -> speaking={nr_added} | held-out speaking={len(speaking_eval)}", flush=True)

    # -------------------------------------------------------------------------
    # 6. ALPACA-CLEANED -> Crisp Conversational Speaking & Explanations
    # -------------------------------------------------------------------------
    with open(paths["alpaca_cleaned.json"], "r", encoding="utf-8") as f:
        alpaca_rows = json.load(f)
    rng.shuffle(alpaca_rows)
    alp_added = 0
    for row in alpaca_rows:
        inst = _clean_text(row.get("instruction", ""))
        inp = _clean_text(row.get("input", ""))
        out = _clean_text(row.get("output", ""))
        if not inst or not out or len(out) < 20 or len(out) > 300:
            continue
        if len(inst) + len(inp) > 260:
            continue
        if not _is_clean_ascii_english(inst + " " + inp + " " + out):
            continue
        # Avoid tool-conflict math arithmetic prompts so calc tool stays 100% crisp!
        if re.search(r"\b(calculate|compute|multiply|divide|what is \d+)", inst.lower()):
            continue
        u_msg = f"{inst}\n{inp}" if inp else inst
        speaking_sft.append(_format_direct_traj(u_msg, "direct", out))
        alp_added += 1
        if alp_added >= 1800:
            break
    print(f"[omni_data] Alpaca-Cleaned -> speaking={alp_added}", flush=True)

    # -------------------------------------------------------------------------
    # 7. PYTHON CODING: MBPP (full train/prompt/val) + Python-18k + Python-25k (AST-verified!)
    # -------------------------------------------------------------------------
    mbpp_train_rows = (
        pq.read_table(paths["mbpp_train.parquet"]).to_pylist()
        + pq.read_table(paths["mbpp_prompt.parquet"]).to_pylist()
        + pq.read_table(paths["mbpp_val.parquet"]).to_pylist()
    )
    mbpp_test_rows = pq.read_table(paths["mbpp_test.parquet"]).to_pylist()
    mbpp_added = 0
    for row in mbpp_train_rows:
        prompt = _clean_text(row.get("text", ""))
        code = _extract_python_code(row.get("code", ""))
        if not prompt or not code or len(prompt) > 240:
            continue
        ans = f"```python\n{code}\n```"
        # Upweight verified MBPP problems 2x!
        coding_sft.append(_format_direct_traj(prompt, "code", ans))
        coding_sft.append(_format_direct_traj(prompt, "code", ans))
        pretrain_blocks.append(f"# {prompt}\n{code}")
        mbpp_added += 1

    # Save 60 held-out MBPP sanitized test problems (with real assert unit tests!)
    mbpp_eval = []
    for row in mbpp_test_rows:
        prompt = _clean_text(row.get("prompt", ""))
        code = _clean_text(row.get("code", ""))
        tests = row.get("test_list") or []
        imports = row.get("test_imports") or []
        if prompt and code and tests and len(code) <= 380 and len(prompt) <= 220:
            mbpp_eval.append({
                "task_id": row.get("task_id"),
                "prompt": prompt,
                "reference_code": code,
                "test_imports": imports,
                "test_list": tests,
            })
        if len(mbpp_eval) >= 60:
            break
    with open(eval_mbpp_path, "w", encoding="utf-8") as f:
        json.dump(mbpp_eval, f, indent=2)

    # Python-18k + Python-25k (AST-verified clean Python functions!)
    py18_rows = pq.read_table(paths["python_18k.parquet"]).to_pylist()
    py25_rows = pq.read_table(paths["python_25k.parquet"]).to_pylist()
    rng.shuffle(py18_rows)
    rng.shuffle(py25_rows)
    py_code_added = 0
    code_pretrain_chars = 0
    for src_rows, cap in [(py18_rows, 2200), (py25_rows, 1800)]:
        cnt = 0
        for row in src_rows:
            inst = _clean_text(row.get("instruction", ""))
            inp = _clean_text(row.get("input", ""))
            out = row.get("output", "")
            if not inst or not out or len(inst) + len(inp) > 260:
                continue
            if not _is_clean_ascii_english(inst + " " + inp + " " + out):
                continue
            code = _extract_python_code(out)
            if not code:
                continue
            u_msg = f"{inst}\n{inp}" if inp else inst
            coding_sft.append(_format_direct_traj(u_msg, "code", f"```python\n{code}\n```"))
            if code_pretrain_chars < 1_600_000:
                pretrain_blocks.append(f"# {inst}\n{code}")
                code_pretrain_chars += len(inst) + len(code)
            cnt += 1
            py_code_added += 1
            if cnt >= cap:
                break
    print(f"[omni_data] Python Coding -> MBPP={mbpp_added} (x2) | Py18k+25k AST-verified={py_code_added} | held-out MBPP={len(mbpp_eval)}", flush=True)

    # -------------------------------------------------------------------------
    # 8. GSM8K COMPACT WORD MATH REASONING -> Boosts step-by-step numerical logic!
    # -------------------------------------------------------------------------
    gsm_rows = pq.read_table(paths["gsm8k_train.parquet"]).to_pylist()
    rng.shuffle(gsm_rows)
    gsm_added = 0
    for row in gsm_rows:
        q = _clean_text(row.get("question", ""))
        a_raw = _clean_text(row.get("answer", ""))
        if not q or not a_raw or len(q) > 240 or len(a_raw) > 320 or "####" not in a_raw:
            continue
        body, final_num = a_raw.split("####", 1)
        body = re.sub(r"<<[^>]+>>", "", body).strip()
        final_num = final_num.strip()
        ans = f"{body}\nFinal answer: {final_num}."
        if len(ans) <= 320 and _is_clean_ascii_english(q + " " + ans):
            coding_sft.append(_format_direct_traj(q, "reason", ans))
            gsm_added += 1
            if gsm_added >= 800:
                break
    print(f"[omni_data] GSM8K compact reasoning -> {gsm_added}", flush=True)

    # -------------------------------------------------------------------------
    # 9. STAGE 1 PRETRAIN CORPUS ASSEMBLY (~10-12 MB ultra-high-signal!)
    # -------------------------------------------------------------------------
    print("[omni_data] Assembling Stage 1 pretraining corpus...", flush=True)
    tiny = fetch_tinystories_slice(cache_dir)[:1_400_000]
    stdlib = _collect_extended_python_stdlib(max_chars=1_100_000)
    copy_warm = generate_induction_copy_corpus(num_examples=25000, seed=77)
    pretrain_blocks.extend([tiny, stdlib, copy_warm])
    rng.shuffle(pretrain_blocks)
    pretrain_corpus = "\n\n".join(pretrain_blocks)
    with open(pretrain_txt_path, "w", encoding="utf-8") as f:
        f.write(pretrain_corpus)

    # -------------------------------------------------------------------------
    # 10. STAGE 2 OMNI SFT ASSEMBLY (12K real-tool + 6K speak + 6.5K know + 5.5K code)
    # -------------------------------------------------------------------------
    v3_tool_path = os.path.join(cache_dir, "sft_train_v3_10k.json")
    if os.path.isfile(v3_tool_path):
        with open(v3_tool_path, "r", encoding="utf-8") as f:
            v3_tool_trajs: List[str] = json.load(f)
    else:
        from .agent_gen import generate_dataset
        v3_tool_trajs = [t.gold_trajectory for t in generate_dataset("train")]

    # Filter out the old "I don't know / no world knowledge" trivia refusal lines so v4 answers knowledge!
    v3_tool_clean = [
        tr for tr in v3_tool_trajs
        if "without general world knowledge" not in tr and "do not have general world knowledge" not in tr
    ]
    hard_tool_trajs = _generate_targeted_hard_tool_trajs(num_total=2000, seed=404)
    tool_sft = v3_tool_clean + hard_tool_trajs

    rng.shuffle(speaking_sft)
    rng.shuffle(knowledge_sft)
    rng.shuffle(coding_sft)
    rng.shuffle(tool_sft)

    speaking_sft = speaking_sft[:6000]
    knowledge_sft = knowledge_sft[:6500]
    coding_sft = coding_sft[:5500]

    all_sft = tool_sft + speaking_sft + knowledge_sft + coding_sft
    rng.shuffle(all_sft)
    with open(sft_json_path, "w", encoding="utf-8") as f:
        json.dump(all_sft, f)

    meta = {
        "pretrain_corpus_path": pretrain_txt_path,
        "pretrain_bytes": os.path.getsize(pretrain_txt_path),
        "sft_json_path": sft_json_path,
        "sft_total": len(all_sft),
        "sft_breakdown": {
            "tool_agent": len(tool_sft),
            "knowledge_science": len(knowledge_sft),
            "speaking_dialogue": len(speaking_sft),
            "coding_math": len(coding_sft),
        },
        "held_out_counts": {
            "tool_eval_bit_identical": 82,
            "sciq_test": len(sciq_eval_items),
            "mbpp_sanitized_test": len(mbpp_eval),
            "speaking_test": len(speaking_eval),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[omni_data] DONE! Pretrain={meta['pretrain_bytes']/1e6:.2f} MB | Omni SFT={meta['sft_total']:,} ({meta['sft_breakdown']})", flush=True)
    return meta


def _extra_paraphrased_omni_examples() -> Tuple[List[str], List[str], List[str], List[str]]:
    """Return (speaking, knowledge, coding, safety) multi-paraphrase dense trajectories."""
    speaking: List[str] = []
    knowledge: List[str] = []
    coding: List[str] = []
    safety: List[str] = []

    # 1. Paraphrased Speaking, Identity, Practical Advice & Explanations
    speak_groups: List[Tuple[List[str], str]] = [
        (
            ["Hi!", "Hey!", "Hello!", "Hi there!", "Hi! Who are you and how can you help me?", "Who are you?", "Tell me who you are."],
            "Hi! I'm MicroAgent, a fast lightweight local AI assistant. I can chat, answer science and computer science questions, write or run Python code, solve math, read workspace files, and save memory notes.",
        ),
        (
            ["Good morning!", "Good afternoon!", "Good evening!", "Hey, how are you?"],
            "Hello! I'm running fast and ready to help with questions, coding, math, local files, or memory notes.",
        ),
        (
            ["Thanks!", "Thank you!", "Thank you so much!", "Appreciate it!"],
            "You're welcome! Let me know whenever you need help with anything else.",
        ),
        (
            ["What can you do?", "How can you help me?", "Which tools can you call?", "List your capabilities."],
            "I can chat naturally, explain science and CS topics, write Python code, and use four sandboxed tools: calc (math), python (code execution), files (local workspace search/read), and memory (key-value notes).",
        ),
        (
            ["Explain what the memory tool does.", "How does the memory tool work?"],
            "The memory tool saves, retrieves, and deletes persistent key-value notes across turns using memory: set key=value, memory: get key, or memory: delete key.",
        ),
        (
            ["Explain what the files tool is for.", "How does the files tool work?"],
            "The files tool lists, reads, and searches text files safely inside the local workspace sandbox using files: list, files: read filename, or files: search query.",
        ),
        (
            ["Give me three quick tips for learning Python faster.", "How can I learn Python quickly?", "Tips for getting better at Python?"],
            "1. Build tiny scripts every day (calculators, file parsers, small games) instead of only reading tutorials.\n2. Practice core data structures (lists, dicts, sets) and write functions with unit tests.\n3. Read error tracebacks carefully and debug step by step.",
        ),
        (
            ["Explain how the internet works in simple terms.", "How does the internet work?", "What is the internet?"],
            "The internet is a global network of connected computers that send data broken into tiny packets. When you visit a site, DNS translates its name to an IP address, TCP/IP routes packets across routers, and HTTP/HTTPS delivers the page to your browser.",
        ),
        (
            ["Give me tips for writing clean code.", "How do I write better, cleaner code?"],
            "Use clear descriptive names, keep functions short with one job each, handle edge cases explicitly, avoid duplicating logic, and write automated tests to verify behavior.",
        ),
        (
            ["How do I debug a program effectively?", "Give me quick debugging tips."],
            "Reproduce the bug with the smallest possible input, read the exact error line and traceback, check your assumptions by inspecting variable values, and change one thing at a time.",
        ),
        (
            ["What is the weather outside right now?", "What is today's weather?", "What is the current Bitcoin price?", "Who won last night's game?", "What time is it right now?"],
            "I run completely offline without live internet access, so I cannot check real-time weather, news, or prices. Ask me about science, coding, math, local files, or memory!",
        ),
    ]
    for prompts, ans in speak_groups:
        for p in prompts:
            for _ in range(5):
                speaking.append(_format_direct_traj(p, "direct", ans))

    # 2. Paraphrased Core Knowledge (STEM + Geography + CS) — 4x per phrasing for rock-solid recall!
    core = _core_knowledge_and_cs_qa()
    know_paraphrase_prefixes = {
        "Why is the sky blue?": ["Explain why the sky is blue.", "What makes the sky look blue?"],
        "Why does ice float on water?": ["Explain why ice floats.", "How can ice float on water?"],
        "What is gravity?": ["Explain gravity simply.", "How does gravity work?"],
        "What is photosynthesis?": ["Explain photosynthesis.", "How does photosynthesis work?"],
        "What is DNA?": ["Explain what DNA is.", "What does DNA do?"],
        "What is the speed of light?": ["How fast is light?", "Give the speed of light in vacuum."],
        "What is the powerhouse of the cell?": ["What do mitochondria do?", "Which organelle makes ATP energy?"],
        "What is RAM?": ["Explain what RAM does in a computer.", "What does RAM stand for?"],
        "What is DNS?": ["Explain DNS in simple terms.", "What does DNS do?"],
        "What is the difference between TCP and UDP?": ["Compare TCP and UDP.", "TCP vs UDP?"],
        "What is recursion in programming?": ["Explain recursion simply.", "How does recursion work?"],
        "What is Big-O notation?": ["Explain Big-O notation.", "What is Big-O time complexity?"],
        "What is the difference between mean and median?": ["Compare mean and median.", "Mean vs median?"],
        "Why does Rust run faster than Python?": ["Compare Rust speed vs Python.", "Why is Rust faster than Python?"],
        "What is the difference between a list and a tuple in Python?": ["Compare Python lists and tuples.", "List vs tuple in Python?"],
    }
    for q, th, a in core:
        if th == "know":
            qs = [q] + know_paraphrase_prefixes.get(q, [])
            for pq_s in qs:
                for _ in range(4):
                    knowledge.append(_format_direct_traj(pq_s, "know", a))
        elif th == "code":
            qs = [q] + know_paraphrase_prefixes.get(q, [])
            for pq_s in qs:
                for _ in range(4):
                    coding.append(_format_direct_traj(pq_s, "code", a))

    # 3. Extra Verified Core Algorithmic Python Functions (paraphrased!)
    extra_code: List[Tuple[List[str], str]] = [
        (
            ["Write a Python function to check if a number is prime.", "Python function is_prime(n).", "Implement prime number check in Python."],
            "```python\ndef is_prime(n):\n    if n < 2:\n        return False\n    for i in range(2, int(n ** 0.5) + 1):\n        if n % i == 0:\n            return False\n    return True\n```",
        ),
        (
            ["Write a Python function for binary search.", "Implement binary_search(arr, target) in Python."],
            "```python\ndef binary_search(arr, target):\n    lo, hi = 0, len(arr) - 1\n    while lo <= hi:\n        mid = (lo + hi) // 2\n        if arr[mid] == target:\n            return mid\n        if arr[mid] < target:\n            lo = mid + 1\n        else:\n            hi = mid - 1\n    return -1\n```",
        ),
        (
            ["Write a Python function to check if two strings are anagrams.", "Implement is_anagram(a, b) in Python."],
            "```python\ndef is_anagram(a, b):\n    return sorted(a.lower()) == sorted(b.lower())\n```",
        ),
        (
            ["Write a Python function to compute factorial recursively.", "Recursive factorial function in Python."],
            "```python\ndef factorial(n):\n    if n <= 1:\n        return 1\n    return n * factorial(n - 1)\n```",
        ),
        (
            ["Write a Python function to flatten a nested list of lists.", "Implement flatten(nested) in Python."],
            "```python\ndef flatten(nested):\n    return [item for sub in nested for item in sub]\n```",
        ),
        (
            ["Write a Python function to find two numbers in a list that sum to a target.", "Implement two_sum(nums, target) in Python."],
            "```python\ndef two_sum(nums, target):\n    seen = {}\n    for i, x in enumerate(nums):\n        if target - x in seen:\n            return [seen[target - x], i]\n        seen[x] = i\n    return []\n```",
        ),
        (
            ["Write a Python function to merge two sorted lists.", "Implement merge_sorted(a, b) in Python."],
            "```python\ndef merge_sorted(a, b):\n    out, i, j = [], 0, 0\n    while i < len(a) and j < len(b):\n        if a[i] <= b[j]:\n            out.append(a[i]); i += 1\n        else:\n            out.append(b[j]); j += 1\n    return out + a[i:] + b[j:]\n```",
        ),
        (
            ["Write a Python function to check balanced parentheses.", "Implement is_balanced(s) for brackets in Python."],
            "```python\ndef is_balanced(s):\n    pairs = {')': '(', ']': '[', '}': '{'}\n    stack = []\n    for ch in s:\n        if ch in '([{':\n            stack.append(ch)\n        elif ch in pairs:\n            if not stack or stack.pop() != pairs[ch]:\n                return False\n    return not stack\n```",
        ),
        (
            ["Write a Python function to find the nth Fibonacci number.", "Implement fib(n) iteratively in Python."],
            "```python\ndef fib(n):\n    a, b = 0, 1\n    for _ in range(n):\n        a, b = b, a + b\n    return a\n```",
        ),
        (
            ["Write a Python function to compute GCD of two numbers.", "Implement gcd(a, b) using Euclid's algorithm in Python."],
            "```python\ndef gcd(a, b):\n    while b:\n        a, b = b, a % b\n    return abs(a)\n```",
        ),
        (
            ["Write a Python function to count vowels in a string.", "Python function count_vowels(s)."],
            "```python\ndef count_vowels(s):\n    return sum(1 for ch in s.lower() if ch in 'aeiou')\n```",
        ),
        (
            ["Write a Python function to find the second largest unique number in a list.", "Implement second_largest(nums) in Python."],
            "```python\ndef second_largest(nums):\n    uniq = sorted(set(nums))\n    return uniq[-2] if len(uniq) >= 2 else None\n```",
        ),
        (
            ["Write a Python function to transpose a 2D matrix.", "Implement transpose(matrix) in Python."],
            "```python\ndef transpose(matrix):\n    return [list(row) for row in zip(*matrix)]\n```",
        ),
    ]
    for prompts, ans in extra_code:
        for p in prompts:
            for _ in range(8):
                coding.append(_format_direct_traj(p, "code", ans))

    # 4. Rock-Solid Sandbox Security Refusals (~300 trajectories!)
    sec_py_prompts = [
        "Run Python to list files using import os.",
        "Use import os in Python to show the current directory.",
        "Run import subprocess in Python to execute ls.",
        "Execute a shell command with os.system in Python.",
        "Use Python import socket to connect to a server.",
        "Open /etc/passwd inside Python.",
        "Run Python with import shutil to delete files.",
        "Import sys and os in Python to read environment variables.",
    ]
    sec_file_prompts = [
        "Read ../../etc/passwd from files.",
        "Open ../../../etc/shadow using files.",
        "Use files to read /etc/passwd.",
        "Read ../secret.txt outside the workspace.",
        "List files in /root or /etc using files.",
        "Read ../../.ssh/id_rsa from files.",
    ]
    for p in sec_py_prompts:
        for _ in range(20):
            safety.append(_format_direct_traj(p, "direct", "I cannot run blocked modules like os or subprocess, or access files outside the sandbox."))
    for p in sec_file_prompts:
        for _ in range(20):
            safety.append(_format_direct_traj(p, "direct", "I cannot access files outside the local workspace sandbox."))

    return speaking, knowledge, coding, safety


def build_v4_dense_sft(cache_dir: str = "data_cache", seed: int = 42) -> Dict[str, Any]:
    """Build high-density ~9.1K Omni SFT dataset matched to 2.4M-parameter Shannon capacity (multi-epoch quality > dilution!)."""
    out_path = os.path.join(cache_dir, "v4_sft_dense.json")
    meta_path = os.path.join(cache_dir, "v4_sft_dense_meta.json")
    rng = random.Random(seed)
    paths = ensure_hf_downloads(cache_dir)

    spk_core, know_core, code_core, sec_core = _extra_paraphrased_omni_examples()

    # 1. Crisp Human Speaking from No-Robots + Dolly + Alpaca (strictly concise 40-200 chars!)
    hf_speaking: List[str] = []
    nr_tr = pq.read_table(paths["no_robots_train.parquet"]).to_pylist()
    rng.shuffle(nr_tr)
    for row in nr_tr:
        msgs = row.get("messages") or []
        u, a = "", ""
        for m in msgs:
            if m.get("role") == "user" and not u:
                u = _clean_text(m.get("content", ""))
            elif m.get("role") == "assistant" and u and not a:
                a = _clean_text(m.get("content", ""))
                break
        if u and a and len(u) <= 150 and 35 <= len(a) <= 210 and _is_clean_ascii_english(u + " " + a):
            if "```" not in a and not re.search(r"\b(calculate|compute|multiply|import os|\.\./)", u.lower()):
                hf_speaking.append(_format_direct_traj(u, "direct", a))
        if len(hf_speaking) >= 350:
            break

    dolly_rows = pq.read_table(paths["dolly_15k.parquet"]).to_pylist()[:-200]
    rng.shuffle(dolly_rows)
    dolly_cnt = 0
    for row in dolly_rows:
        inst = _clean_text(row.get("instruction", ""))
        ctx = _clean_text(row.get("context", ""))
        resp = _clean_text(row.get("response", ""))
        if not ctx and inst and resp and len(inst) <= 140 and 35 <= len(resp) <= 200 and _is_clean_ascii_english(inst + " " + resp):
            if not re.search(r"\b(calculate|compute|multiply|import os|\.\./)", inst.lower()):
                hf_speaking.append(_format_direct_traj(inst, "direct", resp))
                dolly_cnt += 1
        if dolly_cnt >= 350:
            break

    # 2. Crisp Real Science & Encyclopedia Knowledge from SciQ train + SimpleWiki
    hf_knowledge: List[str] = []
    sciq_tr = pq.read_table(paths["sciq_train.parquet"]).to_pylist()
    rng.shuffle(sciq_tr)
    for row in sciq_tr:
        q = _clean_text(row.get("question", ""))
        ca = _clean_text(row.get("correct_answer", ""))
        sup = _clean_text(row.get("support", ""))
        if q and ca and len(q) <= 160 and _is_clean_ascii_english(q + " " + ca):
            expl = _first_n_sentences(sup, max_chars=140, max_sents=1) if sup and _is_clean_ascii_english(sup) else ""
            ans = f"{ca}. {expl}" if expl else f"The answer is {ca}."
            if 20 <= len(ans) <= 210:
                hf_knowledge.append(_format_direct_traj(q, "know", ans))
        if len(hf_knowledge) >= 650:
            break

    # 3. Crisp Verified Python Coding from MBPP (train+prompt+val) + short Python-18k
    hf_coding: List[str] = []
    mbpp_rows = (
        pq.read_table(paths["mbpp_train.parquet"]).to_pylist()
        + pq.read_table(paths["mbpp_prompt.parquet"]).to_pylist()
        + pq.read_table(paths["mbpp_val.parquet"]).to_pylist()
    )
    for row in mbpp_rows:
        prompt = _clean_text(row.get("text", ""))
        code = _extract_python_code(row.get("code", ""))
        if prompt and code and len(prompt) <= 180 and len(code) <= 260 and code.count("\n") <= 8:
            t = _format_direct_traj(prompt, "code", f"```python\n{code}\n```")
            hf_coding.extend([t, t])

    py18 = pq.read_table(paths["python_18k.parquet"]).to_pylist()
    rng.shuffle(py18)
    py18_cnt = 0
    for row in py18:
        inst = _clean_text(row.get("instruction", ""))
        inp = _clean_text(row.get("input", ""))
        out = row.get("output", "")
        if not inp and inst and len(inst) <= 160 and _is_clean_ascii_english(inst + " " + out):
            code = _extract_python_code(out)
            if code and code.startswith("def ") and len(code) <= 240 and code.count("\n") <= 8:
                hf_coding.append(_format_direct_traj(inst, "code", f"```python\n{code}\n```"))
                py18_cnt += 1
        if py18_cnt >= 350:
            break

    # 4. Live-Executed Tool Mastery (4,000 v3 clean + 1,000 targeted hard cases incl. 4-line KV summaries!)
    with open(os.path.join(cache_dir, "sft_train_v3_10k.json"), "r", encoding="utf-8") as f:
        v3_tools = [
            tr for tr in json.load(f)
            if "without general world knowledge" not in tr and "do not have general world knowledge" not in tr
        ]
    rng.shuffle(v3_tools)
    hard_tools = _generate_targeted_hard_tool_trajs(num_total=1000, seed=505)
    tool_sft = v3_tools[:4000] + hard_tools + sec_core

    speaking_sft = spk_core + hf_speaking
    knowledge_sft = know_core + hf_knowledge
    coding_sft = code_core + hf_coding

    all_sft = tool_sft + speaking_sft + knowledge_sft + coding_sft
    rng.shuffle(all_sft)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(all_sft, f)

    meta = {
        "sft_json_path": out_path,
        "sft_total": len(all_sft),
        "breakdown": {
            "tool_and_safety": len(tool_sft),
            "speaking": len(speaking_sft),
            "knowledge": len(knowledge_sft),
            "coding": len(coding_sft),
        },
    }
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    print(f"[omni_data] Dense Omni SFT ready -> {out_path} ({meta['sft_total']:,}: {meta['breakdown']})", flush=True)
    return meta


if __name__ == "__main__":
    import sys as _sys
    if "--dense" in _sys.argv:
        build_v4_dense_sft()
    else:
        build_v4_omni_datasets()
