//! Finite-State Machine (FSM) Constrained Decoder with Tool-Prefix Trie and Forced-Token Fast-Forward.

use std::collections::BTreeMap;

use crate::tokenizer::ByteBPETokenizer;

#[derive(Clone, Default)]
struct TrieNode {
    children: BTreeMap<usize, TrieNode>,
    is_terminal: bool,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum FsmState {
    Start,
    InThink,
    CallPrefix,
    InCallArgs,
    InAns,
    DoneCall,
    DoneAns,
}

pub struct AgentFSM {
    pub vocab_size: usize,
    pub max_tool_calls: usize,
    pub max_think_tokens: usize,
    pub max_call_tokens: usize,
    pub max_ans_tokens: usize,
    pub special_count: usize,
    pub domain_start: usize,
    pub domain_end: usize,

    pub eos_id: usize,
    pub think_id: usize,
    pub call_id: usize,
    pub end_call_id: usize,
    pub ans_id: usize,

    prefix_root: TrieNode,
    prefix_path: Vec<usize>,

    pub state: FsmState,
    pub calls_used: usize,
    pub think_len: usize,
    pub arg_len: usize,
    pub ans_len: usize,
    pub has_thought: bool,
}

impl AgentFSM {
    pub fn new(tok: &ByteBPETokenizer, tool_names: &[&str], max_tool_calls: usize) -> Self {
        let mut root = TrieNode::default();
        for &name in tool_names {
            let prefix = format!("{}:", name);
            let ids = tok.encode(&prefix, false);
            let mut node = &mut root;
            for tid in ids {
                node = node.children.entry(tid).or_default();
            }
            node.is_terminal = true;
        }
        let mut dom_start = tok.byte_offset;
        let mut dom_end = tok.byte_offset;
        for (i, s) in tok.special_tokens.iter().enumerate() {
            if s.starts_with("<|dom:") {
                if dom_start == tok.byte_offset {
                    dom_start = i;
                }
                dom_end = i + 1;
            }
        }
        Self {
            vocab_size: tok.vocab_size,
            max_tool_calls,
            max_think_tokens: 36,
            max_call_tokens: 128,
            max_ans_tokens: 420,
            special_count: tok.byte_offset,
            domain_start: dom_start,
            domain_end: dom_end,
            eos_id: tok.token_id("<|eos|>"),
            think_id: tok.token_id("<|think|>"),
            call_id: tok.token_id("<|call|>"),
            end_call_id: tok.token_id("<|end_call|>"),
            ans_id: tok.token_id("<|ans|>"),
            prefix_root: root,
            prefix_path: Vec::new(),
            state: FsmState::Start,
            calls_used: 0,
            think_len: 0,
            arg_len: 0,
            ans_len: 0,
            has_thought: false,
        }
    }

    pub fn reset_turn(&mut self) {
        self.state = FsmState::Start;
        self.calls_used = 0;
        self.think_len = 0;
        self.arg_len = 0;
        self.ans_len = 0;
        self.has_thought = false;
        self.prefix_path.clear();
    }

    pub fn on_observation_injected(&mut self) {
        self.state = FsmState::Start;
        self.think_len = 0;
        self.arg_len = 0;
        self.has_thought = false;
        self.prefix_path.clear();
    }

    fn current_trie_node(&self) -> &TrieNode {
        let mut node = &self.prefix_root;
        for &tid in &self.prefix_path {
            node = &node.children[&tid];
        }
        node
    }

    pub fn forced_tokens(&self) -> Vec<usize> {
        let mut out = Vec::new();
        match self.state {
            FsmState::CallPrefix => {
                let mut node = self.current_trie_node();
                while !node.is_terminal && node.children.len() == 1 {
                    let (&tid, next) = node.children.iter().next().unwrap();
                    out.push(tid);
                    node = next;
                }
            }
            FsmState::InThink if self.think_len >= self.max_think_tokens => {
                if self.calls_used >= self.max_tool_calls {
                    out.push(self.ans_id);
                }
            }
            FsmState::InCallArgs if self.arg_len >= self.max_call_tokens => {
                out.push(self.end_call_id);
            }
            FsmState::InAns if self.ans_len >= self.max_ans_tokens => {
                out.push(self.eos_id);
            }
            _ => {}
        }
        out
    }

    #[inline(always)]
    pub fn is_allowed(&self, tid: usize) -> bool {
        match self.state {
            FsmState::Start => {
                (tid == self.think_id && !self.has_thought)
                    || (tid == self.call_id && self.calls_used < self.max_tool_calls)
                    || tid == self.ans_id
            }
            FsmState::InThink => {
                if self.think_len >= self.max_think_tokens {
                    (tid == self.call_id && self.calls_used < self.max_tool_calls)
                        || tid == self.ans_id
                } else {
                    tid >= self.special_count
                        || (self.think_len == 0 && tid >= self.domain_start && tid < self.domain_end)
                        || (self.think_len >= 1
                            && ((tid == self.call_id && self.calls_used < self.max_tool_calls)
                                || tid == self.ans_id))
                }
            }
            FsmState::CallPrefix => self.current_trie_node().children.contains_key(&tid),
            FsmState::InCallArgs => {
                if self.arg_len >= self.max_call_tokens {
                    tid == self.end_call_id
                } else {
                    tid >= self.special_count || (self.arg_len >= 1 && tid == self.end_call_id)
                }
            }
            FsmState::InAns => {
                if self.ans_len >= self.max_ans_tokens {
                    tid == self.eos_id
                } else {
                    tid >= self.special_count || (self.ans_len >= 1 && tid == self.eos_id)
                }
            }
            FsmState::DoneCall | FsmState::DoneAns => tid == self.eos_id,
        }
    }

    pub fn advance(&mut self, tid: usize) -> FsmState {
        match self.state {
            FsmState::Start => {
                if tid == self.think_id {
                    self.state = FsmState::InThink;
                    self.think_len = 0;
                    self.has_thought = true;
                } else if tid == self.call_id {
                    self.state = FsmState::CallPrefix;
                    self.prefix_path.clear();
                } else if tid == self.ans_id {
                    self.state = FsmState::InAns;
                    self.ans_len = 0;
                }
            }
            FsmState::InThink => {
                if tid == self.call_id {
                    self.state = FsmState::CallPrefix;
                    self.prefix_path.clear();
                } else if tid == self.ans_id {
                    self.state = FsmState::InAns;
                    self.ans_len = 0;
                } else {
                    self.think_len += 1;
                }
            }
            FsmState::CallPrefix => {
                let is_child = self.current_trie_node().children.contains_key(&tid);
                if is_child {
                    self.prefix_path.push(tid);
                    if self.current_trie_node().is_terminal {
                        self.state = FsmState::InCallArgs;
                        self.arg_len = 0;
                    }
                }
            }
            FsmState::InCallArgs => {
                if tid == self.end_call_id {
                    self.calls_used += 1;
                    self.state = FsmState::DoneCall;
                } else {
                    self.arg_len += 1;
                }
            }
            FsmState::InAns => {
                if tid == self.eos_id {
                    self.state = FsmState::DoneAns;
                } else {
                    self.ans_len += 1;
                }
            }
            FsmState::DoneCall | FsmState::DoneAns => {}
        }
        self.state
    }
}
