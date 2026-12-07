//! Pure-Rust Byte-Level BPE tokenizer matching Python's canonical space-free single-digit tokenizer bit-for-bit.

use std::collections::HashMap;

pub const ASCII_BASE_LEN: usize = 97;

fn ascii_base_bytes() -> Vec<u8> {
    let mut v = Vec::with_capacity(ASCII_BASE_LEN);
    v.push(9u8);  // '\t'
    v.push(10u8); // '\n'
    for b in 32u8..=126u8 {
        v.push(b);
    }
    v
}

/// Exact match of Python's `normalize_english_ascii`: normalizes typographic punctuation
/// and strips all non-English / non-ASCII characters and control codes.
pub fn normalize_english_ascii(text: &str) -> String {
    let mut out = String::with_capacity(text.len());
    let mut chars = text.chars().peekable();
    while let Some(ch) = chars.next() {
        let mapped = match ch {
            '\r' => {
                if chars.peek() == Some(&'\n') {
                    chars.next();
                }
                '\n'
            }
            '\u{2018}' | '\u{2019}' => '\'',
            '\u{201c}' | '\u{201d}' => '"',
            '\u{2013}' | '\u{2014}' | '\u{2010}' | '\u{2011}' => '-',
            '\u{00a0}' => ' ',
            other => other,
        };
        let code = mapped as u32;
        if mapped == '\t' || mapped == '\n' || (32..=126).contains(&code) {
            out.push(mapped);
        }
    }
    out
}

pub struct ByteBPETokenizer {
    pub special_tokens: Vec<String>,
    pub special_to_id: HashMap<String, usize>,
    pub byte_offset: usize,
    pub ascii_only: bool,
    pub byte_to_tid: [Option<usize>; 256],
    pub merge_map: HashMap<(usize, usize), usize>,
    pub merge_rank: HashMap<(usize, usize), usize>,
    pub vocab_bytes: Vec<Vec<u8>>,
    pub vocab_size: usize,
}

impl ByteBPETokenizer {
    pub fn new(special_tokens: Vec<String>, merges: Vec<(usize, usize)>, ascii_only: bool) -> Self {
        let mut special_to_id = HashMap::new();
        for (i, s) in special_tokens.iter().enumerate() {
            special_to_id.insert(s.clone(), i);
        }
        let byte_offset = special_tokens.len();
        let base_bytes: Vec<u8> = if ascii_only {
            ascii_base_bytes()
        } else {
            (0u8..=255u8).collect()
        };
        let base_vocab = base_bytes.len();
        let vocab_size = byte_offset + base_vocab + merges.len();

        let mut byte_to_tid = [None; 256];
        let mut vocab_bytes: Vec<Vec<u8>> = vec![Vec::new(); vocab_size];
        for (idx, &b) in base_bytes.iter().enumerate() {
            let tid = byte_offset + idx;
            byte_to_tid[b as usize] = Some(tid);
            vocab_bytes[tid] = vec![b];
        }

        let mut merge_map = HashMap::with_capacity(merges.len());
        let mut merge_rank = HashMap::with_capacity(merges.len());
        let mut next_id = byte_offset + base_vocab;
        for (rank, (a, b)) in merges.into_iter().enumerate() {
            merge_map.insert((a, b), next_id);
            merge_rank.insert((a, b), rank);
            let mut combined = vocab_bytes[a].clone();
            combined.extend_from_slice(&vocab_bytes[b]);
            vocab_bytes[next_id] = combined;
            next_id += 1;
        }

        Self {
            special_tokens,
            special_to_id,
            byte_offset,
            ascii_only,
            byte_to_tid,
            merge_map,
            merge_rank,
            vocab_bytes,
            vocab_size,
        }
    }

    pub fn token_id(&self, special: &str) -> usize {
        *self
            .special_to_id
            .get(special)
            .unwrap_or_else(|| panic!("Unknown special token: {}", special))
    }

    pub fn token_bytes(&self, tid: usize) -> &[u8] {
        if tid < self.vocab_bytes.len() {
            &self.vocab_bytes[tid]
        } else {
            &[]
        }
    }

    fn encode_chunk(&self, raw: &[u8], out: &mut Vec<usize>) {
        if raw.len() == 1 {
            if let Some(tid) = self.byte_to_tid[raw[0] as usize] {
                out.push(tid);
            }
            return;
        }
        let mut ids: Vec<usize> = raw
            .iter()
            .filter_map(|&b| self.byte_to_tid[b as usize])
            .collect();
        while ids.len() >= 2 {
            let mut best_rank = usize::MAX;
            let mut best_pair = None;
            for i in 0..ids.len() - 1 {
                let p = (ids[i], ids[i + 1]);
                if let Some(&r) = self.merge_rank.get(&p) {
                    if r < best_rank {
                        best_rank = r;
                        best_pair = Some(p);
                    }
                }
            }
            let Some((a, b)) = best_pair else { break };
            let merged = self.merge_map[&(a, b)];
            let mut next_ids = Vec::with_capacity(ids.len());
            let mut i = 0;
            while i < ids.len() {
                if i + 1 < ids.len() && ids[i] == a && ids[i + 1] == b {
                    next_ids.push(merged);
                    i += 2;
                } else {
                    next_ids.push(ids[i]);
                    i += 1;
                }
            }
            ids = next_ids;
        }
        out.extend_from_slice(&ids);
    }

    /// Exact match of Python regex: `[0-9]|[A-Za-z_]+|[^\sA-Za-z0-9_]+|\s+`
    fn pretokenize_and_encode(&self, s: &str, out: &mut Vec<usize>) {
        let owned;
        let s: &str = if self.ascii_only {
            owned = normalize_english_ascii(s);
            &owned
        } else {
            s
        };
        let mut chars = s.char_indices().peekable();
        while let Some(&(start, ch)) = chars.peek() {
            if ch.is_ascii_digit() {
                chars.next();
                let end = chars.peek().map(|&(i, _)| i).unwrap_or(s.len());
                self.encode_chunk(&s.as_bytes()[start..end], out);
            } else if ch.is_ascii_alphabetic() || ch == '_' {
                chars.next();
                while let Some(&(_, c2)) = chars.peek() {
                    if c2.is_ascii_alphabetic() || c2 == '_' {
                        chars.next();
                    } else {
                        break;
                    }
                }
                let end = chars.peek().map(|&(i, _)| i).unwrap_or(s.len());
                self.encode_chunk(&s.as_bytes()[start..end], out);
            } else if ch.is_whitespace() {
                chars.next();
                while let Some(&(_, c2)) = chars.peek() {
                    if c2.is_whitespace() {
                        chars.next();
                    } else {
                        break;
                    }
                }
                let end = chars.peek().map(|&(i, _)| i).unwrap_or(s.len());
                self.encode_chunk(&s.as_bytes()[start..end], out);
            } else {
                chars.next();
                while let Some(&(_, c2)) = chars.peek() {
                    if !c2.is_whitespace()
                        && !c2.is_ascii_alphabetic()
                        && !c2.is_ascii_digit()
                        && c2 != '_'
                    {
                        chars.next();
                    } else {
                        break;
                    }
                }
                let end = chars.peek().map(|&(i, _)| i).unwrap_or(s.len());
                self.encode_chunk(&s.as_bytes()[start..end], out);
            }
        }
    }

    pub fn encode(&self, text: &str, allow_special: bool) -> Vec<usize> {
        let mut out = Vec::with_capacity(text.len() / 2 + 8);
        if !allow_special {
            self.pretokenize_and_encode(text, &mut out);
            return out;
        }

        let bytes = text.as_bytes();
        let mut pos = 0;
        let mut plain_start = 0;
        while pos < bytes.len() {
            if bytes[pos] == b'<' && pos + 1 < bytes.len() && bytes[pos + 1] == b'|' {
                let mut matched = None;
                for (sid, stok) in self.special_tokens.iter().enumerate() {
                    if text[pos..].starts_with(stok.as_str()) {
                        matched = Some((sid, stok.len()));
                        break;
                    }
                }
                if let Some((sid, slen)) = matched {
                    if pos > plain_start {
                        self.pretokenize_and_encode(&text[plain_start..pos], &mut out);
                    }
                    out.push(sid);
                    pos += slen;
                    plain_start = pos;
                    continue;
                }
            }
            // Advance by 1 UTF-8 char
            let ch = text[pos..].chars().next().unwrap();
            pos += ch.len_utf8();
        }
        if plain_start < text.len() {
            self.pretokenize_and_encode(&text[plain_start..], &mut out);
        }
        out
    }

    pub fn decode(&self, ids: &[usize], skip_special: bool) -> String {
        let mut out = String::new();
        let mut buf: Vec<u8> = Vec::new();
        for &tid in ids {
            if tid < self.byte_offset {
                if !buf.is_empty() {
                    out.push_str(&String::from_utf8_lossy(&buf));
                    buf.clear();
                }
                if !skip_special {
                    out.push_str(&self.special_tokens[tid]);
                }
            } else if tid < self.vocab_bytes.len() {
                buf.extend_from_slice(&self.vocab_bytes[tid]);
            }
        }
        if !buf.is_empty() {
            out.push_str(&String::from_utf8_lossy(&buf));
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_ascii_only_tokenizer_roundtrip_and_non_english_strip() {
        let specials = vec!["<|pad|>".to_string(), "<|bos|>".to_string(), "<|eos|>".to_string()];
        let tok = ByteBPETokenizer::new(specials, vec![], true);
        assert_eq!(tok.vocab_size, 3 + ASCII_BASE_LEN);
        let sample = "<|bos|>fn main() { let x = 42; }\n<|eos|>";
        let ids = tok.encode(sample, true);
        assert_eq!(tok.decode(&ids, false), sample);
        // Smart quotes normalize to ASCII; non-English chars strip cleanly without panic
        let dirty = "It\u{2019}s Rust \u{2014} safe! \u{4e2d}\u{6587} \u{00fc}";
        let clean_ids = tok.encode(dirty, false);
        assert_eq!(tok.decode(&clean_ids, false), "It's Rust - safe!  ");
    }
}
