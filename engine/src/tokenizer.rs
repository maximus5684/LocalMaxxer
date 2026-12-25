use crate::gguf::Gguf;
use crate::os::unicode_category;
use std::cmp::Reverse;
use std::collections::{BinaryHeap, HashMap};
use std::sync::Mutex;

#[path = "nemochonk_template.rs"]
mod nemochonk_template;

#[derive(Clone, Copy, PartialEq, Debug)]
pub enum ChatStyle {
    Qwen4,
    QwenHybrid,
    QwenPlain,
    ThinkPlain,
    Harmony,
    Glm,
    Gemma,
    TekkenRaw,
    NemoChonk,
}

#[derive(Clone, Copy, PartialEq, Debug)]
pub struct Pre {
    pub marks: bool,
    pub digits: usize,
    pub o200k: bool,
    tekken_num3: bool,
}

pub const PRE_QWEN: Pre = Pre { marks: true, digits: 1, o200k: false, tekken_num3: false };
pub const PRE_LLAMA3: Pre = Pre { marks: false, digits: 3, o200k: false, tekken_num3: false };
pub const PRE_O200K: Pre = Pre { marks: true, digits: 3, o200k: true, tekken_num3: false };
pub const PRE_TEKKEN_NUM3: Pre = Pre { marks: true, digits: 3, o200k: false, tekken_num3: true };

// (left ID, right ID) -> (merge priority, resulting token ID).
type TekkenMerges = HashMap<(u32, u32), (u32, u32)>;

pub struct Tokenizer {
    pub style: ChatStyle,
    pub lfm_tools: bool,
    pub pre: Pre,
    pub bos: Option<u32>,
    pieces: Vec<Vec<u8>>,
    ranks: HashMap<Vec<u8>, u32>,
    specials_by_text: HashMap<String, u32>,
    pub eos: u32,
    cache: Mutex<HashMap<Vec<u8>, Vec<u32>>>,
    merges: Option<HashMap<Vec<u8>, u32>>,
    tekken_merges: Option<TekkenMerges>,
    byte_ids: Vec<u32>,
}

fn byte_chars() -> [char; 256] {
    let mut keep = [false; 256];
    for b in (b'!'..=b'~').chain(0xA1..=0xAC).chain(0xAE..=0xFF) {
        keep[b as usize] = true;
    }
    let mut out = ['\0'; 256];
    let mut n = 0u32;
    for b in 0..256usize {
        out[b] = if keep[b] {
            char::from_u32(b as u32).unwrap()
        } else {
            n += 1;
            char::from_u32(255 + n).unwrap()
        };
    }
    out
}

const TYPE_NORMAL: i64 = 1;
const TYPE_BYTE: i64 = 6;

impl Tokenizer {
    fn from_gguf_spm_bpe(g: &Gguf) -> Result<Tokenizer, String> {
        let tokens = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).ok_or("vocabulary missing")?;
        let types = g.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr());
        let mut pieces = Vec::with_capacity(tokens.len());
        let mut ranks = HashMap::with_capacity(tokens.len());
        let mut specials_by_text = HashMap::new();
        let mut byte_ids = vec![u32::MAX; 256];
        for (id, t) in tokens.iter().enumerate() {
            let s = t.as_str().ok_or("non-string token")?;
            let ty = types.and_then(|a| a.get(id)).and_then(|v| v.as_i64()).unwrap_or(TYPE_NORMAL);
            if ty == TYPE_BYTE {
                let b = s.strip_prefix("<0x").and_then(|h| h.strip_suffix('>')).and_then(|h| u8::from_str_radix(h, 16).ok());
                match b {
                    Some(b) => {
                        byte_ids[b as usize] = id as u32;
                        pieces.push(vec![b]);
                    }
                    None => pieces.push(s.as_bytes().to_vec()),
                }
            } else if ty == TYPE_NORMAL {
                ranks.entry(s.as_bytes().to_vec()).or_insert(id as u32);
                pieces.push(s.replace('\u{2581}', " ").into_bytes());
            } else {
                specials_by_text.insert(s.to_string(), id as u32);
                pieces.push(s.as_bytes().to_vec());
            }
        }
        let mut merges = HashMap::new();
        if let Some(arr) = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()) {
            for (rank, m) in arr.iter().enumerate() {
                let Some(s) = m.as_str() else { continue };
                let Some((a, b)) = s.split_once(' ') else { continue };
                let mut key = a.as_bytes().to_vec();
                key.push(0xFF);
                key.extend_from_slice(b.as_bytes());
                merges.entry(key).or_insert(rank as u32);
            }
        }
        let eos = g.u64("tokenizer.ggml.eos_token_id").ok_or("eos token id missing")? as u32;
        let bos = g.u64("tokenizer.ggml.bos_token_id").map(|v| v as u32);
        Ok(Tokenizer { style: ChatStyle::Gemma, lfm_tools: false, pre: PRE_QWEN, bos, pieces, ranks, specials_by_text, eos, cache: Mutex::new(HashMap::new()), merges: Some(merges), tekken_merges: None, byte_ids })
    }

    fn encode_spm_chunk(&self, chunk: &str, out: &mut Vec<u32>) {
        if let Some(&id) = self.ranks.get(chunk.as_bytes()) {
            out.push(id);
            return;
        }
        if let Some(ids) = self.cache.lock().ok().and_then(|c| c.get(chunk.as_bytes()).cloned()) {
            out.extend(ids);
            return;
        }
        let merges = self.merges.as_ref().unwrap();
        let mut syms: Vec<Vec<u8>> = chunk.chars().map(|ch| ch.to_string().into_bytes()).collect();
        let mut key = Vec::new();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..syms.len().saturating_sub(1) {
                key.clear();
                key.extend_from_slice(&syms[i]);
                key.push(0xFF);
                key.extend_from_slice(&syms[i + 1]);
                if let Some(&r) = merges.get(&key) {
                    if best.map(|(br, _)| r < br).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            let Some((_, i)) = best else { break };
            let right = syms.remove(i + 1);
            syms[i].extend_from_slice(&right);
        }
        let mut ids = Vec::with_capacity(syms.len());
        for s in &syms {
            match self.ranks.get(s) {
                Some(&id) => ids.push(id),
                None => ids.extend(s.iter().map(|b| self.byte_ids[*b as usize]).filter(|id| *id != u32::MAX)),
            }
        }
        if let Ok(mut c) = self.cache.lock() {
            if c.len() > 50_000 {
                c.clear();
            }
            c.insert(chunk.as_bytes().to_vec(), ids.clone());
        }
        out.extend(ids);
    }

    pub fn from_gguf(g: &Gguf) -> Result<Tokenizer, String> {
        let nemochonk = g.str("general.architecture") == Some("nemochonk");
        if nemochonk && (g.str("tokenizer.ggml.model") != Some("gpt2") || g.str("tokenizer.ggml.pre") != Some("tekken-num3")) {
            return Err("NemoChonk requires the Tekken num3 tokenizer".into());
        }
        if g.str("tokenizer.ggml.model") == Some("gemma4") {
            return Self::from_gguf_spm_bpe(g);
        }
        if g.str("tokenizer.ggml.model") != Some("gpt2") {
            return Err(format!("unsupported tokenizer model {:?}", g.str("tokenizer.ggml.model")));
        }
        let pre = match g.str("tokenizer.ggml.pre").unwrap_or("") {
            "qwen4" | "qwen35" | "qwen2" => PRE_QWEN,
            "lfm2" | "llama-bpe" | "llama3" | "smaug-bpe" | "glm4" => PRE_LLAMA3,
            "gpt-4o" | "o200k" => PRE_O200K,
            "tekken-num3" => PRE_TEKKEN_NUM3,
            other => return Err(format!("unsupported pre-tokenizer '{other}'")),
        };
        let tokens = g.get("tokenizer.ggml.tokens").and_then(|v| v.as_arr()).ok_or("vocabulary missing")?;
        let types = g.get("tokenizer.ggml.token_type").and_then(|v| v.as_arr());
        if pre.tekken_num3 && !types.is_some_and(|types| types.len() == tokens.len()) {
            return Err("Tekken token types missing or inconsistent with vocabulary".into());
        }
        let map = byte_chars();
        let mut inv: HashMap<char, u8> = HashMap::with_capacity(256);
        for (b, c) in map.iter().enumerate() {
            inv.insert(*c, b as u8);
        }

        let mut pieces = Vec::with_capacity(tokens.len());
        let mut ranks = HashMap::with_capacity(tokens.len());
        let mut specials_by_text = HashMap::new();
        let mut tekken_tokens = HashMap::new();
        for (id, t) in tokens.iter().enumerate() {
            let s = t.as_str().ok_or("non-string token")?;
            let ty = types.and_then(|a| a.get(id)).and_then(|v| v.as_i64());
            if pre.tekken_num3 && (s.is_empty() || !matches!(ty, Some(0..=6))) {
                return Err(format!("invalid Tekken token {id}"));
            }
            let ty = ty.unwrap_or(TYPE_NORMAL);
            if ty == TYPE_NORMAL || ty == TYPE_BYTE {
                let mut bytes = Vec::with_capacity(s.len());
                for c in s.chars() {
                    match inv.get(&c) {
                        Some(&b) => bytes.push(b),
                        None if pre.tekken_num3 => return Err(format!("invalid GPT-2 byte encoding for Tekken token {id}")),
                        None => {
                            let mut buf = [0u8; 4];
                            bytes.extend_from_slice(c.encode_utf8(&mut buf).as_bytes());
                        }
                    }
                }
                if pre.tekken_num3 && tekken_tokens.insert(s, id as u32).is_some() {
                    return Err(format!("duplicate Tekken token {id}"));
                }
                ranks.entry(bytes.clone()).or_insert(id as u32);
                pieces.push(bytes);
            } else {
                specials_by_text.insert(s.to_string(), id as u32);
                pieces.push(s.as_bytes().to_vec());
            }
        }
        let tekken_merges = if pre.tekken_num3 {
            if (0..=255u8).any(|b| !ranks.contains_key(&[b][..])) {
                return Err("Tekken vocabulary is missing byte tokens".into());
            }
            // GPT-2 stores the merge operands in its reversible byte alphabet.
            // Resolve each pair and its result to normal vocabulary IDs once.
            let entries = g.get("tokenizer.ggml.merges").and_then(|v| v.as_arr()).ok_or("Tekken merges missing")?;
            let mut merges = HashMap::with_capacity(entries.len());
            for (rank, entry) in entries.iter().enumerate() {
                let merge = entry.as_str().ok_or("non-string Tekken merge")?;
                let (left, right) = merge.split_once(' ').ok_or("invalid Tekken merge pair")?;
                let invalid = || format!("invalid Tekken merge at rank {rank}");
                let &a = tekken_tokens.get(left).ok_or_else(invalid)?;
                let &b = tekken_tokens.get(right).ok_or_else(invalid)?;
                let result = format!("{left}{right}");
                let &id = tekken_tokens.get(result.as_str()).ok_or_else(invalid)?;
                merges.entry((a, b)).or_insert((rank as u32, id));
            }
            Some(merges)
        } else {
            None
        };
        let eos = g.u64("tokenizer.ggml.eos_token_id").ok_or("eos token id missing")?;
        if pre.tekken_num3 && eos >= tokens.len() as u64 {
            return Err("Tekken EOS token ID outside vocabulary".into());
        }
        let eos = eos as u32;
        let tpl = g.str("tokenizer.chat_template").unwrap_or("");
        let style = if pre.tekken_num3 {
            if nemochonk && nemochonk_template::recognizes(tpl) {
                ChatStyle::NemoChonk
            } else {
                ChatStyle::TekkenRaw
            }
        } else if tpl.contains("<|channel|>") { ChatStyle::Harmony } else if tpl.contains("[gMASK]") { ChatStyle::Glm } else if tpl.contains("Reasoning effort") || tpl.is_empty() { ChatStyle::Qwen4 } else if tpl.contains("enable_thinking") { ChatStyle::QwenHybrid } else if tpl.contains("<think>") && !tpl.contains("reasoning_content") { ChatStyle::ThinkPlain } else { ChatStyle::QwenPlain };
        let head: String = tpl.chars().take(400).collect();
        let bos = if style == ChatStyle::NemoChonk {
            // The pinned template emits BOS after its content macro.
            let id = g.u64("tokenizer.ggml.bos_token_id").filter(|&id| id < tokens.len() as u64).ok_or("NemoChonk BOS token ID missing or outside vocabulary")?;
            Some(id as u32)
        } else if head.contains("bos_token") { g.u64("tokenizer.ggml.bos_token_id").map(|v| v as u32) } else { None };
        let lfm_tools = !pre.tekken_num3 && tpl.contains("<|tool_call_start|>") && specials_by_text.contains_key("<|tool_call_start|>") && specials_by_text.contains_key("<|tool_call_end|>");
        Ok(Tokenizer { style, lfm_tools, pre, bos, pieces, ranks, specials_by_text, eos, cache: Mutex::new(HashMap::new()), merges: None, tekken_merges, byte_ids: Vec::new() })
    }

    pub fn vocab_size(&self) -> usize {
        self.pieces.len()
    }

    pub fn special(&self, text: &str) -> Option<u32> {
        self.specials_by_text.get(text).copied()
    }

    pub fn encode(&self, text: &str) -> Vec<u32> {
        let mut out = Vec::with_capacity(text.len() / 3 + 1);
        if self.merges.is_some() {
            let norm = text.replace(' ', "\u{2581}");
            let mut start = 0;
            let b = norm.as_bytes();
            while start < b.len() {
                let nl = b[start] == b'\n';
                let mut end = start;
                while end < b.len() && (b[end] == b'\n') == nl {
                    end += 1;
                }
                self.encode_spm_chunk(&norm[start..end], &mut out);
                start = end;
            }
            return out;
        }
        for chunk in pretokenize_with(text, self.pre) {
            self.encode_chunk(chunk.as_bytes(), &mut out);
        }
        out
    }

    fn encode_chunk(&self, b: &[u8], out: &mut Vec<u32>) {
        if let Some(&id) = self.ranks.get(b) {
            out.push(id);
            return;
        }
        if let Some(ids) = self.cache.lock().ok().and_then(|c| c.get(b).cloned()) {
            out.extend(ids);
            return;
        }
        let mut ids = Vec::new();
        if let Some(merges) = &self.tekken_merges {
            self.bpe_tekken(b, merges, &mut ids);
        } else {
            for piece in b.chunks(4096) {
                self.bpe(piece, &mut ids);
            }
        }
        if let Ok(mut c) = self.cache.lock() {
            if c.len() > 50_000 {
                c.clear();
            }
            c.insert(b.to_vec(), ids.clone());
        }
        out.extend(ids);
    }

    // With ignore_merges=true, encode_chunk first tries a complete piece.
    // Otherwise merge adjacent byte tokens by the GGUF pair rank, breaking
    // ties leftmost-first. Keep a queue of eligible pairs for long words.
    fn bpe_tekken(&self, b: &[u8], merges: &TekkenMerges, out: &mut Vec<u32>) {
        let n = b.len();
        let mut ids: Vec<u32> = b.iter().map(|&byte| self.ranks[&[byte][..]]).collect();
        let mut prev: Vec<usize> = (0..n).map(|i| i.checked_sub(1).unwrap_or(n)).collect();
        let mut next: Vec<usize> = (1..=n).collect();
        let mut queue = BinaryHeap::new();
        let enqueue = |left: usize, right: usize, ids: &[u32], queue: &mut BinaryHeap<_>| {
            if left < n && right < n {
                if let Some(&(rank, result)) = merges.get(&(ids[left], ids[right])) {
                    queue.push(Reverse((rank, left, right, ids[left], ids[right], result)));
                }
            }
        };
        for left in 0..n.saturating_sub(1) {
            enqueue(left, left + 1, &ids, &mut queue);
        }
        while let Some(Reverse((_, left, right, a, b, result))) = queue.pop() {
            if next[left] != right || ids[left] != a || ids[right] != b {
                continue;
            }
            let after = next[right];
            ids[left] = result;
            next[left] = after;
            next[right] = n;
            if after < n {
                prev[after] = left;
            }
            enqueue(prev[left], left, &ids, &mut queue);
            enqueue(left, after, &ids, &mut queue);
        }
        let mut i = 0;
        while i < n {
            out.push(ids[i]);
            i = next[i];
        }
    }

    fn bpe(&self, b: &[u8], out: &mut Vec<u32>) {
        let mut bounds: Vec<usize> = (0..=b.len()).collect();
        loop {
            let mut best: Option<(u32, usize)> = None;
            for i in 0..bounds.len().saturating_sub(2) {
                if let Some(&r) = self.ranks.get(&b[bounds[i]..bounds[i + 2]]) {
                    if best.map(|(br, _)| r < br).unwrap_or(true) {
                        best = Some((r, i));
                    }
                }
            }
            match best {
                Some((_, i)) => {
                    bounds.remove(i + 1);
                }
                None => break,
            }
        }
        for w in bounds.windows(2) {
            match self.ranks.get(&b[w[0]..w[1]]) {
                Some(&id) => out.push(id),
                None => {
                    for &byte in &b[w[0]..w[1]] {
                        if let Some(&id) = self.ranks.get(&[byte][..]) {
                            out.push(id);
                        }
                    }
                }
            }
        }
    }

    pub fn piece(&self, id: u32) -> &[u8] {
        self.pieces.get(id as usize).map(|v| v.as_slice()).unwrap_or(&[])
    }

    pub fn decode(&self, ids: &[u32]) -> String {
        let bytes: Vec<u8> = ids.iter().flat_map(|&id| self.piece(id).iter().copied()).collect();
        String::from_utf8_lossy(&bytes).into_owned()
    }
}

#[derive(Default)]
pub struct StreamDecoder {
    pending: Vec<u8>,
}

impl StreamDecoder {
    pub fn push(&mut self, tok: &Tokenizer, id: u32) -> String {
        self.pending.extend_from_slice(tok.piece(id));
        match std::str::from_utf8(&self.pending) {
            Ok(s) => {
                let s = s.to_string();
                self.pending.clear();
                s
            }
            Err(e) => {
                let valid = e.valid_up_to();
                if e.error_len().is_none() && self.pending.len() - valid < 4 {
                    let s = String::from_utf8_lossy(&self.pending[..valid]).into_owned();
                    self.pending.drain(..valid);
                    s
                } else {
                    let s = String::from_utf8_lossy(&self.pending).into_owned();
                    self.pending.clear();
                    s
                }
            }
        }
    }
}

fn is_l(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_alphabetic();
    }
    (1..=5).contains(&unicode_category(c))
}
fn is_m(c: char) -> bool {
    !c.is_ascii() && (6..=8).contains(&unicode_category(c))
}
fn is_n(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_digit();
    }
    (9..=11).contains(&unicode_category(c))
}
fn is_s(c: char) -> bool {
    c.is_whitespace()
}
fn is_nl(c: char) -> bool {
    c == '\r' || c == '\n'
}
pub fn pretokenize_with(text: &str, pre: Pre) -> Vec<&str> {
    let chars: Vec<(usize, char)> = text.char_indices().collect();
    let n = chars.len();
    let at = |i: usize| chars[i].1;
    let byte_at = |i: usize| if i < n { chars[i].0 } else { text.len() };
    let mut out = Vec::new();
    let mut i = 0;
    while i < n {
        if pre.tekken_num3 && tekken_category(at(i)) == TekkenCategory::Number {
            let mut end = i + 1;
            while end < n && tekken_category(at(end)) == TekkenCategory::Number {
                end += 1;
            }
            // Right-aligned groups of three, counted in Unicode code points.
            let first = (end - i - 1) % 3 + 1;
            out.push(&text[byte_at(i)..byte_at(i + first)]);
            i += first;
            while i < end {
                out.push(&text[byte_at(i)..byte_at(i + 3)]);
                i += 3;
            }
            continue;
        }
        let end = match_at(&chars, i, &at, pre);
        let end = if end <= i { i + 1 } else { end };
        out.push(&text[byte_at(i)..byte_at(end)]);
        i = end;
    }
    out
}

#[cfg(test)]
mod tokenizer_pre_tests {
    use super::*;

    // Set both paths to the metadata-only GGUF and the unmodified golden JSON
    // produced by llama-tokenize b13713 (--no-bos --no-parse-special --ids).
    #[test]
    #[ignore = "requires LMX_TEKKEN_VOCAB and LMX_TEKKEN_GOLDEN"]
    fn tekken_llamacpp_b13713_oracle() {
        let vocab = std::env::var_os("LMX_TEKKEN_VOCAB").expect("set LMX_TEKKEN_VOCAB to the vocab-only GGUF");
        let golden = std::env::var_os("LMX_TEKKEN_GOLDEN").expect("set LMX_TEKKEN_GOLDEN to the llama.cpp golden JSON");
        let g = Gguf::open(vocab).expect("open vocab-only GGUF");
        assert!(g.tensors.is_empty(), "expected metadata-only GGUF");
        assert_eq!(g.str("tokenizer.ggml.pre"), Some("tekken-num3"));
        let tok = Tokenizer::from_gguf(&g).expect("load production tokenizer");
        assert_eq!(tok.style, ChatStyle::NemoChonk);
        assert!(!supports_tools(&tok));
        assert!(chat_prompt(&tok, &[ChatMessage::new("user", "hello")], Effort::High).is_ok());
        let json = crate::json::parse(&std::fs::read_to_string(golden).expect("read golden JSON")).expect("parse golden JSON");
        let cases = json.as_arr().expect("golden cases array");
        assert_eq!(cases.len(), 11);
        let mut failures = Vec::new();
        for case in cases {
            let text = case.get("text").and_then(|v| v.as_str()).expect("case text");
            let expected: Vec<u32> = case.get("ids").expect("case ids").as_arr().expect("ids array").iter().map(|v| {
                let number = v.as_f64().expect("numeric token ID");
                assert!(number >= 0.0 && number < tok.vocab_size() as f64 && number.fract() == 0.0);
                number as u32
            }).collect();
            let actual = tok.encode(text);
            if actual != expected || tok.decode(&actual) != text {
                failures.push(format!("{text:?}: expected {expected:?}, got {actual:?}; decoded {:?}", tok.decode(&actual)));
            }
        }
        assert!(failures.is_empty(), "{} of {} oracle cases failed:\n{}", failures.len(), cases.len(), failures.join("\n"));
        // Supplemental b13713 result from the same vocab and raw-text flags,
        // covering a supplementary-plane mark, titlecase letter, Nl/No, a
        // stand-alone mark, a joiner and a non-whitespace control.
        let text = "A\u{1d165}B ǅa 中ABC Ⅳ٣²4567\n\u{301} \u{200d}!!\r\n\u{1}!?\n";
        assert_eq!(tok.encode(text), [1065, 54745, 1133, 1165, 1066, 58461, 1133, 1097, 9700, 54896, 1032, 54106, 1163, 11081, 179972, 28299, 1010, 6872, 100163, 6895, 1013, 1010, 1001, 1033, 3738]);
    }

    #[test]
    fn tekken_direct_piece_and_explicit_merge_ranks() {
        use crate::gguf::Value;

        let mut tokens: Vec<Value> = byte_chars().iter().map(|c| Value::Str(c.to_string())).collect();
        tokens.extend(["ab", "bc", "bb", "abcd", "[INST]"].map(|s| Value::Str(s.into())));
        let mut types = vec![Value::I32(1); tokens.len()];
        types[260] = Value::I32(3);
        let g = Gguf {
            path: std::path::PathBuf::new(),
            version: 3,
            tensors: Vec::new(),
            data_offset: 0,
            file_len: 0,
            complete: true,
            kv: vec![
                ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::Str("tekken-num3".into())),
                ("tokenizer.ggml.tokens".into(), Value::Arr(tokens)),
                ("tokenizer.ggml.token_type".into(), Value::Arr(types)),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(260)),
                ("tokenizer.ggml.merges".into(), Value::Arr(["b c", "a b", "b b"].map(|s| Value::Str(s.into())).to_vec())),
            ],
        };
        let tok = Tokenizer::from_gguf(&g).expect("valid synthetic Tekken vocabulary");
        // bc wins even though ab has a lower token ID. For a tie, bb wins
        // at the leftmost position. A full piece wins independently of merges.
        assert_eq!(tok.encode("abcabc"), [97, 257, 97, 257]);
        assert_eq!(tok.encode("bbb"), [258, 98]);
        assert_eq!(tok.encode("abcd"), [259]);
        assert_eq!(tok.encode("[INST]"), [91, 73, 78, 83, 84, 93]);
        assert_eq!(tok.special("[INST]"), Some(260));
        let mut long = "a".repeat(4095);
        long.push_str("bc");
        let mut expected = vec![97; 4095];
        expected.push(257);
        assert_eq!(tok.encode(&long), expected);

        let mut malformed = g;
        let merges = malformed.kv.iter_mut().find(|(k, _)| k == "tokenizer.ggml.merges").unwrap();
        merges.1 = Value::Arr(vec![Value::Str("a c".into())]);
        assert!(Tokenizer::from_gguf(&malformed).is_err());
    }

    #[test]
    fn tekken_num3_uses_right_aligned_numeric_groups() {
        assert_eq!(pretokenize_with("1234567", PRE_TEKKEN_NUM3), ["1", "234", "567"]);
        assert_eq!(pretokenize_with("12,3456", PRE_TEKKEN_NUM3), ["12", ",", "3", "456"]);
        assert_eq!(pretokenize_with("Ⅳ٣²4567", PRE_TEKKEN_NUM3), ["Ⅳ", "٣²4", "567"]);
    }

    #[test]
    fn tekken_num3_uses_tekken_word_and_punctuation_splits() {
        assert_eq!(pretokenize_with("Hello WORLD!", PRE_TEKKEN_NUM3), ["Hello", " WORLD", "!"]);
        assert_eq!(pretokenize_with("a/b\n\n  x", PRE_TEKKEN_NUM3), ["a", "/b", "\n\n", " ", " x"]);
        assert_eq!(pretokenize_with("  a  b   ", PRE_TEKKEN_NUM3), [" ", " a", " ", " b", "   "]);
        assert_eq!(pretokenize_with("HELLOWorld fooBar UPPERcase", PRE_TEKKEN_NUM3), ["HELLOWorld", " foo", "Bar", " UPPERcase"]);
        assert_eq!(pretokenize_with("A\u{1d165}B ǅa 中ABC", PRE_TEKKEN_NUM3), ["A\u{1d165}", "B", " ǅa", " 中", "ABC"]);
        assert_eq!(pretokenize_with("\u{301} \u{200d}!!\r\n", PRE_TEKKEN_NUM3), ["\u{301}", " \u{200d}!!\r\n"]);
        assert_eq!(pretokenize_with("\u{1}!?\n", PRE_TEKKEN_NUM3), ["\u{1}!?\n"]);
    }

    #[test]
    fn legacy_qwen_split_is_unchanged() {
        assert_eq!(pretokenize_with("1234567 Hello!!!", PRE_QWEN), ["1", "2", "3", "4", "5", "6", "7", " Hello", "!!!"]);
    }
}

fn cat_upper(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_uppercase();
    }
    matches!(unicode_category(c), 1 | 3 | 4 | 5 | 6 | 7 | 8)
}

fn cat_lower(c: char) -> bool {
    if c.is_ascii() {
        return c.is_ascii_lowercase();
    }
    matches!(unicode_category(c), 2 | 4 | 5 | 6 | 7 | 8)
}

fn contraction(at: &dyn Fn(usize) -> char, j: usize, n: usize) -> usize {
    if j >= n || at(j) != '\'' {
        return j;
    }
    let lower = |k: usize| if j + k < n { at(j + k).to_ascii_lowercase() } else { '\0' };
    let (a, b) = (lower(1), lower(2));
    if (a == 'r' && b == 'e') || (a == 'v' && b == 'e') || (a == 'l' && b == 'l') {
        return j + 3;
    }
    if matches!(a, 's' | 't' | 'm' | 'd') {
        return j + 2;
    }
    j
}

fn match_o200k(i: usize, n: usize, at: &dyn Fn(usize) -> char) -> usize {
    let c = at(i);
    let word = |j0: usize| -> Option<usize> {
        let mut u_end = j0;
        while u_end < n && cat_upper(at(u_end)) {
            u_end += 1;
        }
        let mut k = u_end;
        loop {
            let mut w = k;
            while w < n && cat_lower(at(w)) {
                w += 1;
            }
            if w > k {
                return Some(contraction(at, w, n));
            }
            if k == j0 {
                break;
            }
            k -= 1;
        }
        if u_end > j0 {
            let mut w = u_end;
            while w < n && cat_lower(at(w)) {
                w += 1;
            }
            return Some(contraction(at, w, n));
        }
        None
    };
    if !is_nl(c) && !is_l(c) && !is_n(c) && i + 1 < n {
        if let Some(e) = word(i + 1) {
            return e;
        }
    }
    if let Some(e) = word(i) {
        return e;
    }
    if is_n(c) {
        let mut j = i + 1;
        while j < n && j - i < 3 && is_n(at(j)) {
            j += 1;
        }
        return j;
    }
    {
        let punct = |c: char| !is_s(c) && !is_l(c) && !is_n(c);
        let mut j = i;
        if c == ' ' && i + 1 < n && punct(at(i + 1)) {
            j = i + 1;
        }
        if punct(at(j)) {
            while j < n && punct(at(j)) {
                j += 1;
            }
            while j < n && (is_nl(at(j)) || at(j) == '/') {
                j += 1;
            }
            return j;
        }
    }
    let mut run_end = i;
    while run_end < n && is_s(at(run_end)) {
        run_end += 1;
    }
    if run_end == i {
        return i + 1;
    }
    if let Some(last_nl) = (i..run_end).rev().find(|&k| is_nl(at(k))) {
        return last_nl + 1;
    }
    if run_end == n || run_end - i < 2 {
        return run_end;
    }
    run_end - 1
}

fn match_at(chars: &[(usize, char)], i: usize, at: &dyn Fn(usize) -> char, pre: Pre) -> usize {
    let n = chars.len();
    let c = at(i);
    if pre.tekken_num3 {
        return match_tekken_num3(i, n, at);
    }
    if pre.o200k {
        return match_o200k(i, n, at);
    }
    let is_lm = |c: char| is_l(c) || (pre.marks && is_m(c));
    let is_punct_class = |c: char| !is_s(c) && !is_l(c) && !(pre.marks && is_m(c)) && !is_n(c);

    if c == '\'' && i + 1 < n {
        let lower = |k: usize| if i + k < n { at(i + k).to_ascii_lowercase() } else { '\0' };
        let (a, b) = (lower(1), lower(2));
        for (s, len) in [("s", 1), ("t", 1), ("re", 2), ("ve", 2), ("m", 1), ("ll", 2), ("d", 1)] {
            let mut it = s.chars();
            let first = it.next().unwrap();
            if a == first && (len == 1 || Some(b) == it.next()) {
                return i + 1 + len;
            }
        }
    }

    {
        let mut j = i;
        if !is_nl(c) && !is_l(c) && !is_n(c) && i + 1 < n && is_lm(at(i + 1)) {
            j = i + 1;
        }
        if is_lm(at(j)) {
            while j < n && is_lm(at(j)) {
                j += 1;
            }
            return j;
        }
    }

    if is_n(c) {
        let mut j = i + 1;
        while j < n && j - i < pre.digits && is_n(at(j)) {
            j += 1;
        }
        return j;
    }

    {
        let mut j = i;
        if c == ' ' && i + 1 < n && is_punct_class(at(i + 1)) {
            j = i + 1;
        }
        if is_punct_class(at(j)) {
            while j < n && is_punct_class(at(j)) {
                j += 1;
            }
            while j < n && is_nl(at(j)) {
                j += 1;
            }
            return j;
        }
    }

    if is_s(c) {
        let mut run_end = i;
        while run_end < n && is_s(at(run_end)) {
            run_end += 1;
        }
        if let Some(last_nl) = (i..run_end).rev().find(|&k| is_nl(at(k))) {
            return last_nl + 1;
        }
        if run_end == n {
            return run_end;
        }
        if run_end - i >= 2 {
            return run_end - 1;
        }
        return run_end;
    }
    i + 1
}

include!("nemochonk_tekken_categories.rs");

#[derive(Clone, Copy, PartialEq, Eq)]
enum TekkenCategory {
    Other,
    Upper,
    Lower,
    UncasedLetter,
    Mark,
    Number,
}

fn tekken_category(c: char) -> TekkenCategory {
    let cp = c as u32;
    let i = TEKKEN_CATEGORY_RANGES.partition_point(|&entry| entry >> 3 <= cp);
    match TEKKEN_CATEGORY_RANGES[i - 1] & 7 {
        1 => TekkenCategory::Upper,
        2 => TekkenCategory::Lower,
        3 => TekkenCategory::UncasedLetter,
        4 => TekkenCategory::Mark,
        5 => TekkenCategory::Number,
        _ => TekkenCategory::Other,
    }
}

fn match_tekken_num3(i: usize, n: usize, at: &dyn Fn(usize) -> char) -> usize {
    use TekkenCategory::*;
    let c = at(i);
    let letter_or_number = |c| matches!(tekken_category(c), Upper | Lower | UncasedLetter | Number);
    let upper = |c| matches!(tekken_category(c), Upper | UncasedLetter | Mark);
    let lower = |c| matches!(tekken_category(c), Lower | UncasedLetter | Mark);
    let prefix = !is_nl(c) && !letter_or_number(c);

    // The two word alternatives have greedy optional prefixes, followed by
    // upper* lower+ and upper+ lower*. Marks and uncased letters overlap both
    // classes, so the first alternative can backtrack into the upper run.
    for require_lower in [true, false] {
        for start in (i..=i + usize::from(prefix)).rev() {
            let mut end = start;
            let mut last_shared = start;
            while end < n && upper(at(end)) {
                end += 1;
                if lower(at(end - 1)) {
                    last_shared = end;
                }
            }
            let upper_end = end;
            if !require_lower && upper_end == start {
                continue;
            }
            while end < n && lower(at(end)) {
                end += 1;
            }
            if !require_lower || end > upper_end {
                return end;
            }
            if last_shared > start {
                return last_shared;
            }
        }
    }

    // A number run is handled in pretokenize_with to split it in linear time.
    // The punctuation alternative is the complement of whitespace, L and N.
    let punct = |c: char| !c.is_whitespace() && !letter_or_number(c);
    let start = if c == ' ' && i + 1 < n && punct(at(i + 1)) { i + 1 } else { i };
    if punct(at(start)) {
        let mut end = start + 1;
        while end < n && punct(at(end)) {
            end += 1;
        }
        while end < n && matches!(at(end), '\r' | '\n' | '/') {
            end += 1;
        }
        return end;
    }

    let mut end = i;
    let mut last_newline = None;
    while end < n && at(end).is_whitespace() {
        if is_nl(at(end)) {
            last_newline = Some(end + 1);
        }
        end += 1;
    }
    if let Some(last) = last_newline {
        return last;
    }
    // \s+(?!\S) backs off one space before a non-space, so the next
    // iteration can absorb that space into a word or punctuation piece.
    if end < n && end - i > 1 {
        return end - 1;
    }
    end.max(i + 1)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Effort {
    XHigh,
    High,
    Low,
    Off,
}

impl Effort {
    pub fn parse(s: &str) -> Option<Effort> {
        Some(match s {
            "xhigh" => Effort::XHigh,
            "high" => Effort::High,
            "low" => Effort::Low,
            "off" => Effort::Off,
            _ => return None,
        })
    }
    pub fn as_str(self) -> &'static str {
        match self {
            Effort::XHigh => "xhigh",
            Effort::High => "high",
            Effort::Low => "low",
            Effort::Off => "off",
        }
    }
}

#[derive(Clone, Default)]
pub struct ChatMessage {
    pub role: String,
    pub content: String,
    pub reasoning: String,
    pub tool_calls: Vec<ToolCall>,
}

#[derive(Clone, Debug)]
pub struct ToolCall {
    pub name: String,
    pub args: Vec<(String, String)>,
}

impl ChatMessage {
    pub fn new(role: &str, content: impl Into<String>) -> ChatMessage {
        ChatMessage { role: role.to_string(), content: content.into(), ..Default::default() }
    }
}

pub fn chat_prompt(tok: &Tokenizer, messages: &[ChatMessage], effort: Effort) -> Result<Vec<u32>, String> {
    chat_prompt_with(tok, messages, effort, None)
}

pub fn chat_prompt_with(tok: &Tokenizer, messages: &[ChatMessage], effort: Effort, tools: Option<&str>) -> Result<Vec<u32>, String> {
    chat_prompt_full(tok, messages, effort, tools, true)
}

pub fn supports_tools(tok: &Tokenizer) -> bool {
    if tok.lfm_tools {
        return true;
    }
    !matches!(tok.style, ChatStyle::Harmony | ChatStyle::Glm | ChatStyle::Gemma | ChatStyle::TekkenRaw | ChatStyle::NemoChonk) && tok.special("<tool_call>").is_some() && tok.special("</tool_call>").is_some()
}

fn gemma_prompt(tok: &Tokenizer, messages: &[ChatMessage], effort: Effort, add_gen: bool) -> Result<Vec<u32>, String> {
    let sp = |t: &str| tok.special(t).ok_or(format!("vocabulary has no {t}"));
    let (start, end) = (sp("<|turn>")?, sp("<turn|>")?);
    let mut ids: Vec<u32> = tok.bos.into_iter().collect();
    let think = effort != Effort::Off;
    let sys: Vec<&str> = messages.iter().filter(|m| m.role == "system" || m.role == "developer").map(|m| m.content.trim()).filter(|s| !s.is_empty()).collect();
    if think || !sys.is_empty() {
        ids.push(start);
        ids.extend(tok.encode("system\n"));
        if think {
            ids.push(sp("<|think|>")?);
            ids.extend(tok.encode("\n"));
        }
        ids.extend(tok.encode(&sys.join("\n\n")));
        ids.push(end);
        ids.extend(tok.encode("\n"));
    }
    for m in messages {
        let role = match m.role.as_str() {
            "user" => "user",
            "assistant" => "model",
            _ => continue,
        };
        ids.push(start);
        ids.extend(tok.encode(&format!("{role}\n")));
        ids.extend(tok.encode(m.content.trim()));
        ids.push(end);
        ids.extend(tok.encode("\n"));
    }
    if add_gen {
        ids.push(start);
        ids.extend(tok.encode("model\n"));
        if !think {
            ids.push(sp("<|channel>")?);
            ids.extend(tok.encode("thought\n"));
            ids.push(sp("<channel|>")?);
        }
    }
    Ok(ids)
}

fn glm_prompt(tok: &Tokenizer, messages: &[ChatMessage], effort: Effort, add_gen: bool) -> Result<Vec<u32>, String> {
    let sp = |t: &str| tok.special(t).ok_or(format!("vocabulary has no {t}"));
    let (sys, user, asst, think, think_end) = (sp("<|system|>")?, sp("<|user|>")?, sp("<|assistant|>")?, sp("<think>")?, sp("</think>")?);
    let mut ids = vec![sp("[gMASK]")?, sp("<sop>")?];
    for m in messages {
        match m.role.as_str() {
            "system" | "developer" => {
                ids.push(sys);
                ids.extend(tok.encode(&m.content));
            }
            "user" => {
                ids.push(user);
                ids.extend(tok.encode(&m.content));
            }
            "assistant" => {
                ids.push(asst);
                ids.push(think_end);
                ids.extend(tok.encode(m.content.trim()));
            }
            _ => {}
        }
    }
    if add_gen {
        ids.push(asst);
        ids.push(if effort == Effort::Off { think_end } else { think });
    }
    Ok(ids)
}

fn harmony_prompt(tok: &Tokenizer, messages: &[ChatMessage], effort: Effort, add_gen: bool) -> Result<Vec<u32>, String> {
    let sp = |t: &str| tok.special(t).ok_or(format!("vocabulary has no {t}"));
    let (start, msg, end, chan) = (sp("<|start|>")?, sp("<|message|>")?, sp("<|end|>")?, sp("<|channel|>")?);
    let level = match effort {
        Effort::Off | Effort::Low => "low",
        Effort::High => "medium",
        Effort::XHigh => "high",
    };
    let mut ids = vec![start];
    ids.extend(tok.encode("system"));
    ids.push(msg);
    ids.extend(tok.encode(&format!("You are a helpful assistant.\nKnowledge cutoff: 2024-06\n\nReasoning: {level}\n\n# Valid channels: analysis, commentary, final. Channel must be included for every message.")));
    ids.push(end);
    let sys: Vec<&str> = messages.iter().filter(|m| m.role == "system" || m.role == "developer").map(|m| m.content.trim()).filter(|s| !s.is_empty()).collect();
    if !sys.is_empty() {
        ids.push(start);
        ids.extend(tok.encode("developer"));
        ids.push(msg);
        ids.extend(tok.encode(&format!("# Instructions\n\n{}", sys.join("\n\n"))));
        ids.push(end);
    }
    for m in messages {
        match m.role.as_str() {
            "user" => {
                ids.push(start);
                ids.extend(tok.encode("user"));
                ids.push(msg);
                ids.extend(tok.encode(&m.content));
                ids.push(end);
            }
            "assistant" if !m.content.trim().is_empty() => {
                ids.push(start);
                ids.extend(tok.encode("assistant"));
                ids.push(chan);
                ids.extend(tok.encode("final"));
                ids.push(msg);
                ids.extend(tok.encode(m.content.trim()));
                ids.push(end);
            }
            _ => {}
        }
    }
    if add_gen {
        ids.push(start);
        ids.extend(tok.encode("assistant"));
    }
    Ok(ids)
}

fn py_str(v: &str) -> String {
    let mut s = String::with_capacity(v.len() + 2);
    s.push('\'');
    for c in v.chars() {
        match c {
            '\\' => s.push_str("\\\\"),
            '\'' => s.push_str("\\'"),
            '\n' => s.push_str("\\n"),
            '\r' => s.push_str("\\r"),
            '\t' => s.push_str("\\t"),
            c => s.push(c),
        }
    }
    s.push('\'');
    s
}

fn lfm_tool_list(tools: &str) -> String {
    let items: Vec<&str> = tools
        .lines()
        .map(str::trim)
        .filter(|l| !l.is_empty())
        .map(|l| l.strip_prefix("{\"type\": \"function\", \"function\": ").and_then(|r| r.strip_suffix('}')).unwrap_or(l))
        .collect();
    format!("List of tools: [{}]", items.join(", "))
}

pub fn lfm_call_text(calls: &[ToolCall]) -> String {
    let parts: Vec<String> = calls.iter().map(|c| format!("{}({})", c.name, c.args.iter().map(|(k, v)| format!("{k}={}", py_str(v))).collect::<Vec<_>>().join(", "))).collect();
    format!("[{}]", parts.join(", "))
}

fn lfm_prompt(tok: &Tokenizer, messages: &[ChatMessage], effort: Effort, tools: Option<&str>, add_gen: bool) -> Result<Vec<u32>, String> {
    let sp = |t: &str| tok.special(t).ok_or(format!("vocabulary has no {t}"));
    let (start, end) = (sp("<|im_start|>")?, sp("<|im_end|>")?);
    let think = (tok.special("<think>"), tok.special("</think>"));
    let mut ids: Vec<u32> = tok.bos.into_iter().collect();
    let mut skip = None;
    if let Some(t) = tools {
        let list = lfm_tool_list(t);
        let head = match messages.iter().position(|m| m.role == "system" || m.role == "developer") {
            Some(i) => {
                skip = Some(i);
                let s = messages[i].content.trim();
                if s.is_empty() { list } else { format!("{s}\n{list}") }
            }
            None => list,
        };
        ids.push(start);
        ids.extend(tok.encode(&format!("system\n{head}")));
        ids.push(end);
        ids.extend(tok.encode("\n"));
    }
    let last_user = messages.iter().rposition(|m| m.role == "user");
    for (i, m) in messages.iter().enumerate() {
        if Some(i) == skip {
            continue;
        }
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        match role {
            "system" | "user" | "tool" => {
                ids.push(start);
                ids.extend(tok.encode(&format!("{role}\n{}", m.content)));
                ids.push(end);
                ids.extend(tok.encode("\n"));
            }
            "assistant" => {
                ids.push(start);
                ids.extend(tok.encode("assistant\n"));
                if let (Some(a), Some(b)) = think {
                    if last_user.map(|u| i > u).unwrap_or(true) && !m.reasoning.trim().is_empty() {
                        ids.push(a);
                        ids.extend(tok.encode(m.reasoning.trim()));
                        ids.push(b);
                    }
                }
                ids.extend(tok.encode(m.content.trim()));
                if !m.tool_calls.is_empty() {
                    ids.push(sp("<|tool_call_start|>")?);
                    ids.extend(tok.encode(&lfm_call_text(&m.tool_calls)));
                    ids.push(sp("<|tool_call_end|>")?);
                }
                ids.push(end);
                ids.extend(tok.encode("\n"));
            }
            other => return Err(format!("unsupported role '{other}'")),
        }
    }
    let _ = effort;
    if add_gen {
        ids.push(start);
        ids.extend(tok.encode("assistant\n"));
    }
    Ok(ids)
}

pub fn chat_prompt_full(tok: &Tokenizer, messages: &[ChatMessage], effort: Effort, tools: Option<&str>, add_gen: bool) -> Result<Vec<u32>, String> {
    if tok.style == ChatStyle::NemoChonk {
        // The pinned template has no separate generation suffix.
        return nemochonk_template::prompt(tok, messages, effort, tools);
    }
    if tok.style == ChatStyle::TekkenRaw {
        return Err("Tekken chat template support is not implemented".into());
    }
    if tok.lfm_tools {
        return lfm_prompt(tok, messages, effort, tools, add_gen);
    }
    if tok.style == ChatStyle::Harmony {
        return harmony_prompt(tok, messages, effort, add_gen);
    }
    if tok.style == ChatStyle::Glm {
        return glm_prompt(tok, messages, effort, add_gen);
    }
    if tok.style == ChatStyle::Gemma {
        return gemma_prompt(tok, messages, effort, add_gen);
    }
    let tools = tools.filter(|_| supports_tools(tok));
    let sp = |t: &str| tok.special(t).ok_or(format!("vocabulary has no {t}"));
    let (start, end, think, think_end) = (sp("<|im_start|>")?, sp("<|im_end|>")?, sp("<think>")?, sp("</think>")?);
    let style = tok.style;
    let mut ids: Vec<u32> = tok.bos.into_iter().collect();
    let sys_msgs: Vec<&ChatMessage> = messages.iter().filter(|m| m.role == "system" || m.role == "developer").collect();
    if style == ChatStyle::Qwen4 || tools.is_some() {
        ids.push(start);
        if style == ChatStyle::Qwen4 {
            ids.extend(tok.encode(&format!("system\nReasoning effort is set to {}.", effort.as_str())));
        } else {
            ids.extend(tok.encode("system\n"));
            if let Some(first) = sys_msgs.first() {
                ids.extend(tok.encode(first.content.trim()));
            }
        }
    }
    if let Some(t) = tools {
        let (tc, tce) = (sp("<tool_call>")?, sp("</tool_call>")?);
        ids.extend(tok.encode("\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function signatures within <tools></tools> XML tags:\n<tools>\n"));
        ids.extend(tok.encode(t));
        ids.extend(tok.encode("</tools>\n\nIf you choose to call a function, use exactly this format:\n"));
        ids.push(tc);
        ids.extend(tok.encode("\n<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n"));
        ids.push(tce);
    }
    if style == ChatStyle::Qwen4 || tools.is_some() {
        ids.push(end);
        ids.extend(tok.encode("\n"));
    }
    let skip_first_sys = style != ChatStyle::Qwen4 && tools.is_some() && !sys_msgs.is_empty();
    let mut sys_seen = false;
    for m in messages {
        let role = if m.role == "developer" { "system" } else { m.role.as_str() };
        if role == "system" && skip_first_sys && !sys_seen {
            sys_seen = true;
            continue;
        }
        match role {
            "system" | "user" => {
                ids.push(start);
                ids.extend(tok.encode(&format!("{role}\n{}", m.content)));
                ids.push(end);
                ids.extend(tok.encode("\n"));
            }
            "assistant" => {
                ids.push(start);
                ids.extend(tok.encode("assistant\n"));
                if style == ChatStyle::Qwen4 {
                    ids.push(think);
                    ids.extend(tok.encode(m.reasoning.trim()));
                    ids.push(think_end);
                }
                ids.extend(tok.encode(m.content.trim()));
                for call in &m.tool_calls {
                    ids.push(sp("<tool_call>")?);
                    let mut s = format!("\n<function={}>\n", call.name);
                    for (k, v) in &call.args {
                        s.push_str(&format!("<parameter={k}>\n{v}\n</parameter>\n"));
                    }
                    s.push_str("</function>\n");
                    ids.extend(tok.encode(&s));
                    ids.push(sp("</tool_call>")?);
                }
                ids.push(end);
                ids.extend(tok.encode("\n"));
            }
            "tool" => {
                ids.push(start);
                ids.extend(tok.encode(&format!("tool\n{}\n", m.content)));
                ids.push(end);
                ids.extend(tok.encode("\n"));
            }
            other => return Err(format!("unsupported role '{other}'")),
        }
    }
    if !add_gen {
        return Ok(ids);
    }
    ids.push(start);
    ids.extend(tok.encode("assistant\n"));
    match style {
        ChatStyle::Qwen4 => {
            ids.push(think);
            if effort == Effort::Off {
                ids.push(think_end);
            }
        }
        ChatStyle::QwenHybrid => {
            ids.push(think);
            if effort == Effort::Off {
                ids.extend(tok.encode("\n\n"));
                ids.push(think_end);
                ids.extend(tok.encode("\n\n"));
            } else {
                ids.extend(tok.encode("\n"));
            }
        }
        ChatStyle::QwenPlain | ChatStyle::Harmony | ChatStyle::Glm | ChatStyle::Gemma | ChatStyle::TekkenRaw | ChatStyle::NemoChonk => {}
        ChatStyle::ThinkPlain => {
            if effort == Effort::Off {
                ids.push(think);
                ids.push(think_end);
            }
        }
    }
    Ok(ids)
}
