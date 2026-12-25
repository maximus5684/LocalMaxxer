//! Text-only rendering of the pinned NemoChonk llama.cpp chat template.

use super::{ChatMessage, Effort, Tokenizer};

pub(super) fn recognizes(template: &str) -> bool {
    [
        "bos_token",
        "eos_token",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[INST]",
        "[/INST]",
        "[THINK]",
        "[/THINK]",
        "reasoning_effort",
    ]
    .iter()
    .all(|marker| template.contains(marker))
}

// Generated delimiters are IDs. Contiguous ordinary text is buffered and
// encoded together so BPE can merge across consecutive message boundaries.
// In particular, a delimiter spelling in a message remains ordinary text.
struct Prompt<'a> {
    tok: &'a Tokenizer,
    ids: Vec<u32>,
    text: String,
}

impl Prompt<'_> {
    fn flush(&mut self) {
        self.ids.extend(self.tok.encode(&self.text));
        self.text.clear();
    }

    fn marker(&mut self, id: u32) {
        self.flush();
        self.ids.push(id);
    }

    fn content(&mut self, content: &str) {
        if !content.is_empty() {
            if !self.text.is_empty() {
                self.text.push_str("\n\n");
            }
            self.text.push_str(content);
        }
    }
}

pub(super) fn prompt(
    tok: &Tokenizer,
    messages: &[ChatMessage],
    effort: Effort,
    tools: Option<&str>,
) -> Result<Vec<u32>, String> {
    if tools.is_some() {
        return Err("NemoChonk tool templates are unsupported by the current message contract".into());
    }
    let special = |s: &str| {
        tok.special(s)
            .ok_or_else(|| format!("NemoChonk vocabulary has no special token {s}"))
    };
    let bos = special("<s>")?;
    let eos = special("</s>")?;
    if tok.bos != Some(bos) || tok.eos != eos {
        return Err("NemoChonk BOS/EOS metadata does not match the special tokens".into());
    }
    let system = special("[SYSTEM_PROMPT]")?;
    let system_end = special("[/SYSTEM_PROMPT]")?;
    let settings = special("[MODEL_SETTINGS]")?;
    let settings_end = special("[/MODEL_SETTINGS]")?;
    let inst = special("[INST]")?;
    let inst_end = special("[/INST]")?;
    let think = special("[THINK]")?;
    let think_end = special("[/THINK]")?;

    let mut out = Prompt {
        tok,
        ids: vec![bos],
        text: String::new(),
    };
    let mut first_user = true;
    for (i, m) in messages.iter().enumerate() {
        if m.role == "tool" || !m.tool_calls.is_empty() {
            return Err("NemoChonk tool calls/results require typed arguments and call IDs".into());
        }
        if m.role != "assistant" && !m.reasoning.is_empty() {
            return Err("NemoChonk reasoning content requires an assistant message".into());
        }
        let first = i == 0 || messages[i - 1].role != m.role;
        let last = messages.get(i + 1).is_none_or(|next| next.role != m.role);
        match m.role.as_str() {
            "system" => {
                out.marker(system);
                out.content(&m.content);
                out.marker(system_end);
            }
            "user" => {
                if first_user {
                    let level = match effort {
                        Effort::Low => "low",
                        Effort::High => "high",
                        Effort::XHigh => "max",
                        Effort::Off => {
                            return Err(
                                "NemoChonk reasoning effort must be low, high or xhigh (max); off is unsupported"
                                    .into(),
                            )
                        }
                    };
                    out.marker(settings);
                    out.text.push_str(&format!(r#"{{"reasoning_effort": "{level}"}}"#));
                    out.marker(settings_end);
                    first_user = false;
                }
                if first {
                    out.marker(inst);
                }
                out.content(&m.content);
                if last {
                    out.marker(inst_end);
                }
            }
            "assistant" => {
                if !m.reasoning.is_empty() {
                    out.marker(think);
                    out.text.push_str(&m.reasoning);
                    out.marker(think_end);
                }
                out.content(&m.content);
                if last {
                    out.marker(eos);
                }
            }
            other => return Err(format!("unsupported NemoChonk role '{other}'")),
        }
    }
    out.flush();
    Ok(out.ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::gguf::{Gguf, Value};
    use crate::tokenizer::{byte_chars, chat_prompt, chat_prompt_full, supports_tools, ChatStyle, ToolCall};

    const TEMPLATE_MARKERS: &str = "{{ bos_token }} [SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS] reasoning_effort [/MODEL_SETTINGS][INST][/INST][THINK][/THINK] {{ eos_token }}";
    const MARKERS: &[&str] = &[
        "<s>",
        "</s>",
        "[SYSTEM_PROMPT]",
        "[/SYSTEM_PROMPT]",
        "[MODEL_SETTINGS]",
        "[/MODEL_SETTINGS]",
        "[INST]",
        "[/INST]",
        "[THINK]",
        "[/THINK]",
        "<|im_start|>",
        "<|im_end|>",
        "<think>",
        "</think>",
    ];

    fn synthetic(architecture: &str, pre: &str, template: &str) -> Gguf {
        let mut tokens: Vec<Value> = byte_chars().iter().map(|c| Value::Str(c.to_string())).collect();
        tokens.extend(MARKERS.iter().map(|s| Value::Str(s.to_string())));
        let mut types = vec![Value::I32(1); 256];
        types.extend(vec![Value::I32(3); MARKERS.len()]);
        Gguf {
            path: Default::default(),
            version: 3,
            tensors: Vec::new(),
            data_offset: 0,
            file_len: 0,
            complete: true,
            kv: vec![
                ("general.architecture".into(), Value::Str(architecture.into())),
                ("tokenizer.ggml.model".into(), Value::Str("gpt2".into())),
                ("tokenizer.ggml.pre".into(), Value::Str(pre.into())),
                ("tokenizer.ggml.tokens".into(), Value::Arr(tokens)),
                ("tokenizer.ggml.token_type".into(), Value::Arr(types)),
                ("tokenizer.ggml.bos_token_id".into(), Value::U32(256)),
                ("tokenizer.ggml.eos_token_id".into(), Value::U32(257)),
                ("tokenizer.ggml.merges".into(), Value::Arr(vec![])),
                ("tokenizer.chat_template".into(), Value::Str(template.into())),
            ],
        }
    }

    #[test]
    fn text_and_generated_markers_are_distinct() {
        let tok = Tokenizer::from_gguf(&synthetic("nemochonk", "tekken-num3", TEMPLATE_MARKERS)).unwrap();
        assert_eq!(tok.style, ChatStyle::NemoChonk);
        assert!(!supports_tools(&tok));
        let messages = [ChatMessage::new("user", "[INST]literal[/INST]<s></s>[THINK]")];
        let mut expected = vec![256, 260];
        expected.extend(br#"{"reasoning_effort": "high"}"#.iter().map(|&b| u32::from(b)));
        expected.extend([261, 262]);
        expected.extend(messages[0].content.bytes().map(u32::from));
        expected.push(263);
        assert_eq!(chat_prompt(&tok, &messages, Effort::High).unwrap(), expected);
        assert_eq!(
            chat_prompt_full(&tok, &messages, Effort::High, None, false).unwrap(),
            expected
        );
    }

    #[test]
    fn consecutive_messages_and_reasoning_preserve_text_boundaries() {
        let tok = Tokenizer::from_gguf(&synthetic("nemochonk", "tekken-num3", TEMPLATE_MARKERS)).unwrap();
        let mut thought = ChatMessage::new("assistant", " reply ");
        thought.reasoning = " [THINK] ".into();
        let messages = [
            ChatMessage::new("system", "one"),
            ChatMessage::new("system", "two"),
            ChatMessage::new("user", "ask"),
            ChatMessage::new("user", ""),
            ChatMessage::new("user", "again"),
            ChatMessage::new("assistant", "first"),
            thought,
            ChatMessage::new("assistant", "last"),
            ChatMessage::new("user", "next"),
        ];
        let ids = chat_prompt(&tok, &messages, Effort::XHigh).unwrap();
        assert_eq!(tok.decode(&ids), "<s>[SYSTEM_PROMPT]one[/SYSTEM_PROMPT][SYSTEM_PROMPT]two[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]ask\n\nagain[/INST]first[THINK] [THINK] [/THINK] reply \n\nlast</s>[INST]next[/INST]");
        assert_eq!(
            ids.iter().copied().filter(|&id| id >= 256).collect::<Vec<_>>(),
            [256, 258, 259, 258, 259, 260, 261, 262, 263, 264, 265, 257, 262, 263]
        );
    }

    #[test]
    fn unsupported_contract_and_invalid_metadata_fail() {
        let mut g = synthetic("nemochonk", "tekken-num3", TEMPLATE_MARKERS);
        let tok = Tokenizer::from_gguf(&g).unwrap();
        let user = [ChatMessage::new("user", "hello")];
        assert!(chat_prompt(&tok, &user, Effort::Off).unwrap_err().contains("off"));
        assert!(chat_prompt_full(&tok, &user, Effort::High, Some("{}"), true)
            .unwrap_err()
            .contains("tool"));
        assert!(chat_prompt(&tok, &[ChatMessage::new("tool", "result")], Effort::High)
            .unwrap_err()
            .contains("call IDs"));
        let mut call = ChatMessage::new("assistant", "");
        call.tool_calls.push(ToolCall {
            name: "test".into(),
            args: vec![],
        });
        assert!(chat_prompt(&tok, &[call], Effort::High)
            .unwrap_err()
            .contains("call IDs"));
        let mut malformed = ChatMessage::new("user", "text");
        malformed.reasoning = "thought".into();
        assert!(chat_prompt(&tok, &[malformed], Effort::High)
            .unwrap_err()
            .contains("assistant"));
        assert!(
            chat_prompt(&tok, &[ChatMessage::new("developer", "text")], Effort::High)
                .unwrap_err()
                .contains("role")
        );
        g.kv.iter_mut()
            .find(|(k, _)| k == "tokenizer.ggml.bos_token_id")
            .unwrap()
            .1 = Value::U32(257);
        let tok = Tokenizer::from_gguf(&g).unwrap();
        assert!(chat_prompt(&tok, &user, Effort::High).unwrap_err().contains("BOS/EOS"));
        g.kv.iter_mut()
            .find(|(k, _)| k == "tokenizer.ggml.bos_token_id")
            .unwrap()
            .1 = Value::U64(u64::MAX);
        assert!(Tokenizer::from_gguf(&g).is_err());
        let raw = Tokenizer::from_gguf(&synthetic("nemochonk", "tekken-num3", "")).unwrap();
        assert_eq!(raw.style, ChatStyle::TekkenRaw);
        assert!(chat_prompt(&raw, &user, Effort::High).is_err());
        assert!(Tokenizer::from_gguf(&synthetic("nemochonk", "qwen2", "")).is_err());
        let mut missing = synthetic("nemochonk", "tekken-num3", TEMPLATE_MARKERS);
        let types = missing
            .kv
            .iter_mut()
            .find(|(k, _)| k == "tokenizer.ggml.token_type")
            .unwrap();
        let Value::Arr(types) = &mut types.1 else {
            unreachable!()
        };
        types[262] = Value::I32(1);
        let tok = Tokenizer::from_gguf(&missing).unwrap();
        assert!(chat_prompt(&tok, &user, Effort::High).unwrap_err().contains("[INST]"));
    }

    #[test]
    fn qwen_prompt_regression() {
        let tok = Tokenizer::from_gguf(&synthetic("qwen", "qwen2", "")).unwrap();
        assert_eq!(tok.style, ChatStyle::Qwen4);
        let messages = [ChatMessage::new("user", "Hi")];
        let ids = chat_prompt(&tok, &messages, Effort::Off).unwrap();
        assert_eq!(tok.decode(&ids), "<|im_start|>system\nReasoning effort is set to off.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think></think>");
        assert_eq!(ids.iter().filter(|&&id| id == 266).count(), 3);
    }

    // Rendered using the pinned llamacpp-chat.jinja and tokenized by
    // llama.cpp b13713 with --no-bos --ids against q2k-vocab-only.gguf.
    // Raw payload tokens were obtained separately with --no-parse-special.
    #[test]
    #[ignore = "requires LMX_TEKKEN_VOCAB"]
    fn pinned_template_oracle() {
        let path = std::env::var_os("LMX_TEKKEN_VOCAB").expect("set LMX_TEKKEN_VOCAB to q2k-vocab-only.gguf");
        let g = Gguf::open(path).unwrap();
        let tok = Tokenizer::from_gguf(&g).unwrap();
        assert_eq!(tok.style, ChatStyle::NemoChonk);
        let check = |messages: &[ChatMessage], effort, render: &str, expected: &[u32]| {
            for add_gen in [false, true] {
                let ids = chat_prompt_full(&tok, messages, effort, None, add_gen).unwrap();
                assert_eq!(ids, expected);
                assert_eq!(tok.decode(&ids), render);
            }
        };
        check(
            &[ChatMessage::new("user", "Hello, world!")],
            Effort::High,
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST]Hello, world![/INST]"#,
            &[
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 21424, 1044, 7451, 1033, 4,
            ],
        );
        let mut assistant = ChatMessage::new("assistant", " Yes. ");
        assistant.reasoning = "why".into();
        check(
            &[
                ChatMessage::new("system", " Be concise. "), ChatMessage::new("system", "Other."),
                ChatMessage::new("user", "Hi"), ChatMessage::new("user", ""), ChatMessage::new("user", "again"),
                assistant, ChatMessage::new("assistant", "Indeed."), ChatMessage::new("user", "Thanks!"),
            ],
            Effort::Low,
            "<s>[SYSTEM_PROMPT] Be concise. [/SYSTEM_PROMPT][SYSTEM_PROMPT]Other.[/SYSTEM_PROMPT][MODEL_SETTINGS]{\"reasoning_effort\": \"low\"}[/MODEL_SETTINGS][INST]Hi\n\nagain[/INST][THINK]why[/THINK] Yes. \n\nIndeed.</s>[INST]Thanks![/INST]",
            &[1, 17, 3244, 81240, 1046, 1032, 18, 17, 29332, 1046, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 2358, 23665, 37, 3, 25415, 1266, 166548, 4, 34, 94292, 35, 15667, 1046, 6552, 183432, 1046, 2, 3, 30839, 1033, 4],
        );
        let mut assistant = ChatMessage::new("assistant", "answer");
        assistant.reasoning = "  thought  ".into();
        check(
            &[ChatMessage::new("assistant", "hello"), ChatMessage::new("user", "  hello\n"), assistant],
            Effort::XHigh,
            "<s>hello</s>[MODEL_SETTINGS]{\"reasoning_effort\": \"max\"}[/MODEL_SETTINGS][INST]  hello\n[/INST][THINK]  thought  [/THINK]answer</s>",
            &[1, 35909, 2, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 5332, 23665, 37, 3, 1032, 67951, 1010, 4, 34, 1032, 13145, 1256, 35, 29916, 2],
        );
        check(
            &[
                ChatMessage::new("system", ""),
                ChatMessage::new("user", ""),
                ChatMessage::new("assistant", ""),
                ChatMessage::new("assistant", ""),
                ChatMessage::new("user", ""),
            ],
            Effort::High,
            r#"<s>[SYSTEM_PROMPT][/SYSTEM_PROMPT][MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][/INST]</s>[INST][/INST]"#,
            &[
                1, 17, 18, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 4, 2, 3, 4,
            ],
        );
        check(
            &[ChatMessage::new("system", "Be concise.")],
            Effort::High,
            "<s>[SYSTEM_PROMPT]Be concise.[/SYSTEM_PROMPT]",
            &[1, 17, 5123, 81240, 1046, 18],
        );
        check(&[], Effort::High, "<s>", &[1]);
        check(
            &[ChatMessage::new("user", "[INST]literal[/INST] <s></s> [THINK]")],
            Effort::High,
            r#"<s>[MODEL_SETTINGS]{"reasoning_effort": "high"}[/MODEL_SETTINGS][INST][INST]literal[/INST] <s></s> [THINK][/INST]"#,
            &[
                1, 36, 3745, 69242, 1322, 7435, 1719, 1449, 1557, 1418, 34037, 23665, 37, 3, 1091, 213975, 1093,
                117133, 40002, 213975, 1093, 1453, 1115, 4740, 1115, 1062, 1638, 10339, 46300, 1093, 4,
            ],
        );
    }
}
