// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// 1Cat-VLLM 2.1.0 — Hy4.1 native tool-call streaming parser.
//
// Official Hy4.1 chat template wire format (tags carry an `:opensource` suffix):
//   <tool_calls:opensource>
//     <tool_call:opensource>NAME<arg_key:opensource>KEY</arg_key:opensource><arg_value:opensource>VALUE</arg_value:opensource></tool_call:opensource>
//   </tool_calls:opensource>
// Values use the same string-vs-JSON convention as the GLM parser, so this module
// normalizes the Hy41 tags to the GLM frame and delegates the state machine to
// `GlmToolStreamParser` (including tool-schema type hints and streaming args JSON).

use std::sync::Arc;

use super::glm::GlmToolStreamParser;
use super::tool_schema::ToolParamSchemaIndex;
use super::tools::ToolDelta;

const HY41_TO_GLM: &[(&str, &str)] = &[
    ("<tool_calls:opensource>", ""),
    ("</tool_calls:opensource>", ""),
    ("<tool_call:opensource>", "<tool_call>"),
    ("</tool_call:opensource>", "</tool_call>"),
    ("<arg_key:opensource>", "<arg_key>"),
    ("</arg_key:opensource>", "</arg_key>"),
    ("<arg_value:opensource>", "<arg_value>"),
    ("</arg_value:opensource>", "</arg_value>"),
];

/// Incremental tag translator preserving partial native tags across arbitrary chunks.
struct Hy41TagTranslator {
    pending: String,
}

impl Hy41TagTranslator {
    fn new() -> Self {
        Self { pending: String::new() }
    }

    fn push(&mut self, delta: &str) -> String {
        self.pending.push_str(delta);
        let mut out = String::new();
        loop {
            if self.pending.is_empty() {
                break;
            }
            let mut earliest: Option<(usize, usize)> = None;
            for (idx, (src, _)) in HY41_TO_GLM.iter().enumerate() {
                if let Some(pos) = self.pending.find(src)
                    && earliest.is_none_or(|(best, _)| pos < best)
                {
                    earliest = Some((pos, idx));
                }
            }
            if let Some((pos, idx)) = earliest {
                if pos > 0 {
                    out.push_str(&self.pending[..pos]);
                    self.pending.drain(..pos);
                }
                let (src, dst) = HY41_TO_GLM[idx];
                out.push_str(dst);
                self.pending.drain(..src.len());
                continue;
            }
            // Hold the longest suffix that is a proper prefix of a native tag.
            let mut hold = 0usize;
            for (src, _) in HY41_TO_GLM {
                let max = src.len().min(self.pending.len());
                for len in (1..=max).rev() {
                    if self.pending.as_bytes()[self.pending.len() - len..] == src.as_bytes()[..len] {
                        hold = hold.max(len);
                        break;
                    }
                }
            }
            let emit = self.pending.len().saturating_sub(hold);
            if emit > 0 {
                out.push_str(&self.pending[..emit]);
                self.pending.drain(..emit);
            }
            break;
        }
        out
    }

    fn flush(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }
}

pub(crate) struct Hy41ToolStreamParser {
    translator: Hy41TagTranslator,
    inner: GlmToolStreamParser,
}

impl Hy41ToolStreamParser {
    pub(crate) fn new(schemas: Option<Arc<ToolParamSchemaIndex>>) -> Self {
        Self {
            translator: Hy41TagTranslator::new(),
            inner: GlmToolStreamParser::new(schemas),
        }
    }

    pub(crate) fn has_in_flight_tool_call(&self) -> bool {
        self.inner.has_in_flight_tool_call()
    }

    pub(crate) fn push(&mut self, delta: &str) -> Vec<ToolDelta> {
        let translated = self.translator.push(delta);
        if translated.is_empty() {
            Vec::new()
        } else {
            self.inner.push(&translated)
        }
    }

    pub(crate) fn finish(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        let remaining = self.translator.flush();
        if !remaining.is_empty() {
            out.extend(self.inner.push(&remaining));
        }
        out.extend(self.inner.finish());
        out
    }

    pub(crate) fn finish_truncated(&mut self) -> Vec<ToolDelta> {
        let mut out = Vec::new();
        let remaining = self.translator.flush();
        if !remaining.is_empty() {
            out.extend(self.inner.push(&remaining));
        }
        out.extend(self.inner.finish_truncated());
        out
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use serde_json::{json, Value};

    use crate::parsers::tools::{ToolCallStreamParser, ToolDelta, ToolParserKind};
    use crate::parsers::ToolParamSchemaIndex;

    fn schemas() -> Option<Arc<ToolParamSchemaIndex>> {
        let tools = vec![
            json!({"type": "function", "function": {
                "name": "get_weather",
                "parameters": {"type": "object", "properties": {
                    "city": {"type": "string"},
                    "days": {"type": "integer"}
                }}
            }}),
            json!({"type": "function", "function": {
                "name": "send_note",
                "parameters": {"type": "object", "properties": {
                    "text": {"type": "string"}
                }}
            }}),
        ];
        ToolParamSchemaIndex::from_raw_tools(Some(&tools))
    }

    fn collect(chunks: &[String]) -> (String, Vec<(String, Value)>) {
        let mut parser = ToolCallStreamParser::with_tool_schemas(ToolParserKind::Hy41, schemas());
        let mut events = Vec::new();
        for chunk in chunks {
            events.extend(parser.push(chunk));
        }
        events.extend(parser.finish());
        let mut text = String::new();
        let mut calls: Vec<(String, String)> = Vec::new();
        for ev in events {
            match ev {
                ToolDelta::Text(t) => text.push_str(&t),
                ToolDelta::Start { index, name, .. } => {
                    while calls.len() <= index {
                        calls.push((String::new(), String::new()));
                    }
                    calls[index].0 = name;
                }
                ToolDelta::ArgsDelta { index, delta } => {
                    while calls.len() <= index {
                        calls.push((String::new(), String::new()));
                    }
                    calls[index].1.push_str(&delta);
                }
                ToolDelta::Complete { .. } => {}
            }
        }
        let parsed = calls
            .into_iter()
            .map(|(name, args)| {
                let value: Value = serde_json::from_str(&args)
                    .unwrap_or_else(|e| panic!("bad args {args:?} for {name}: {e}"));
                (name, value)
            })
            .collect();
        (text, parsed)
    }

    #[test]
    fn parses_native_hy41_calls_chunked_and_multi_args() {
        let body = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource><arg_key:opensource>days</arg_key:opensource><arg_value:opensource>3</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let input = format!("Checking.\n{body}");
        let chunks: Vec<String> = input.chars().map(|c| c.to_string()).collect();
        let (text, calls) = collect(&chunks);
        assert_eq!(text.trim(), "Checking.");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "get_weather");
        assert_eq!(calls[0].1, json!({"city": "Paris", "days": 3}));
    }

    #[test]
    fn parses_multiple_native_calls_and_string_value() {
        let body = "<tool_calls:opensource><tool_call:opensource>get_weather<arg_key:opensource>city</arg_key:opensource><arg_value:opensource>Paris</arg_value:opensource></tool_call:opensource><tool_call:opensource>send_note<arg_key:opensource>text</arg_key:opensource><arg_value:opensource>hello world</arg_value:opensource></tool_call:opensource></tool_calls:opensource>";
        let (text, calls) = collect(&[body.to_string()]);
        assert!(text.trim().is_empty());
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0], ("get_weather".to_string(), json!({"city": "Paris"})));
        assert_eq!(calls[1], ("send_note".to_string(), json!({"text": "hello world"})));
    }
}
