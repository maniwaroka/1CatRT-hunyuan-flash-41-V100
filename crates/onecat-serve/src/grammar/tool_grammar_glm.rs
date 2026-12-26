// SPDX-License-Identifier: LicenseRef-MITNC-1.0
// Copyright (c) 2025-2026 1CatAI and contributors
// GLM-5 XML `<tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value>...</tool_call>` tool
// grammar builder, matching the chat template and `GlmToolStreamParser`.

use std::fmt::Write as _;

use super::tool_grammar::{
    ToolDefinition, ToolGrammarOptions, append_think_tag_rules, escape_lark_regex_literal,
    lark_literal,
};
use super::tool_grammar_xml::{XmlCallNeeds, XmlCallStyle, emit_tool_call_rules};

const CALL_OPEN: &str = "<tool_call>";
const CALL_CLOSE: &str = "</tool_call>";
const VALUE_CLOSE: &str = "</arg_value>";

/// Generates the GLM tool-call grammar: calls follow each other directly, a string value is
/// written raw, every other value is JSON (`%json` of its schema), as the template renders them.
pub(super) fn build_glm_xml_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> Result<String, String> {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");

    // A free-text prefix before optional calls cannot be told from the start of `<tool_call>` by
    // the token grammar, and `compile_tool_grammar` only asks for mandatory calls.
    if !require_call {
        return Err("the GLM tool grammar only supports mandatory tool calls".to_string());
    }
    let calls = if opts.parallel_tool_calls {
        "fn_call+"
    } else {
        "fn_call"
    };
    // The template writes a newline between the content and the first call.
    let _ = writeln!(g, "body: {}? {calls}", lark_literal("\n"));
    let alts: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
    let _ = writeln!(g, "fn_call: {}", alts.join(" | "));

    let style = XmlCallStyle {
        call_open: &|name| format!("{CALL_OPEN}{name}"),
        call_close: CALL_CLOSE,
        param_open: &|key, _| format!("<arg_key>{key}</arg_key><arg_value>"),
        param_close: VALUE_CLOSE,
        forbidden_close: VALUE_CLOSE,
        forbid_frame_tags: false,
        str_close_rule: "glm_str_close",
        any_param_rule: "glm_any_param",
    };
    let XmlCallNeeds {
        str_close: mut needs_str_close,
        any_param: needs_any_param,
    } = emit_tool_call_rules(&mut g, tools, &style)?;

    if needs_any_param {
        needs_str_close = true;
        let _ = writeln!(
            g,
            "glm_any_param: {} GLM_IDENT {} glm_str_close",
            lark_literal("<arg_key>"),
            lark_literal("</arg_key><arg_value>")
        );
        g.push_str("GLM_IDENT: /[A-Za-z0-9_.\\-]+/\n");
    }
    if needs_str_close {
        let _ = writeln!(
            g,
            "glm_str_close[lazy]: /(.|\\n)*{}/",
            escape_lark_regex_literal(VALUE_CLOSE)
        );
    }
    if opts.allow_optional_think {
        append_think_tag_rules(&mut g);
    }
    Ok(g)
}


/// Generates the Hy4.1 native tool-call grammar. The official Hy4.1 template wraps one or
/// more calls in `<tool_calls:opensource>...</tool_calls:opensource>` and uses
/// GLM-style XML arguments with `:opensource` tag suffixes; parsed by `Hy41ToolStreamParser`.
pub(super) fn build_hy41_xml_lark(
    tools: &[ToolDefinition],
    require_call: bool,
    opts: ToolGrammarOptions,
) -> Result<String, String> {
    let mut g = String::new();
    let start_rhs = if opts.allow_optional_think {
        "think_block? body"
    } else {
        "body"
    };
    let _ = writeln!(g, "start: {start_rhs}");
    if !require_call {
        return Err("the Hy4.1 tool grammar only supports mandatory tool calls".to_string());
    }
    let calls = if opts.parallel_tool_calls {
        "fn_call+"
    } else {
        "fn_call"
    };
    let _ = writeln!(
        g,
        "body: {} WS? {calls} WS? {}",
        lark_literal("<tool_calls:opensource>"),
        lark_literal("</tool_calls:opensource>")
    );
    let alts: Vec<String> = (0..tools.len()).map(|i| format!("call_{i}")).collect();
    let _ = writeln!(g, "fn_call: {}", alts.join(" | "));
    g.push_str("WS: /[ \\t\\r\\n]+/\n");
    let call_open = "<tool_call:opensource>";
    let call_close = "</tool_call:opensource>";
    let key_open = "<arg_key:opensource>";
    let key_close = "</arg_key:opensource>";
    let val_open = "<arg_value:opensource>";
    let val_close = "</arg_value:opensource>";
    let style = XmlCallStyle {
        call_open: &|name| format!("{call_open}{name}"),
        call_close,
        param_open: &|key, _| format!("{key_open}{key}{key_close}{val_open}"),
        param_close: val_close,
        forbidden_close: val_close,
        forbid_frame_tags: false,
        str_close_rule: "hy41_str_close",
        any_param_rule: "hy41_any_param",
    };
    let XmlCallNeeds {
        str_close: mut needs_str_close,
        any_param: needs_any_param,
    } = emit_tool_call_rules(&mut g, tools, &style)?;
    if needs_any_param {
        needs_str_close = true;
        let any_sep = format!("{key_close}{val_open}");
        let _ = writeln!(
            g,
            "hy41_any_param: {} HY41_IDENT {} hy41_str_close",
            lark_literal(key_open),
            lark_literal(&any_sep)
        );
        g.push_str("HY41_IDENT: /[A-Za-z0-9_.\\-]+/\n");
    }
    if needs_str_close {
        let _ = writeln!(
            g,
            "hy41_str_close[lazy]: /(.|\\n)*{}/",
            escape_lark_regex_literal(val_close)
        );
    }
    if opts.allow_optional_think {
        append_think_tag_rules(&mut g);
    }
    Ok(g)
}
