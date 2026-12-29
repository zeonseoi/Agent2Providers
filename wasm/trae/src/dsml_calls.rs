//! DeepSeek 在长上下文或工具发现阶段会把原生工具调用写成 DSML 文本（例如
//! `<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name="ToolSearch">...`），上游未将其转换为
//! `tool_call_delta` 而通过 `output_text_delta` 透传。
//!
//! 本模块负责：
//! 1. 流式过滤：普通正文立即透传；遇到 DSML 标记后暂存到本轮结束再决定解析或原样释放；
//! 2. 解析还原：将完整的 DSML `invoke` 块转换为工具调用，供 v5 的 ToolSearch / DeferExecuteTool
//!    既有编排复用。

use std::collections::HashSet;

use agent2api_wasm_sdk::Value;

const MAX_TEXT_CALL_BUFFER: usize = 1024 * 1024;
const MAX_PARTIAL_TAG: usize = 256;
const TEXT_CALL_NAMES: [&str; 2] = ["ToolSearch", "DeferExecuteTool"];

#[derive(Debug, Clone)]
struct Tag {
    closing: bool,
    name: String,
    attrs: Vec<(String, String)>,
    end: usize,
}

impl Tag {
    fn attr(&self, key: &str) -> Option<&str> {
        self.attrs
            .iter()
            .find(|(k, _)| k == key)
            .map(|(_, v)| v.as_str())
    }
}

fn next_char(s: &str, i: usize) -> Option<(char, usize)> {
    s.get(i..)?.chars().next().map(|c| (c, i + c.len_utf8()))
}

fn skip_ws(s: &str, mut i: usize) -> usize {
    while let Some((c, next)) = next_char(s, i) {
        if c.is_ascii_whitespace() {
            i = next;
        } else {
            break;
        }
    }
    i
}

fn is_bar(c: char) -> bool {
    matches!(c, '|' | '｜')
}

/// 消费一个或多个竖线标记（允许竖线之间夹空白），返回消费后的位置与是否至少消费了一条。
fn consume_bars(s: &str, mut i: usize) -> (usize, bool) {
    let mut any = false;
    loop {
        let j = skip_ws(s, i);
        match next_char(s, j) {
            Some((c, next)) if is_bar(c) => {
                any = true;
                i = next;
            }
            _ => return (i, any),
        }
    }
}

fn parse_tag(s: &str, start: usize) -> Option<Tag> {
    if !s.get(start..)?.starts_with('<') {
        return None;
    }
    let mut i = start + 1;
    i = skip_ws(s, i);
    let mut closing = false;
    if next_char(s, i).is_some_and(|(c, _)| c == '/') {
        closing = true;
        i += 1;
        i = skip_ws(s, i);
    }
    let (next, any) = consume_bars(s, i);
    if !any {
        return None;
    }
    i = skip_ws(s, next);

    let mut matched = 0usize;
    while matched < 4 {
        let (c, next) = next_char(s, i)?;
        let expected = "DSML".as_bytes()[matched] as char;
        if !c.eq_ignore_ascii_case(&expected) {
            return None;
        }
        i = next;
        matched += 1;
    }
    i = skip_ws(s, i);
    let (next, any) = consume_bars(s, i);
    if !any {
        return None;
    }
    i = skip_ws(s, next);
    if next_char(s, i).is_some_and(|(c, _)| c == '/') {
        closing = true;
        i += 1;
        i = skip_ws(s, i);
    }

    let name_start = i;
    while let Some((c, next)) = next_char(s, i) {
        if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
            i = next;
        } else {
            break;
        }
    }
    if i == name_start {
        return None;
    }
    let name = s[name_start..i].to_ascii_lowercase();

    let mut attrs = Vec::new();
    loop {
        i = skip_ws(s, i);
        let (c, next) = next_char(s, i)?;
        if c == '>' {
            return Some(Tag {
                closing,
                name,
                attrs,
                end: next,
            });
        }
        if c == '/' {
            i = skip_ws(s, next);
            if next_char(s, i).is_some_and(|(c, _)| c == '>') {
                return Some(Tag {
                    closing,
                    name,
                    attrs,
                    end: i + 1,
                });
            }
            return None;
        }
        let key_start = i;
        while let Some((c, next)) = next_char(s, i) {
            if c.is_ascii_alphanumeric() || c == '_' || c == '-' {
                i = next;
            } else {
                break;
            }
        }
        if i == key_start {
            return None;
        }
        let key = s[key_start..i].to_ascii_lowercase();
        i = skip_ws(s, i);
        if !next_char(s, i).is_some_and(|(c, _)| c == '=') {
            return None;
        }
        let (_, next) = next_char(s, i)?;
        i = skip_ws(s, next);
        let (quote, next) = next_char(s, i)?;
        if quote != '"' && quote != '\'' {
            return None;
        }
        i = next;
        let value_start = i;
        let mut value_end = None;
        while let Some((c, next)) = next_char(s, i) {
            if c == quote {
                value_end = Some(i);
                i = next;
                break;
            }
            i = next;
        }
        let value_end = value_end?;
        attrs.push((key, s[value_start..value_end].to_string()));
    }
}

fn find_dsml_start(s: &str) -> Option<usize> {
    let mut cursor = 0usize;
    while let Some(rel) = s[cursor..].find('<') {
        let pos = cursor + rel;
        if parse_tag(s, pos).is_some() {
            return Some(pos);
        }
        cursor = pos + 1;
    }
    None
}

fn could_be_dsml_prefix(tail: &str) -> bool {
    if !tail.starts_with('<') {
        return false;
    }
    let mut i = skip_ws(tail, 1);
    if i >= tail.len() {
        return true;
    }
    if next_char(tail, i).is_some_and(|(c, _)| c == '/') {
        i += 1;
        i = skip_ws(tail, i);
        if i >= tail.len() {
            return true;
        }
    }
    let (next, any) = consume_bars(tail, i);
    if !any {
        return false;
    }
    i = skip_ws(tail, next);
    if i >= tail.len() {
        return true;
    }

    let dsml = "DSML";
    let mut matched = 0usize;
    while matched < 4 {
        let Some((c, next)) = next_char(tail, i) else {
            return true;
        };
        let expected = dsml.as_bytes()[matched] as char;
        if !c.eq_ignore_ascii_case(&expected) {
            return false;
        }
        i = next;
        matched += 1;
    }
    i = skip_ws(tail, i);
    if i >= tail.len() {
        return true;
    }
    let (next, any) = consume_bars(tail, i);
    if !any {
        return false;
    }
    i = skip_ws(tail, next);
    if i >= tail.len() {
        return true;
    }
    if next_char(tail, i).is_some_and(|(c, _)| c == '/') {
        i += 1;
        i = skip_ws(tail, i);
        if i >= tail.len() {
            return true;
        }
    }
    while let Some((c, next)) = next_char(tail, i) {
        if c == '>' {
            return false;
        }
        if c.is_ascii_alphanumeric()
            || matches!(c, '_' | '-' | '=' | '"' | '\'' | '/' | '.')
            || c.is_ascii_whitespace()
        {
            i = next;
        } else {
            return false;
        }
    }
    true
}

fn partial_dsml_suffix(s: &str) -> usize {
    let Some(pos) = s.rfind('<') else {
        return 0;
    };
    let tail = &s[pos..];
    if tail.len() <= MAX_PARTIAL_TAG && could_be_dsml_prefix(tail) {
        tail.len()
    } else {
        0
    }
}

/// 查找行首（允许空白缩进）出现的纯文本工具调用，如 `ToolSearch({...})`。
fn find_plain_call_start(s: &str) -> Option<usize> {
    let bytes = s.as_bytes();
    let mut line_start = 0usize;
    loop {
        let mut i = line_start;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        for name in TEXT_CALL_NAMES {
            let name_bytes = name.as_bytes();
            if bytes[i..].starts_with(name_bytes) {
                let mut j = i + name_bytes.len();
                while j < bytes.len() && matches!(bytes[j], b' ' | b'\t') {
                    j += 1;
                }
                if bytes.get(j) == Some(&b'(') {
                    return Some(i);
                }
            }
        }
        match bytes[line_start..].iter().position(|b| *b == b'\n') {
            Some(rel) => line_start += rel + 1,
            None => return None,
        }
    }
}

/// 流式增量末尾可能是纯文本工具调用名（含后续空白）的前半段，需暂存等待下一个分片。
fn partial_plain_call_suffix(s: &str) -> usize {
    let line_start = s.rfind('\n').map(|i| i + 1).unwrap_or(0);
    let bytes = s.as_bytes();
    let mut i = line_start;
    while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
        i += 1;
    }
    if i >= bytes.len() {
        return 0;
    }
    let rest = &s[i..];
    for name in TEXT_CALL_NAMES {
        if rest.len() <= name.len() && name.starts_with(rest) {
            return s.len() - i;
        }
        if let Some(after) = rest.strip_prefix(name) {
            if after.chars().all(|c| c == ' ' || c == '\t') {
                return s.len() - i;
            }
        }
    }
    0
}

/// 流式过滤 DSML 文本：普通正文及时透传，DSML 标记后的内容暂存到本轮结束。
pub struct DsmlStreamFilter {
    enabled: bool,
    disabled: bool,
    pending: String,
    held: Option<String>,
}

impl DsmlStreamFilter {
    pub fn new(enabled: bool) -> Self {
        Self {
            enabled,
            disabled: false,
            pending: String::new(),
            held: None,
        }
    }

    /// 推入一段正文增量，返回当前可以安全透传给客户端的正文。
    pub fn push(&mut self, delta: &str) -> String {
        if !self.enabled || self.disabled {
            return delta.to_string();
        }
        if self.held.is_some() {
            let held = self.held.as_mut().unwrap();
            held.push_str(delta);
            if held.len() <= MAX_TEXT_CALL_BUFFER {
                return String::new();
            }
            let text = self.held.take().unwrap_or_default();
            self.disabled = true;
            return text;
        }

        let mut source = std::mem::take(&mut self.pending);
        source.push_str(delta);
        let dsml_start = find_dsml_start(&source);
        let plain_start = find_plain_call_start(&source);
        let start = match (dsml_start, plain_start) {
            (Some(a), Some(b)) => Some(a.min(b)),
            (a, b) => a.or(b),
        };
        if let Some(start) = start {
            let visible = source[..start].to_string();
            self.held = Some(source[start..].to_string());
            return visible;
        }
        let hold = partial_dsml_suffix(&source).max(partial_plain_call_suffix(&source));
        let split = source.len() - hold;
        let visible = source[..split].to_string();
        self.pending = source[split..].to_string();
        visible
    }

    /// 本轮已出现原生工具调用：停止文本解析并释放此前暂存的文本。
    pub fn release_for_native(&mut self) -> String {
        if !self.enabled || self.disabled {
            return String::new();
        }
        self.disabled = true;
        let mut text = std::mem::take(&mut self.pending);
        if let Some(held) = self.held.take() {
            text.push_str(&held);
        }
        text
    }

    /// 流结束时仍未构成 DSML 前缀的尾部文本。
    pub fn flush_pending(&mut self) -> String {
        std::mem::take(&mut self.pending)
    }

    /// 取走完整 DSML 标记之后的暂存内容，由调用方决定解析为工具调用或原样释放。
    pub fn take_held(&mut self) -> Option<String> {
        self.held.take()
    }
}

fn parse_parameter_tag(tag: &Tag) -> Option<(String, Option<String>)> {
    if tag.attrs.iter().any(|(k, _)| k != "name" && k != "string") {
        return None;
    }
    let name = tag.attr("name").map(str::trim).unwrap_or("");
    if name.is_empty() {
        return None;
    }
    let string_mode = tag.attr("string").map(str::to_string);
    if let Some(mode) = string_mode.as_deref() {
        if !mode.is_empty()
            && !mode.eq_ignore_ascii_case("true")
            && !mode.eq_ignore_ascii_case("false")
        {
            return None;
        }
    }
    Some((name.to_string(), string_mode))
}

fn parse_parameter_value(raw: &str, string_mode: Option<&str>) -> Option<Value> {
    match string_mode {
        Some(mode) if mode.eq_ignore_ascii_case("true") => Some(Value::String(raw.to_string())),
        Some(mode) if mode.eq_ignore_ascii_case("false") || mode.is_empty() => {
            Some(serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string())))
        }
        None => Some(serde_json::from_str::<Value>(raw.trim()).unwrap_or_else(|_| Value::String(raw.to_string()))),
        Some(_) => None,
    }
}

/// 从暂存文本中解析所有完整的 DSML `invoke` 调用。
///
/// 仅当至少解析出一个调用、所有调用均完整闭合且工具名被允许时返回 `Some((calls, rest))`；
/// 否则返回 `None`，调用方应原样保留文本。`rest` 为去掉 DSML 调用块后的剩余正文。
pub fn parse_dsml_calls(
    text: &str,
    allowed: impl Fn(&str) -> bool,
) -> Option<(Vec<(String, Value)>, String)> {
    let mut calls: Vec<(String, Value)> = Vec::new();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut cursor = 0usize;
    while let Some(rel) = text[cursor..].find('<') {
        let pos = cursor + rel;
        let Some(tag) = parse_tag(text, pos) else {
            cursor = pos + 1;
            continue;
        };
        // 模型偶发把后续 invoke 的开标签写成 `</DSML invoke name="...">`（多了 `/`）；
        // 合法闭合的 invoke 不会带 name 属性，因此带 name 的闭合形态按开标签容错解析。
        let malformed_open =
            tag.closing && tag.attr("name").is_some_and(|name| !name.trim().is_empty());
        if (tag.closing && !malformed_open) || tag.name != "invoke" {
            cursor = tag.end;
            continue;
        }
        let name = tag.attr("name").map(str::trim).unwrap_or("");
        if name.is_empty() || !allowed(name) {
            return None;
        }

        let mut j = tag.end;
        let mut args = serde_json::Map::new();
        let mut seen_params = HashSet::new();
        let mut current: Option<(String, Option<String>, usize)> = None;
        let mut closed_at: Option<usize> = None;
        while let Some(rel_lt) = text[j..].find('<') {
            let p = j + rel_lt;
            let Some(t) = parse_tag(text, p) else {
                j = p + 1;
                continue;
            };
            if t.name == "invoke" {
                let next_malformed_open = t.closing
                    && t.attr("name").is_some_and(|name| !name.trim().is_empty());
                if t.closing && !next_malformed_open {
                    // 模型偶发漏写 </parameter> 直接闭合 invoke，先把未闭合参数按已收集值收尾。
                    if let Some((pname, string_mode, value_start)) = current.take() {
                        let value = parse_parameter_value(
                            &text[value_start..p],
                            string_mode.as_deref(),
                        )?;
                        args.insert(pname, value);
                    }
                    closed_at = Some(t.end);
                    break;
                }
                return None;
            }
            if t.name == "parameter" {
                if t.closing {
                    let Some((pname, string_mode, value_start)) = current.take() else {
                        // 模型偶发多写一个孤立的 </parameter>，忽略而不废弃整批调用。
                        if t.attrs.is_empty() {
                            j = t.end;
                            continue;
                        }
                        return None;
                    };
                    let value = parse_parameter_value(&text[value_start..p], string_mode.as_deref())?;
                    args.insert(pname, value);
                    // 模型偶发把上一个参数的关闭标签与下一个参数的开启标签合并成
                    // `</parameter name="params" string="false">`，带属性时同时开启下一个参数。
                    if !t.attrs.is_empty() {
                        let (next_name, next_mode) = parse_parameter_tag(&t)?;
                        if !seen_params.insert(next_name.clone()) {
                            return None;
                        }
                        current = Some((next_name, next_mode, t.end));
                    }
                    j = t.end;
                    continue;
                }
                if current.is_some() {
                    return None;
                }
                let (pname, string_mode) = parse_parameter_tag(&t)?;
                if !seen_params.insert(pname.clone()) {
                    return None;
                }
                current = Some((pname, string_mode, t.end));
                j = t.end;
                continue;
            }
            if t.closing && matches!(t.name.as_str(), "calls" | "tool_calls" | "function_calls")
            {
                return None;
            }
            j = t.end;
        }
        let Some(end) = closed_at else {
            return None;
        };
        spans.push((pos, end));
        calls.push((name.to_string(), Value::Object(args)));
        cursor = end;
    }
    if calls.is_empty() {
        return None;
    }

    let mut rest = String::new();
    let mut pos = 0usize;
    let mut span_idx = 0usize;
    while pos < text.len() {
        if span_idx < spans.len() && pos == spans[span_idx].0 {
            pos = spans[span_idx].1;
            span_idx += 1;
            continue;
        }
        if text.as_bytes()[pos] == b'<' {
            if let Some(tag) = parse_tag(text, pos) {
                pos = tag.end;
                continue;
            }
            if could_be_dsml_prefix(&text[pos..]) {
                break;
            }
        }
        let Some(c) = text[pos..].chars().next() else {
            break;
        };
        rest.push(c);
        pos += c.len_utf8();
    }
    Some((calls, rest.trim().to_string()))
}

fn find_json_object_end(s: &str, start: usize) -> Option<usize> {
    let bytes = s.as_bytes();
    if bytes.get(start) != Some(&b'{') {
        return None;
    }
    let mut depth = 0i32;
    let mut in_string = false;
    let mut escaped = false;
    for (offset, byte) in bytes[start..].iter().enumerate() {
        if in_string {
            if escaped {
                escaped = false;
            } else if *byte == b'\\' {
                escaped = true;
            } else if *byte == b'"' {
                in_string = false;
            }
            continue;
        }
        match byte {
            b'"' => in_string = true,
            b'{' => depth += 1,
            b'}' => {
                depth -= 1;
                if depth == 0 {
                    return Some(start + offset + 1);
                }
            }
            _ => {}
        }
    }
    None
}

/// 解析模型直接写成正文的 `ToolSearch({...})` / `DeferExecuteTool({...})` 文本调用。
///
/// 仅接受行首（可含空白缩进）且参数为合法 JSON 对象的调用；只要出现被允许的调用名却
/// 参数畸形就整体返回 `None`，由调用方原样保留文本，避免静默吞掉正文。
pub fn parse_text_calls(
    text: &str,
    allowed: impl Fn(&str) -> bool,
) -> Option<(Vec<(String, Value)>, String)> {
    let bytes = text.as_bytes();
    let mut spans: Vec<(usize, usize)> = Vec::new();
    let mut calls: Vec<(String, Value)> = Vec::new();
    let mut line_start = 0usize;
    while line_start < bytes.len() {
        let mut i = line_start;
        while i < bytes.len() && matches!(bytes[i], b' ' | b'\t') {
            i += 1;
        }
        for name in TEXT_CALL_NAMES {
            if !text[i..].starts_with(name) {
                continue;
            }
            let mut paren = i + name.len();
            while paren < bytes.len() && matches!(bytes[paren], b' ' | b'\t') {
                paren += 1;
            }
            if bytes.get(paren) != Some(&b'(') {
                continue;
            }
            if !allowed(name) {
                return None;
            }
            let mut arg_start = paren + 1;
            while arg_start < bytes.len() && bytes[arg_start].is_ascii_whitespace() {
                arg_start += 1;
            }
            let arg_end = find_json_object_end(text, arg_start)?;
            let value: Value = serde_json::from_str(&text[arg_start..arg_end]).ok()?;
            if !value.is_object() {
                return None;
            }
            let mut end = arg_end;
            while end < bytes.len() && bytes[end].is_ascii_whitespace() {
                end += 1;
            }
            if bytes.get(end) != Some(&b')') {
                return None;
            }
            end += 1;
            if bytes.get(end) == Some(&b';') {
                end += 1;
            }
            spans.push((i, end));
            calls.push((name.to_string(), value));
            break;
        }
        match bytes[line_start..].iter().position(|b| *b == b'\n') {
            Some(rel) => line_start += rel + 1,
            None => break,
        }
    }
    if calls.is_empty() {
        return None;
    }

    let mut rest = String::new();
    let mut pos = 0usize;
    let mut span_idx = 0usize;
    while pos < text.len() {
        if span_idx < spans.len() && pos == spans[span_idx].0 {
            pos = spans[span_idx].1;
            span_idx += 1;
            continue;
        }
        let ch = text[pos..].chars().next()?;
        rest.push(ch);
        pos += ch.len_utf8();
    }
    Some((calls, rest.trim().to_string()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent2api_wasm_sdk::json;

    fn allow(_: &str) -> bool {
        true
    }

    #[test]
    fn parses_double_bar_dsml_with_spaces_and_multiple_arguments() {
        let text = concat!(
            "准备执行。\n\n",
            "< | | DSML | | calls>\n",
            "< | | DSML | | invoke name=\"DeferExecuteTool\">\n",
            "< | | DSML | | parameter name=\"toolName\" string=\"true\">Bash</ | | DSML | | parameter>\n",
            "< | | DSML | | parameter name=\"params\" string=\"false\">{\"command\":\"echo hi\"}</ | | DSML | | parameter>\n",
            "</ | | DSML | | invoke>\n",
            "</ | | DSML | | calls>",
        );
        let (calls, rest) = parse_dsml_calls(text, allow).expect("应解析成功");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "DeferExecuteTool");
        assert_eq!(
            calls[0].1,
            json!({ "toolName": "Bash", "params": { "command": "echo hi" } })
        );
        assert_eq!(rest, "准备执行。");
    }

    #[test]
    fn parses_v41_single_bar_and_v4_tool_calls_tags() {
        let v41 = concat!(
            "<\u{FF5C}DSML\u{FF5C} calls>",
            "<\u{FF5C}DSML\u{FF5C} invoke name=\"ToolSearch\">",
            "<\u{FF5C}DSML\u{FF5C} parameter name=\"tool_names\" string=\"false\">[\"Bash\",\"Read\"]</\u{FF5C}DSML\u{FF5C} parameter>",
            "</\u{FF5C}DSML\u{FF5C} invoke>",
            "</\u{FF5C}DSML\u{FF5C} calls>",
        );
        let (calls, rest) = parse_dsml_calls(v41, allow).expect("V4.1 格式应解析成功");
        assert_eq!(calls[0].0, "ToolSearch");
        assert_eq!(calls[0].1, json!({ "tool_names": ["Bash", "Read"] }));
        assert_eq!(rest, "");

        let v4 = concat!(
            "<｜DSML｜tool_calls><｜DSML｜invoke name=\"ToolSearch\">",
            "<｜DSML｜parameter name=\"tool_names\" string=\"false\">[\"Bash\"]</｜DSML｜parameter>",
            "</｜DSML｜invoke></｜DSML｜tool_calls>",
        );
        let (calls, _) = parse_dsml_calls(v4, allow).expect("V4 格式应解析成功");
        assert_eq!(calls[0].1, json!({ "tool_names": ["Bash"] }));
    }

    #[test]
    fn filter_streams_plain_text_and_holds_only_dsml_prefixes() {
        let mut filter = DsmlStreamFilter::new(true);
        assert_eq!(filter.push("a < b and <div>x</div>"), "a < b and <div>x</div>");
        assert_eq!(filter.flush_pending(), "");

        assert_eq!(filter.push("hello <"), "hello ");
        assert_eq!(filter.push("3"), "<3");
        assert_eq!(filter.flush_pending(), "");

        assert_eq!(filter.push("查看 <｜｜DS"), "查看 ");
        assert_eq!(filter.push("ML｜｜ calls>"), "");
        assert!(filter.take_held().unwrap().starts_with("<｜｜DSML｜｜ calls>"));
    }

    #[test]
    fn filter_releases_held_text_when_native_tool_call_arrives() {
        let mut filter = DsmlStreamFilter::new(true);
        assert_eq!(filter.push("prose <｜｜DSML｜｜ calls>"), "prose ");
        assert_eq!(filter.release_for_native(), "<｜｜DSML｜｜ calls>");
        assert_eq!(filter.push("<｜｜DSML｜｜ calls>"), "<｜｜DSML｜｜ calls>");
        assert!(filter.take_held().is_none());

        let mut disabled = DsmlStreamFilter::new(false);
        let raw = "<｜｜DSML｜｜ calls>";
        assert_eq!(disabled.push(raw), raw);
    }

    #[test]
    fn parser_rejects_unknown_truncated_or_empty_calls_and_keeps_multiple_invokes() {
        let unknown = concat!(
            "<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name=\"Unknown\">",
            "<｜｜DSML｜｜ parameter name=\"x\" string=\"true\">1</｜｜DSML｜｜ parameter>",
            "</｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>",
        );
        assert!(parse_dsml_calls(unknown, |name| name == "ToolSearch").is_none());

        let truncated = concat!(
            "<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name=\"ToolSearch\">",
            "<｜｜DSML｜｜ parameter name=\"tool_names\" string=\"false\">[\"Bash\"]",
        );
        assert!(parse_dsml_calls(truncated, allow).is_none());
        assert!(parse_dsml_calls("普通文本，没有工具调用", allow).is_none());

        let multiple = concat!(
            "<｜｜DSML｜｜ calls>",
            "<｜｜DSML｜｜ invoke name=\"ToolSearch\"><｜｜DSML｜｜ parameter name=\"tool_names\" string=\"false\">[\"Bash\"]</｜｜DSML｜｜ parameter></｜｜DSML｜｜ invoke>",
            "<｜｜DSML｜｜ invoke name=\"ToolSearch\"><｜｜DSML｜｜ parameter name=\"tool_names\" string=\"false\">[\"Read\"]</｜｜DSML｜｜ parameter></｜｜DSML｜｜ invoke>",
            "</｜｜DSML｜｜ calls>说明",
        );
        let (calls, rest) = parse_dsml_calls(multiple, allow).expect("多 invoke 应解析成功");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[1].1, json!({ "tool_names": ["Read"] }));
        assert_eq!(rest, "说明");
    }

    #[test]
    fn parser_keeps_angle_brackets_inside_parameter_values() {
        let text = concat!(
            "<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">",
            "<｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Bash</｜｜DSML｜｜ parameter>",
            "<｜｜DSML｜｜ parameter name=\"params\" string=\"false\">{\"command\":\"echo \\\"a < b\\\"\"}</｜｜DSML｜｜ parameter>",
            "</｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>",
        );
        let (calls, _) = parse_dsml_calls(text, allow).expect("参数内 '<' 不应破坏解析");
        assert_eq!(
            calls[0].1,
            json!({ "toolName": "Bash", "params": { "command": "echo \"a < b\"" } })
        );
    }
    #[test]
    fn parses_merged_parameter_close_tag_without_calls_open() {
        let text = concat!(
            "<｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n",
            "<｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Bash</｜｜DSML｜｜ parameter name=\"params\" string=\"false\">{\"command\":\"echo hi\"}</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ invoke>\n",
            "</｜｜DSML｜｜ calls>",
        );
        let (calls, rest) = parse_dsml_calls(text, |name| name == "DeferExecuteTool")
            .expect("合并关闭/参数标签且缺少 calls 开头的输出应解析成功");
        assert_eq!(calls.len(), 1);
        assert_eq!(
            calls[0].1,
            json!({ "toolName": "Bash", "params": { "command": "echo hi" } })
        );
        assert_eq!(rest, "");
    }

    #[test]
    fn parses_malformed_slash_invoke_and_stray_parameter_close() {
        let text = concat!(
            "<｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n",
            "<｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Bash</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"params\" string=\"false\">{\"command\":\"echo one\"}</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ invoke>\n",
            "</｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n",
            "<｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Bash</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"params\" string=\"false\">{\"command\":\"echo two\"}</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ invoke>\n",
            "</｜｜DSML｜｜ calls>",
        );
        let (calls, rest) = parse_dsml_calls(text, |name| name == "DeferExecuteTool")
            .expect("带错误斜杠开标签与多余闭合标签的多个 invoke 也应全部还原");
        assert_eq!(calls.len(), 2);
        assert_eq!(
            calls[1].1,
            json!({ "toolName": "Bash", "params": { "command": "echo two" } })
        );
        assert_eq!(rest, "");
    }

    #[test]
    fn parses_malformed_dsml_inside_stream_filter_roundtrip() {
        let mut filter = DsmlStreamFilter::new(true);
        let raw = concat!(
            "<｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n",
            "<｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Bash</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"params\" string=\"false\">{\"command\":\"pwd\"}</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ parameter>\n",
            "</｜｜DSML｜｜ invoke>\n",
            "</｜｜DSML｜｜ calls>",
        );
        assert_eq!(filter.push(raw), "");
        let held = filter.take_held().expect("应暂存 DSML 文本");
        let (calls, rest) = parse_dsml_calls(&held, |name| name == "DeferExecuteTool").expect("应还原工具调用");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, json!({ "toolName": "Bash", "params": { "command": "pwd" } }));
        assert_eq!(rest, "");
    }

    #[test]
    fn parses_unclosed_parameter_before_invoke_close() {
        let raw = concat!(
            "<｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n",
            "<｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Bash</｜｜DSML｜｜ parameter>\n",
            "<｜｜DSML｜｜ parameter name=\"params\" string=\"true\">{\"command\": \"git status --short\", \"risk\": false}</｜｜DSML｜｜ invoke>\n",
            "</｜｜DSML｜｜ invoke>\n",
            "</｜｜DSML｜｜ calls>",
        );
        let mut filter = DsmlStreamFilter::new(true);
        assert_eq!(filter.push(raw), "");
        let held = filter.take_held().expect("应暂存 DSML 文本");
        let (calls, rest) = parse_dsml_calls(&held, |name| name == "DeferExecuteTool")
            .expect("缺少 </parameter> 的 invoke 应能被收尾");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].0, "DeferExecuteTool");
        assert_eq!(calls[0].1["toolName"], json!("Bash"));
        assert_eq!(
            calls[0].1["params"],
            json!("{\"command\": \"git status --short\", \"risk\": false}")
        );
        assert_eq!(rest, "");
    }

    #[test]
    fn parses_plain_text_tool_calls_and_strips_them_from_content() {
        let raw = concat!(
            "我继续逐条比对。\n\n",
            "ToolSearch({\"tool_names\":[\"Bash\",\"Read\"]})\n",
            "DeferExecuteTool({\"toolName\":\"Read\",\"params\":{\"file_path\":\"a.rs\",\"offset\":330,\"limit\":200}})\n",
            "DeferExecuteTool({\"toolName\":\"Bash\",\"params\":{\"command\":\"echo \\\"a } b\\\"\",\"risk\":false}});\n",
        );
        let (calls, rest) = parse_text_calls(raw, allow).expect("纯文本工具调用应解析成功");
        assert_eq!(calls.len(), 3);
        assert_eq!(calls[0].0, "ToolSearch");
        assert_eq!(calls[0].1, json!({ "tool_names": ["Bash", "Read"] }));
        assert_eq!(calls[1].0, "DeferExecuteTool");
        assert_eq!(calls[1].1["params"]["file_path"], json!("a.rs"));
        assert_eq!(calls[2].1["params"]["command"], json!("echo \"a } b\""));
        assert_eq!(rest, "我继续逐条比对。");
        assert!(parse_text_calls("ToolSearch 是工具名，不是调用。", allow).is_none());
        assert!(parse_text_calls("ToolSearch({bad json})", allow).is_none());
        assert!(parse_text_calls("ToolSearch(\"Bash\")", allow).is_none());
    }

    #[test]
    fn filter_holds_streamed_plain_text_tool_calls_across_chunks() {
        let mut filter = DsmlStreamFilter::new(true);
        assert_eq!(filter.push("原文\n\nTo"), "原文\n\n");
        assert_eq!(filter.push("olSearch({\"tool_names\":[\"Bash\"]})"), "");
        let held = filter.take_held().expect("应暂存纯文本工具调用");
        let (calls, rest) = parse_text_calls(&held, allow).expect("应解析暂存的纯文本调用");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0].1, json!({ "tool_names": ["Bash"] }));
        assert_eq!(rest, "");
    }
}
