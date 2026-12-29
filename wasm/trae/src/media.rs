//! Trae CN 官方图片资源三步上传（v5 / Agent v3 共用）与多模态消息扁平化。
//!
//! 流程对齐官方 IDE：
//! 1. `POST https://api5-normal.mchost.guru/api/ide/v1/get_resource_upload_url`
//! 2. `PUT  https://<upload_host>/<store_uri>`（仅带存储凭证、Content-CRC32 与 Content-Type，不发送账号令牌）
//! 3. `POST https://api5-normal.mchost.guru/api/ide/v1/commit_resource_upload_result`（失败非致命）
//!
//! 仅上传当前活跃轮次（最后一次 assistant 之后及最近连续 user 段）的内联图片，
//! 历史旧图保留文字占位不重复上传；同一账号同一图片 1 小时内复用已上传 `image_id`。

use std::collections::HashMap;

use agent2api_wasm_sdk::{self as sdk, http, json, state::Scope, Error, Result, Value};
use base64::{engine::general_purpose::STANDARD, Engine};

use super::{agent_v3, client, credentials, endpoints, errors, util};

pub const OLD_IMAGE_PLACEHOLDER: &str = "[历史图片（早前轮次已发过，本轮未重新附上）]";
pub const UNSEEN_IMAGE_PLACEHOLDER: &str = "[an image, which this model can't see]";

/// 上游对单次 prompt 文本的硬限制约 500KB（超过即返回 HTTP 403 / 4011 access_rejected [U002]），
/// 预留 JSON 转义与模板余量后按 400 KiB 预算裁剪较早历史。
pub const PROMPT_BUDGET_BYTES: usize = 400 * 1024;

const CACHE_KEY: &str = "uploaded-images";
const CACHE_TTL_MS: i64 = 60 * 60 * 1000;
const CACHE_MAX_ENTRIES: usize = 32;
const MAX_IMAGE_BYTES: usize = 20 * 1024 * 1024;
const MAX_ACTIVE_IMAGES: usize = 24;
const UPLOAD_META_TIMEOUT_MS: u64 = 15_000;
const UPLOAD_PUT_TIMEOUT_MS: u64 = 30_000;
const UPLOAD_COMMIT_TIMEOUT_MS: u64 = 10_000;

const fn make_crc32_table() -> [u32; 256] {
    let mut table = [0u32; 256];
    let mut i = 0u32;
    while i < 256 {
        let mut c = i;
        let mut bit = 0;
        while bit < 8 {
            c = if c & 1 != 0 {
                0xEDB8_8320 ^ (c >> 1)
            } else {
                c >> 1
            };
            bit += 1;
        }
        table[i as usize] = c;
        i += 1;
    }
    table
}

const CRC32_TABLE: [u32; 256] = make_crc32_table();

pub fn crc32(data: &[u8]) -> u32 {
    let mut crc = 0xFFFF_FFFFu32;
    for &byte in data {
        let idx = ((crc ^ u32::from(byte)) & 0xFF) as usize;
        crc = CRC32_TABLE[idx] ^ (crc >> 8);
    }
    !crc
}

pub fn crc32_hex(data: &[u8]) -> String {
    format!("{:08x}", crc32(data))
}

#[derive(Clone, Debug)]
pub struct InlineImage {
    pub data: Vec<u8>,
    pub mime: &'static str,
    pub ext: &'static str,
    pub sha256: String,
}

pub struct FlattenedMediaChat {
    pub prompt: String,
    pub system: String,
    pub images: Vec<InlineImage>,
    /// 本轮最新消息中包含无法上传的图片（如外链 URL 或不支持格式），调用方不得静默吞图。
    pub has_unuploadable: bool,
}

fn image_ext(mime: &str) -> Option<(&'static str, &'static str)> {
    match mime.trim().to_ascii_lowercase().as_str() {
        "image/png" => Some(("image/png", "png")),
        "image/jpeg" | "image/jpg" => Some(("image/jpeg", "jpg")),
        "image/webp" => Some(("image/webp", "webp")),
        "image/gif" => Some(("image/gif", "gif")),
        _ => None,
    }
}

pub fn is_image_part(part: &Value) -> bool {
    let Some(obj) = part.as_object() else {
        return false;
    };
    matches!(
        obj.get("type").and_then(Value::as_str),
        Some("image_url" | "image" | "input_image")
    ) || obj.get("image_url").is_some_and(|v| !v.is_null())
}

fn decode_data_url(raw: &str) -> Option<InlineImage> {
    let rest = raw.trim().strip_prefix("data:")?;
    let (meta, b64) = rest.split_once(',')?;
    let mut segments = meta.split(';');
    let mime_raw = segments.next()?;
    if !segments.any(|seg| seg.trim().eq_ignore_ascii_case("base64")) {
        return None;
    }
    let (mime, ext) = image_ext(mime_raw)?;
    let compact: String = b64.chars().filter(|ch| !ch.is_ascii_whitespace()).collect();
    if compact.is_empty() || compact.len() > MAX_IMAGE_BYTES * 4 / 3 + 16 {
        return None;
    }
    let data = STANDARD.decode(compact.as_bytes()).ok()?;
    if data.is_empty() || data.len() > MAX_IMAGE_BYTES {
        return None;
    }
    let sha256 = util::digest(&data);
    Some(InlineImage {
        data,
        mime,
        ext,
        sha256,
    })
}

pub fn extract_inline_image(part: &Value) -> Option<InlineImage> {
    let obj = part.as_object()?;
    if let Some(url) = obj
        .get("image_url")
        .and_then(Value::as_str)
        .or_else(|| part.pointer("/image_url/url").and_then(Value::as_str))
        .or_else(|| obj.get("url").and_then(Value::as_str))
    {
        return decode_data_url(url);
    }
    // 兼容 Anthropic 风格 { type: "image", source: { type: "base64", media_type, data } }
    if let Some(source) = obj.get("source").and_then(Value::as_object) {
        if source.get("type").and_then(Value::as_str) == Some("base64") {
            let (mime, ext) = image_ext(source.get("media_type").and_then(Value::as_str)?)?;
            let raw = source.get("data").and_then(Value::as_str)?;
            let compact: String = raw.chars().filter(|ch| !ch.is_ascii_whitespace()).collect();
            if compact.is_empty() || compact.len() > MAX_IMAGE_BYTES * 4 / 3 + 16 {
                return None;
            }
            let data = STANDARD.decode(compact.as_bytes()).ok()?;
            if data.is_empty() || data.len() > MAX_IMAGE_BYTES {
                return None;
            }
            let sha256 = util::digest(&data);
            return Some(InlineImage {
                data,
                mime,
                ext,
                sha256,
            });
        }
    }
    None
}

fn part_text(part: &Value) -> &str {
    if let Some(s) = part.as_str() {
        return s;
    }
    let Some(obj) = part.as_object() else {
        return "";
    };
    let kind = obj.get("type").and_then(Value::as_str);
    if matches!(kind, Some("text" | "input_text" | "output_text"))
        || (kind.is_none() && obj.contains_key("text"))
    {
        return obj
            .get("text")
            .or_else(|| obj.get("content"))
            .and_then(Value::as_str)
            .unwrap_or("");
    }
    ""
}

fn role_of(msg: &Value) -> String {
    msg.get("role")
        .and_then(Value::as_str)
        .unwrap_or("user")
        .to_ascii_lowercase()
}

/// 将 OpenAI 消息数组扁平化为单一文本、系统提示词与当前活跃轮次待上传图片清单。
///
/// 当 `sees = true` 时：
/// - 最近一次 assistant 之后（`asked..end`）及最近连续 user 段（`user_from..user_end`）中的内联图片
///   收集到 `images` 并用 `[Image #N]` 占位；
/// - 历史更早轮次的图片保留 `[历史图片（早前轮次已发过，本轮未重新附上）]` 不再上传；
/// - 若 `asked..end` 出现外链或无法解码的图片，置 `has_unuploadable = true`。
pub fn flatten_messages(messages: &[Value], sees: bool) -> Option<FlattenedMediaChat> {
    flatten_inner(messages, sees, TrimWindow::none())
}

/// 在预算内扁平化消息，避免触发上游约 500KB prompt 限制返回 403 / 4011 access_rejected [U002]：
/// 1. 优先压缩或省略较早的工具输出，完整保留 system、全部 user、assistant 文本与最近工具结果；
/// 2. 非工具内容本身已超预算时，退回保留最新 user 与最近尾部消息并省略中间历史；
/// 3. 仍超限时按 UTF-8 边界截断过长文本兜底。
pub fn flatten_messages_within(
    messages: &[Value],
    sees: bool,
    max_bytes: usize,
) -> Option<FlattenedMediaChat> {
    let rendered = render_inner(messages, sees, TrimWindow::none())?;
    if rendered_bytes(&rendered) <= max_bytes {
        return to_flattened(rendered);
    }
    if let Some(fitted) = fit_tool_outputs(rendered, max_bytes) {
        if flattened_bytes(&fitted) <= max_bytes {
            return Some(fitted);
        }
    }
    let prefix_end = messages
        .iter()
        .take_while(|msg| matches!(role_of(msg).as_str(), "system" | "developer"))
        .count();
    let last_user = messages
        .iter()
        .enumerate()
        .skip(prefix_end)
        .rev()
        .find(|(_, msg)| msg.is_object() && role_of(msg) == "user")
        .map(|(idx, _)| idx);
    let Some(user_idx) = last_user else {
        return Some(clamp_flattened(flatten_messages(messages, sees)?, max_bytes));
    };
    let mut user_start = user_idx;
    while user_start > prefix_end && role_of(&messages[user_start - 1]) == "user" {
        user_start -= 1;
    }
    let user_end = user_idx + 1;
    let latest_window = TrimWindow {
        prefix_end,
        keep_user_start: user_start,
        keep_user_end: user_end,
        suffix_from: messages.len(),
    };
    let Some(latest_flat) = flatten_inner(messages, sees, latest_window) else {
        return Some(clamp_flattened(flatten_messages(messages, sees)?, max_bytes));
    };
    if flattened_bytes(&latest_flat) > max_bytes {
        return Some(clamp_flattened(latest_flat, max_bytes));
    }
    let mut best = latest_flat;
    let mut left = (user_idx + 1).min(messages.len());
    let mut right = messages.len();
    while left < right {
        let mid = left + (right - left) / 2;
        let window = TrimWindow {
            prefix_end,
            keep_user_start: user_start,
            keep_user_end: user_end,
            suffix_from: mid,
        };
        let Some(candidate) = flatten_inner(messages, sees, window) else {
            left = mid + 1;
            continue;
        };
        if flattened_bytes(&candidate) <= max_bytes {
            best = candidate;
            right = mid;
        } else {
            left = mid + 1;
        }
    }
    Some(best)
}

#[derive(Clone, Copy)]
struct TrimWindow {
    prefix_end: usize,
    keep_user_start: usize,
    keep_user_end: usize,
    suffix_from: usize,
}

impl TrimWindow {
    fn none() -> Self {
        Self {
            prefix_end: 0,
            keep_user_start: 0,
            keep_user_end: 0,
            suffix_from: 0,
        }
    }

    fn skips(&self, at: usize, role: &str) -> bool {
        at >= self.prefix_end
            && at < self.suffix_from
            && !(at >= self.keep_user_start && at < self.keep_user_end)
            && !matches!(role, "system" | "developer")
    }
}

fn flattened_bytes(flat: &FlattenedMediaChat) -> usize {
    let sep = usize::from(!flat.system.is_empty() && !flat.prompt.is_empty()) * 2;
    flat.system
        .len()
        .saturating_add(flat.prompt.len())
        .saturating_add(sep)
}

fn clamp_flattened(mut flat: FlattenedMediaChat, max_bytes: usize) -> FlattenedMediaChat {
    if flattened_bytes(&flat) <= max_bytes {
        return flat;
    }
    let sep = 2usize;
    let sys_cap = if flat.prompt.is_empty() {
        max_bytes
    } else {
        max_bytes.saturating_sub(sep).min(max_bytes / 3)
    };
    if flat.system.len() > sys_cap {
        flat.system = cap_prefix_with_note(&flat.system, sys_cap, "\n…[系统提示词已截断]");
    }
    let mut prompt_cap = max_bytes.saturating_sub(flat.system.len());
    if !flat.system.is_empty() {
        prompt_cap = prompt_cap.saturating_sub(sep);
    }
    if flat.prompt.len() > prompt_cap {
        flat.prompt = cap_suffix_with_note(&flat.prompt, prompt_cap, "[…已截断较早的过长内容…]\n");
    }
    flat
}

/// 供 v5 纯文本兜底路径使用：把超预算文本按字节裁剪到上限并保留最新内容。
pub fn clamp_prompt_text(text: String, max_bytes: usize) -> String {
    if text.len() <= max_bytes {
        return text;
    }
    cap_suffix_with_note(&text, max_bytes, "[…已截断较早的过长内容…]\n")
}

fn cap_prefix_with_note(text: &str, max_bytes: usize, note: &str) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    if max_bytes <= note.len() {
        return take_utf8_prefix(text, max_bytes).to_string();
    }
    format!("{}{note}", take_utf8_prefix(text, max_bytes - note.len()))
}

fn cap_suffix_with_note(text: &str, max_bytes: usize, note: &str) -> String {
    if text.len() <= max_bytes {
        return text.to_string();
    }
    if max_bytes <= note.len() {
        return take_utf8_suffix(text, max_bytes).to_string();
    }
    let mut out = String::with_capacity(max_bytes);
    out.push_str(note);
    out.push_str(take_utf8_suffix(text, max_bytes - note.len()));
    out
}

fn take_utf8_prefix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut end = max_bytes;
    while end > 0 && !text.is_char_boundary(end) {
        end -= 1;
    }
    &text[..end]
}

fn take_utf8_suffix(text: &str, max_bytes: usize) -> &str {
    if text.len() <= max_bytes {
        return text;
    }
    let mut start = text.len() - max_bytes;
    while start < text.len() && !text.is_char_boundary(start) {
        start += 1;
    }
    &text[start..]
}

struct RenderedChat {
    system: Vec<String>,
    blocks: Vec<RenderedBlock>,
    images: Vec<InlineImage>,
    has_unuploadable: bool,
    omitted: usize,
}

struct RenderedBlock {
    block: String,
    tool: Option<ToolOutput>,
}

impl RenderedBlock {
    fn plain(block: String) -> Self {
        Self { block, tool: None }
    }
}

struct ToolOutput {
    prefix: String,
    content: String,
}

const TOOL_OMITTED_NOTE: &str = "[较早的工具输出已省略以适配输入长度限制]";
const TOOL_TRUNCATED_NOTE: &str = "\n[…工具输出过长，已保留首尾片段…]\n";

fn omitted_notice(omitted: usize) -> String {
    format!("[为适配上游输入长度限制，已省略较早的 {omitted} 条历史消息]")
}

fn joined_bytes(parts: &[String]) -> usize {
    if parts.is_empty() {
        0
    } else {
        parts.iter().map(String::len).sum::<usize>() + 2 * (parts.len() - 1)
    }
}

fn rendered_bytes(rendered: &RenderedChat) -> usize {
    let mut count = rendered.blocks.len();
    let mut prompt_parts = rendered.blocks.iter().map(|b| b.block.len()).sum::<usize>();
    if rendered.omitted > 0 {
        prompt_parts += omitted_notice(rendered.omitted).len();
        count += 1;
    }
    let prompt_len = if count == 0 {
        0
    } else {
        prompt_parts + 2 * (count - 1)
    };
    let system_len = joined_bytes(&rendered.system);
    let sep = usize::from(system_len > 0 && prompt_len > 0) * 2;
    system_len.saturating_add(prompt_len).saturating_add(sep)
}

fn to_flattened(rendered: RenderedChat) -> Option<FlattenedMediaChat> {
    let RenderedChat {
        system,
        blocks,
        images,
        has_unuploadable,
        omitted,
    } = rendered;
    if blocks.is_empty() {
        return None;
    }
    let mut parts: Vec<String> = Vec::with_capacity(blocks.len() + usize::from(omitted > 0));
    if omitted > 0 {
        parts.push(omitted_notice(omitted));
    }
    parts.extend(blocks.into_iter().map(|block| block.block));
    Some(FlattenedMediaChat {
        prompt: parts.join("\n\n"),
        system: system.join("\n\n"),
        images,
        has_unuploadable,
    })
}

fn fit_tool_outputs(rendered: RenderedChat, max_bytes: usize) -> Option<FlattenedMediaChat> {
    let RenderedChat {
        system,
        blocks: source,
        images,
        has_unuploadable,
        ..
    } = rendered;
    if !source.iter().any(|item| item.tool.is_some()) {
        return None;
    }
    let system = system.join("\n\n");
    let count = source.len();
    let sep_bytes = usize::from(!system.is_empty() && count > 0) * 2;
    let mut blocks: Vec<String> = Vec::with_capacity(count);
    let mut restorable: Vec<(usize, usize)> = Vec::new();
    for (idx, item) in source.iter().enumerate() {
        let Some(tool) = &item.tool else {
            blocks.push(item.block.clone());
            continue;
        };
        let minimal = format!("{}{}", tool.prefix, TOOL_OMITTED_NOTE);
        if item.block.len() > minimal.len() {
            restorable.push((idx, item.block.len() - minimal.len()));
            blocks.push(minimal);
        } else {
            blocks.push(item.block.clone());
        }
    }
    let prompt_overhead = if count > 1 { 2 * (count - 1) } else { 0 };
    let baseline = system
        .len()
        .saturating_add(sep_bytes)
        .saturating_add(prompt_overhead)
        .saturating_add(blocks.iter().map(String::len).sum::<usize>());
    if baseline > max_bytes {
        return None;
    }
    let mut remaining = max_bytes - baseline;
    for &(idx, extra) in restorable.iter().rev() {
        if remaining == 0 {
            break;
        }
        let item = &source[idx];
        if remaining >= extra {
            blocks[idx] = item.block.clone();
            remaining -= extra;
            continue;
        }
        let tool = item.tool.as_ref()?;
        let minimal_len = blocks[idx].len();
        let fitted = fit_tool_block(tool, minimal_len.saturating_add(remaining));
        blocks[idx] = fitted;
        break;
    }
    let flat = FlattenedMediaChat {
        prompt: blocks.join("\n\n"),
        system,
        images,
        has_unuploadable,
    };
    (flattened_bytes(&flat) <= max_bytes).then_some(flat)
}

fn fit_tool_block(tool: &ToolOutput, cap: usize) -> String {
    let full = format!("{}{}", tool.prefix, tool.content);
    if full.len() <= cap {
        return full;
    }
    let minimal = format!("{}{}", tool.prefix, TOOL_OMITTED_NOTE);
    if cap <= minimal.len() {
        return minimal;
    }
    let overhead = tool.prefix.len() + TOOL_TRUNCATED_NOTE.len();
    if cap <= overhead {
        return minimal;
    }
    let content_budget = cap - overhead;
    let head_budget = content_budget / 2;
    let tail_budget = content_budget - head_budget;
    let head = take_utf8_prefix(&tool.content, head_budget);
    let tail = take_utf8_suffix(&tool.content, tail_budget);
    let out = format!("{}{}{}{}", tool.prefix, head, TOOL_TRUNCATED_NOTE, tail);
    if out.len() <= cap && out.len() > minimal.len() {
        out
    } else {
        minimal
    }
}

fn flatten_inner(
    messages: &[Value],
    sees: bool,
    window: TrimWindow,
) -> Option<FlattenedMediaChat> {
    to_flattened(render_inner(messages, sees, window)?)
}

fn render_inner(
    messages: &[Value],
    sees: bool,
    window: TrimWindow,
) -> Option<RenderedChat> {
    let mut end = messages.len();
    while end > 0 && role_of(&messages[end - 1]) == "assistant" {
        end -= 1;
    }
    let mut asked = end;
    while asked > 0 && role_of(&messages[asked - 1]) != "assistant" {
        asked -= 1;
    }
    let mut user_end = end;
    while user_end > 0 && role_of(&messages[user_end - 1]) != "user" {
        user_end -= 1;
    }
    let mut user_from = user_end;
    while user_from > 0 && role_of(&messages[user_from - 1]) == "user" {
        user_from -= 1;
    }

    let mut call_names: HashMap<String, String> = HashMap::new();
    for msg in messages {
        for call in msg
            .get("tool_calls")
            .and_then(Value::as_array)
            .into_iter()
            .flatten()
        {
            let id = call.get("id").and_then(Value::as_str).unwrap_or("");
            let name = call
                .pointer("/function/name")
                .or_else(|| call.pointer("/function_call/name"))
                .or_else(|| call.get("name"))
                .and_then(Value::as_str)
                .unwrap_or("");
            if !id.is_empty() && !name.is_empty() {
                call_names.insert(id.to_string(), name.to_string());
            }
        }
    }

    let mut images: Vec<InlineImage> = Vec::new();
    let mut has_unuploadable = false;
    let mut blocks: Vec<RenderedBlock> = Vec::new();
    let mut system: Vec<String> = Vec::new();
    let mut omitted = 0usize;

    for (at, msg) in messages.iter().enumerate() {
        if !msg.is_object() {
            continue;
        }
        let role = role_of(msg);
        if window.skips(at, &role) {
            omitted += 1;
            continue;
        }
        let active = at >= asked || (at >= user_from && at < user_end);
        let text = render_content(
            msg.get("content"),
            sees,
            active,
            at >= asked,
            &mut images,
            &mut has_unuploadable,
        );
        match role.as_str() {
            "system" | "developer" => {
                if !text.is_empty() {
                    system.push(text);
                }
            }
            "user" => {
                blocks.push(RenderedBlock::plain(format!("User: {text}")));
            }
            "assistant" => {
                let mut out = if text.is_empty() {
                    "Assistant:".to_string()
                } else {
                    format!("Assistant: {text}")
                };
                for call in msg
                    .get("tool_calls")
                    .and_then(Value::as_array)
                    .into_iter()
                    .flatten()
                {
                    let fn_obj = call
                        .get("function")
                        .or_else(|| call.get("function_call"))
                        .unwrap_or(call);
                    let name = fn_obj
                        .get("name")
                        .and_then(Value::as_str)
                        .unwrap_or("")
                        .trim();
                    let id = call.get("id").and_then(Value::as_str).unwrap_or("");
                    let args = match fn_obj.get("arguments") {
                        Some(Value::String(s)) => s.clone(),
                        Some(v) if !v.is_null() => v.to_string(),
                        _ => String::new(),
                    };
                    out.push_str(&format!(
                        "\n[Assistant called tool {name} (call_id={id}) with arguments: {args}]"
                    ));
                }
                blocks.push(RenderedBlock::plain(out));
            }
            "tool" | "function" => {
                let id = msg
                    .get("tool_call_id")
                    .and_then(Value::as_str)
                    .unwrap_or("");
                let name = msg
                    .get("name")
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                    .map(str::to_string)
                    .or_else(|| call_names.get(id).cloned())
                    .unwrap_or_default();
                let name_part = if name.is_empty() {
                    String::new()
                } else {
                    format!(", name={name}")
                };
                let prefix = format!("Tool result (call_id={id}{name_part}):\n");
                let block = format!("{prefix}{text}");
                blocks.push(RenderedBlock {
                    block,
                    tool: Some(ToolOutput { prefix, content: text }),
                });
            }
            other => {
                blocks.push(RenderedBlock::plain(format!("{other}: {text}")));
            }
        }
    }

    if blocks.is_empty() {
        return None;
    }
    Some(RenderedChat {
        system,
        blocks,
        images,
        has_unuploadable,
        omitted,
    })
}

fn render_content(
    content: Option<&Value>,
    sees: bool,
    active: bool,
    in_latest_ask: bool,
    images: &mut Vec<InlineImage>,
    has_unuploadable: &mut bool,
) -> String {
    let Some(content) = content else {
        return String::new();
    };
    let parts: Vec<&Value> = match content {
        Value::Null => return String::new(),
        Value::String(s) => return s.trim().to_string(),
        Value::Array(arr) => arr.iter().collect(),
        other => vec![other],
    };
    let mut rendered = Vec::with_capacity(parts.len());
    for part in parts {
        if is_image_part(part) {
            if !sees {
                rendered.push(UNSEEN_IMAGE_PLACEHOLDER.to_string());
            } else if active {
                if let Some(img) = extract_inline_image(part) {
                    if images.len() < MAX_ACTIVE_IMAGES {
                        images.push(img);
                        rendered.push(format!("[Image #{}]", images.len()));
                    } else {
                        rendered.push(OLD_IMAGE_PLACEHOLDER.to_string());
                    }
                } else {
                    if in_latest_ask {
                        *has_unuploadable = true;
                    }
                    rendered.push(OLD_IMAGE_PLACEHOLDER.to_string());
                }
            } else {
                rendered.push(OLD_IMAGE_PLACEHOLDER.to_string());
            }
        } else {
            let text = part_text(part);
            if !text.is_empty() {
                rendered.push(text.to_string());
            }
        }
    }
    rendered.join("\n").trim().to_string()
}

fn cache_binding(secret: &Value) -> String {
    let uid = util::text(secret, &["uid"]);
    if !uid.is_empty() {
        return format!("uid:{uid}");
    }
    credentials::binding(secret)
}

fn load_image_cache(secret: &Value, now_ms: i64) -> HashMap<String, (String, i64)> {
    let mut map = HashMap::new();
    let Ok(state) = sdk::state::get(Scope::Account, CACHE_KEY, 1) else {
        return map;
    };
    if !state.compatible || state.value["binding"].as_str() != Some(cache_binding(secret).as_str()) {
        return map;
    }
    for entry in state.value["items"].as_array().into_iter().flatten() {
        let Some(hash) = entry["hash"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(id) = entry["id"].as_str().filter(|s| !s.is_empty()) else {
            continue;
        };
        let Some(at) = entry["at"].as_i64() else {
            continue;
        };
        if (0..CACHE_TTL_MS).contains(&now_ms.saturating_sub(at)) {
            map.insert(hash.to_string(), (id.to_string(), at));
        }
    }
    map
}

fn save_image_cache(secret: &Value, entries: &HashMap<String, (String, i64)>) {
    let Ok(old) = sdk::state::get(Scope::Account, CACHE_KEY, 1) else {
        return;
    };
    if !old.compatible {
        return;
    }
    let mut sorted: Vec<(&String, &(String, i64))> = entries.iter().collect();
    sorted.sort_by_key(|(_, (_, at))| std::cmp::Reverse(*at));
    sorted.truncate(CACHE_MAX_ENTRIES);
    let items: Vec<Value> = sorted
        .into_iter()
        .map(|(hash, (id, at))| json!({ "hash": hash, "id": id, "at": at }))
        .collect();
    let _ = sdk::state::compare_exchange(
        Scope::Account,
        CACHE_KEY,
        1,
        old.revision,
        json!({ "binding": cache_binding(secret), "items": items }),
        0,
    );
}

fn unwrap_upload_envelope(body: &Value) -> &Value {
    for key in ["Result", "result", "data", "Data"] {
        if let Some(inner) = body.get(key).filter(|v| v.is_object()) {
            if inner.get("store_infos").is_some()
                || inner.get("upload_hosts").is_some()
                || inner.get("success_oids").is_some()
                || inner.get("override_resource_id").is_some()
                || inner.get("overrideResourceId").is_some()
            {
                return inner;
            }
        }
    }
    body
}

fn first_upload_host(value: Option<&Value>) -> Option<String> {
    match value? {
        Value::String(s) => {
            let trimmed = s.trim();
            (!trimmed.is_empty()).then(|| trimmed.to_string())
        }
        Value::Array(items) => items.iter().find_map(|item| match item {
            Value::String(s) => {
                let trimmed = s.trim();
                (!trimmed.is_empty()).then(|| trimmed.to_string())
            }
            Value::Object(map) => ["host", "url", "upload_host", "domain"]
                .iter()
                .find_map(|key| map.get(*key).and_then(Value::as_str))
                .map(str::trim)
                .filter(|s| !s.is_empty())
                .map(str::to_string),
            _ => None,
        }),
        _ => None,
    }
}

fn find_override_id(value: &Value) -> Option<String> {
    match value {
        Value::Object(map) => {
            for key in ["override_resource_id", "overrideResourceId"] {
                if let Some(s) = map
                    .get(key)
                    .and_then(Value::as_str)
                    .map(str::trim)
                    .filter(|s| !s.is_empty())
                {
                    return Some(s.to_string());
                }
            }
            for child in map.values() {
                if let Some(found) = find_override_id(child) {
                    return Some(found);
                }
            }
            None
        }
        Value::Array(items) => items.iter().find_map(find_override_id),
        _ => None,
    }
}

fn build_put_url(host_raw: &str, store_uri: &str) -> Result<String> {
    let uri = store_uri.trim();
    if uri.is_empty() || uri.bytes().any(|b| b.is_ascii_control()) {
        return Err(Error::http(502, "Trae 图片上传地址无效"));
    }
    if uri.starts_with("https://") {
        let parsed = url::Url::parse(uri).map_err(|_| Error::http(502, "Trae 图片上传地址无效"))?;
        if parsed.scheme() != "https" || !parsed.username().is_empty() || parsed.password().is_some() {
            return Err(Error::http(502, "Trae 图片上传地址不安全"));
        }
        return Ok(uri.to_string());
    }
    let trimmed_host = host_raw.trim().trim_end_matches('/');
    if trimmed_host.is_empty() || trimmed_host.bytes().any(|b| b.is_ascii_control()) {
        return Err(Error::http(502, "Trae 图片上传节点缺失"));
    }
    let base = if trimmed_host.starts_with("https://") {
        trimmed_host.to_string()
    } else if trimmed_host.contains("://") {
        return Err(Error::http(502, "Trae 图片上传仅支持 HTTPS 节点"));
    } else {
        format!("https://{trimmed_host}")
    };
    let parsed_base =
        url::Url::parse(&base).map_err(|_| Error::http(502, "Trae 图片上传节点格式无效"))?;
    if parsed_base.scheme() != "https"
        || parsed_base.host_str().is_none()
        || !parsed_base.username().is_empty()
        || parsed_base.password().is_some()
    {
        return Err(Error::http(502, "Trae 图片上传节点格式无效"));
    }
    let clean_uri = uri.trim_start_matches('/');
    if clean_uri.is_empty()
        || clean_uri.contains('\\')
        || clean_uri.split('/').any(|seg| seg == ".." || seg == ".")
    {
        return Err(Error::http(502, "Trae 图片存储路径无效"));
    }
    Ok(format!("{base}/{clean_uri}"))
}

fn post_upload_api(secret: &Value, path: &str, body: &Value, timeout_ms: u64) -> Result<Value> {
    let url = format!("{}{path}", endpoints::BILLING);
    let headers = agent_v3::v3_json_headers(secret)?;
    let response = http::open_timeout("POST", &url, headers, Some(body), timeout_ms)
        .map_err(errors::transport)?;
    let status = response.status;
    let reply = client::read(response)?;
    if !(200..300).contains(&status) || errors::failed(&reply.body) {
        return Err(errors::upstream(status, &reply.body));
    }
    Ok(reply.body)
}

fn upload_one(secret: &Value, image: &InlineImage) -> Result<String> {
    let target = format!("{}.{}", util::uuid()?, image.ext);
    let meta = post_upload_api(
        secret,
        endpoints::UPLOAD_URL,
        &json!({ "targets": [target], "biz_type": "image" }),
        UPLOAD_META_TIMEOUT_MS,
    )?;
    let info = unwrap_upload_envelope(&meta);
    let store = info
        .get("store_infos")
        .and_then(Value::as_array)
        .and_then(|arr| arr.first())
        .filter(|v| v.is_object())
        .ok_or_else(|| Error::http(502, "Trae 图片上传申请缺少存储信息"))?;
    let store_uri = util::text(store, &["store_uri", "storeUri"]);
    let auth = util::text(store, &["auth", "Authorization"]);
    let session_key = util::text(info, &["session_key", "sessionKey"]);
    let mut override_id = util::text(store, &["override_resource_id", "overrideResourceId"]);
    if override_id.is_empty() {
        override_id = find_override_id(info).unwrap_or_default();
    }
    let host = first_upload_host(
        info.get("upload_hosts")
            .or_else(|| info.get("uploadHosts")),
    )
    .unwrap_or_default();
    let put_url = build_put_url(&host, &store_uri)?;

    // 存储直传仅带本次签发的存储凭证与 CRC32，绝不发送用户账号令牌。
    let mut put_headers = serde_json::Map::with_capacity(3);
    if !auth.is_empty() {
        put_headers.insert("Authorization".to_string(), Value::String(auth));
    }
    put_headers.insert("Content-CRC32".to_string(), Value::String(crc32_hex(&image.data)));
    put_headers.insert("Content-Type".to_string(), Value::String(image.mime.to_string()));

    let put_resp = http::open_raw_timeout(
        "PUT",
        &put_url,
        Value::Object(put_headers),
        Some(&image.data),
        UPLOAD_PUT_TIMEOUT_MS,
    )
    .map_err(errors::transport)?;
    let put_status = put_resp.status;
    drop(put_resp);
    if !(200..300).contains(&put_status) {
        return Err(Error::http(502, format!("Trae 图片上传失败（HTTP {put_status}）")));
    }

    // 提交确认非致命：PUT 已落盘时，commit 失败不撤销已成功上传的图片。
    if !session_key.is_empty() {
        let commit_body = json!({
            "oids": [store_uri],
            "success_oids": [store_uri],
            "session_key": session_key,
            "biz_type": "image",
        });
        if let Ok(committed) = post_upload_api(
            secret,
            endpoints::UPLOAD_COMMIT,
            &commit_body,
            UPLOAD_COMMIT_TIMEOUT_MS,
        ) {
            if let Some(id) = find_override_id(&committed) {
                override_id = id;
            }
        }
    }

    if !override_id.is_empty() {
        Ok(override_id)
    } else {
        Ok(store_uri)
    }
}

/// 批量上传当前轮图片并返回 `sha256 -> image_id` 映射；优先复用 1 小时内已上传缓存。
pub fn upload_images(secret: &Value, images: &[InlineImage]) -> Result<HashMap<String, String>> {
    let mut out = HashMap::new();
    if images.is_empty() {
        return Ok(out);
    }
    let now_ms = util::now()?;
    let mut cache = load_image_cache(secret, now_ms);
    let mut dirty = false;

    for img in images {
        if out.contains_key(&img.sha256) {
            continue;
        }
        if let Some((cached_id, _)) = cache.get(&img.sha256) {
            out.insert(img.sha256.clone(), cached_id.clone());
            continue;
        }
        let uploaded_id = upload_one(secret, img)?;
        out.insert(img.sha256.clone(), uploaded_id.clone());
        cache.insert(img.sha256.clone(), (uploaded_id, now_ms));
        dirty = true;
    }

    if dirty {
        save_image_cache(secret, &cache);
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::*;

    const PNG_1X1: &str = "data:image/png;base64,iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==";

    #[test]
    fn crc32_matches_ieee_802_3_standard_vector() {
        assert_eq!(crc32_hex(b"123456789"), "cbf43926");
        assert_eq!(crc32_hex(b""), "00000000");
    }

    #[test]
    fn flattens_only_active_turn_images_and_marks_unuploadable_links() {
        let messages = vec![
            json!({ "role": "system", "content": "You are helpful." }),
            json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "older turn" },
                    { "type": "image_url", "image_url": { "url": PNG_1X1 } }
                ]
            }),
            json!({ "role": "assistant", "content": "seen older" }),
            json!({
                "role": "user",
                "content": [
                    { "type": "text", "text": "current screenshot" },
                    { "type": "image_url", "image_url": { "url": PNG_1X1 } }
                ]
            }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{ "id": "tc1", "function_call": { "name": "read", "arguments": "{}" } }]
            }),
            json!({ "role": "tool", "tool_call_id": "tc1", "content": "ok" }),
        ];

        let flat = flatten_messages(&messages, true).expect("flatten ok");
        assert_eq!(flat.system, "You are helpful.");
        assert!(!flat.has_unuploadable);
        // 旧轮图片不上传，保留历史占位；最新连续 user 段的图片在工具结果续轮中仍被保留上传。
        assert_eq!(flat.images.len(), 1);
        assert_eq!(flat.images[0].mime, "image/png");
        assert_eq!(flat.images[0].ext, "png");
        assert!(flat.prompt.contains(OLD_IMAGE_PLACEHOLDER));
        assert!(flat.prompt.contains("[Image #1]"));

        // 外链图片在最新一轮出现时必须标记 has_unuploadable，绝不静默丢图。
        let with_link = vec![json!({
            "role": "user",
            "content": [
                { "type": "text", "text": "look" },
                { "type": "image_url", "image_url": { "url": "https://example.com/a.png" } }
            ]
        })];
        let link_flat = flatten_messages(&with_link, true).expect("flatten link");
        assert!(link_flat.has_unuploadable);
        assert!(link_flat.images.is_empty());
    }

    #[test]
    fn trims_oldest_history_to_stay_within_prompt_budget() {
        let mut messages = vec![json!({ "role": "system", "content": "keep-system" })];
        for i in 0..40 {
            messages.push(json!({
                "role": "user",
                "content": format!("{} old-turn-{i}", "x".repeat(300))
            }));
            messages.push(json!({ "role": "assistant", "content": "y".repeat(300) }));
        }
        messages.push(json!({ "role": "user", "content": "latest question marker" }));
        let budget = 2048usize;
        let full = flatten_messages(&messages, false).expect("flatten full");
        assert!(flattened_bytes(&full) > budget);
        let fitted = flatten_messages_within(&messages, false, budget).expect("flatten fitted");
        assert_eq!(fitted.system, "keep-system");
        assert!(fitted.prompt.contains("latest question marker"));
        assert!(fitted.prompt.contains("已省略较早的"));
        assert!(flattened_bytes(&fitted) <= budget);
    }

    #[test]
    fn keeps_user_instruction_and_latest_tools_when_trailing_history_is_trimmed() {
        let mut messages = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "task instruction marker" }),
        ];
        for i in 0..30 {
            messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": format!("c{i}"),
                    "type": "function",
                    "function": { "name": "run", "arguments": "{}" }
                }]
            }));
            messages.push(json!({
                "role": "tool",
                "tool_call_id": format!("c{i}"),
                "content": format!("{} tool-output-{i}", "z".repeat(400))
            }));
        }
        let budget = 4096usize;
        let fitted = flatten_messages_within(&messages, false, budget).expect("fitted");
        assert!(flattened_bytes(&fitted) <= budget);
        assert!(fitted.prompt.contains("task instruction marker"));
        assert!(fitted.prompt.contains("tool-output-29"));
        assert!(fitted.prompt.contains("已省略较早的"));
    }

    #[test]
    fn truncates_oversized_latest_message_on_utf8_boundary() {
        let messages = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "中".repeat(2000) }),
        ];
        let budget = 1024usize;
        let fitted = flatten_messages_within(&messages, false, budget).expect("flatten clamped");
        assert!(flattened_bytes(&fitted) <= budget);
        assert!(fitted.prompt.contains("截断"));
        assert!(fitted.prompt.len() <= budget);
    }

    #[test]
    fn compresses_old_tool_outputs_before_dropping_user_or_assistant_history() {
        let messages = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "earlier requirement marker" }),
            json!({ "role": "assistant", "content": "earlier plan marker" }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{ "id": "old", "function": { "name": "read", "arguments": "{}" } }]
            }),
            json!({
                "role": "tool",
                "tool_call_id": "old",
                "content": format!("old-start {} old-middle-marker {}", "o".repeat(10_000), "p".repeat(10_000))
            }),
            json!({ "role": "user", "content": "followup requirement marker" }),
            json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{ "id": "new", "function": { "name": "read", "arguments": "{}" } }]
            }),
            json!({ "role": "tool", "tool_call_id": "new", "content": "latest tool output marker" }),
        ];
        let budget = 4096usize;
        let full = flatten_messages(&messages, false).expect("flatten full");
        assert!(flattened_bytes(&full) > budget);
        let fitted = flatten_messages_within(&messages, false, budget).expect("flatten fitted");
        assert!(flattened_bytes(&fitted) <= budget);
        assert_eq!(fitted.system, "sys");
        assert!(fitted.prompt.contains("earlier requirement marker"));
        assert!(fitted.prompt.contains("earlier plan marker"));
        assert!(fitted.prompt.contains("followup requirement marker"));
        assert!(fitted.prompt.contains("latest tool output marker"));
        assert!(fitted.prompt.contains("已保留首尾片段"));
        assert!(!fitted.prompt.contains("old-middle-marker"));
        assert!(!fitted.prompt.contains("已省略较早的"), "不应整条丢弃历史消息");
    }

    #[test]
    fn omits_old_tool_outputs_when_excerpts_do_not_fit() {
        let mut messages = vec![
            json!({ "role": "system", "content": "sys" }),
            json!({ "role": "user", "content": "task requirement marker" }),
        ];
        for i in 0..4 {
            messages.push(json!({
                "role": "assistant",
                "content": "",
                "tool_calls": [{
                    "id": format!("c{i}"),
                    "function": { "name": "run", "arguments": "{}" }
                }]
            }));
            messages.push(json!({
                "role": "tool",
                "tool_call_id": format!("c{i}"),
                "content": format!("old-output-{i} {}", "q".repeat(5000))
            }));
        }
        let budget = 2048usize;
        let fitted = flatten_messages_within(&messages, false, budget).expect("flatten fitted");
        assert!(flattened_bytes(&fitted) <= budget);
        assert!(fitted.prompt.contains("task requirement marker"));
        assert!(fitted.prompt.contains("old-output-3"));
        assert!(fitted.prompt.contains("较早的工具输出已省略"));
        assert!(!fitted.prompt.contains("已省略较早的"), "不应整条丢弃历史消息");
    }

    #[test]
    fn build_put_url_validates_https_and_rejects_traversal() {
        assert_eq!(
            build_put_url("tos-cn-beijing.volces.com", "tos-cn-i-abc/img.png").unwrap(),
            "https://tos-cn-beijing.volces.com/tos-cn-i-abc/img.png"
        );
        assert_eq!(
            build_put_url("https://tos-d-x-hl.snssdk.com/", "/a/b.jpg").unwrap(),
            "https://tos-d-x-hl.snssdk.com/a/b.jpg"
        );
        assert!(build_put_url("http://insecure.example.com", "a.png").is_err());
        assert!(build_put_url("tos-cn-beijing.volces.com", "../secret").is_err());
        assert!(build_put_url("user:pass@tos-cn-beijing.volces.com", "a.png").is_err());
    }
}
