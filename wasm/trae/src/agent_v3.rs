//! Trae CN agent-v3（create_agent_task）：旧 llm_utils_chat 对第三方令牌常回 4011，
//! 官方客户端当前走 solo_agent 通道；保留旧通道作为能力不满足时的回退。
//! 请求体使用 AES-256-GCM + x-request-pin/requested-at，会话 UUID 按账号粘滞并可在 4011 前轮换。

use std::collections::{HashMap, HashSet};

use super::{account, credentials, device, errors, events::Decoder, events::Event, headers, util};
use super::catalog::Route;
use super::stream::Output;
use aes::cipher::{BlockEncrypt, KeyInit};
use aes::{Aes256, Block};
use agent2api_wasm_sdk::{self as sdk, http, json, state::Scope, Error, Result, Value};
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};

pub const TASK_URL: &str = "https://api5-normal.mchost.guru/api/agent/v3/create_agent_task";
const BASE_KEY_HEX: &str = "6195f24ca4d430f8a4833de7db8dac37d148a084e7464a351ffa68585c16b955";
const CLIENT_VERSION: &str = "3.4.38";
const CLIENT_VERSION_CODE: &str = "20261124";
const APP_ID: &str = "6eefa01c-1036-4c7e-9ca5-d891f63bfcd8";
const CONV_STATE_KEY: &str = "agent-v3-conversation";

pub struct Request {
    pub headers: Value,
    pub body: Vec<u8>,
    pub(crate) tools: Vec<DeclaredTool>,
}

#[derive(Clone, Debug)]
pub(crate) struct DeclaredTool {
    name: String,
    description: String,
    parameters: Value,
}

struct Sealed {
    body: String,
    pin: String,
    requested_at: String,
}

fn base_key() -> [u8; 32] {
    let bytes = BASE_KEY_HEX.as_bytes();
    let mut key = [0u8; 32];
    for (index, slot) in key.iter_mut().enumerate() {
        let hi = (bytes[index * 2] as char).to_digit(16).unwrap_or(0) as u8;
        let lo = (bytes[index * 2 + 1] as char).to_digit(16).unwrap_or(0) as u8;
        *slot = (hi << 4) | lo;
    }
    key
}

fn shift_one(hi: u64, lo: u64) -> (u64, u64) {
    let lsb = lo & 1;
    let mut next_hi = hi >> 1;
    let next_lo = (lo >> 1) | ((hi & 1) << 63);
    if lsb == 1 {
        next_hi ^= 0xe100_0000_0000_0000;
    }
    (next_hi, next_lo)
}

fn shift_bits(mut hi: u64, mut lo: u64, bits: usize) -> (u64, u64) {
    for _ in 0..bits {
        let next = shift_one(hi, lo);
        hi = next.0;
        lo = next.1;
    }
    (hi, lo)
}

struct GhashTable {
    entries: [[(u64, u64); 16]; 32],
}

impl GhashTable {
    fn new(h: &[u8; 16]) -> Self {
        let mut hi_bytes = [0u8; 8];
        let mut lo_bytes = [0u8; 8];
        hi_bytes.copy_from_slice(&h[..8]);
        lo_bytes.copy_from_slice(&h[8..]);
        let mut basis = [(0u64, 0u64); 4];
        basis[0] = (u64::from_be_bytes(hi_bytes), u64::from_be_bytes(lo_bytes));
        for index in 1..4 {
            basis[index] = shift_one(basis[index - 1].0, basis[index - 1].1);
        }
        let mut nibbles = [(0u64, 0u64); 16];
        for n in 0..16usize {
            let mut value = (0u64, 0u64);
            if n & 8 != 0 {
                value.0 ^= basis[0].0;
                value.1 ^= basis[0].1;
            }
            if n & 4 != 0 {
                value.0 ^= basis[1].0;
                value.1 ^= basis[1].1;
            }
            if n & 2 != 0 {
                value.0 ^= basis[2].0;
                value.1 ^= basis[2].1;
            }
            if n & 1 != 0 {
                value.0 ^= basis[3].0;
                value.1 ^= basis[3].1;
            }
            nibbles[n] = value;
        }
        let mut entries = [[(0u64, 0u64); 16]; 32];
        entries[0] = nibbles;
        for position in 1..32 {
            for n in 0..16 {
                let previous = entries[position - 1][n];
                entries[position][n] = shift_bits(previous.0, previous.1, 4);
            }
        }
        Self { entries }
    }

    fn mul(&self, x_hi: u64, x_lo: u64) -> (u64, u64) {
        let mut z_hi = 0u64;
        let mut z_lo = 0u64;
        for (index, byte) in x_hi.to_be_bytes().iter().enumerate() {
            let high = self.entries[index * 2][(byte >> 4) as usize];
            let low = self.entries[index * 2 + 1][(byte & 0x0f) as usize];
            z_hi ^= high.0 ^ low.0;
            z_lo ^= high.1 ^ low.1;
        }
        for (index, byte) in x_lo.to_be_bytes().iter().enumerate() {
            let high = self.entries[16 + index * 2][(byte >> 4) as usize];
            let low = self.entries[16 + index * 2 + 1][(byte & 0x0f) as usize];
            z_hi ^= high.0 ^ low.0;
            z_lo ^= high.1 ^ low.1;
        }
        (z_hi, z_lo)
    }
}

fn absorb(table: &GhashTable, z: &mut (u64, u64), data: &[u8]) {
    for chunk in data.chunks(16) {
        let mut hi_bytes = [0u8; 8];
        let mut lo_bytes = [0u8; 8];
        let head = chunk.len().min(8);
        hi_bytes[..head].copy_from_slice(&chunk[..head]);
        if chunk.len() > 8 {
            lo_bytes[..chunk.len() - 8].copy_from_slice(&chunk[8..]);
        }
        let x_hi = u64::from_be_bytes(hi_bytes) ^ z.0;
        let x_lo = u64::from_be_bytes(lo_bytes) ^ z.1;
        *z = table.mul(x_hi, x_lo);
    }
}

fn ghash(h: &[u8; 16], aad: &[u8], ct: &[u8]) -> [u8; 16] {
    let table = GhashTable::new(h);
    let mut z = (0u64, 0u64);
    absorb(&table, &mut z, aad);
    absorb(&table, &mut z, ct);
    let mut lens = [0u8; 16];
    lens[..8].copy_from_slice(&((aad.len() as u64) * 8).to_be_bytes());
    lens[8..].copy_from_slice(&((ct.len() as u64) * 8).to_be_bytes());
    absorb(&table, &mut z, &lens);
    let mut out = [0u8; 16];
    out[..8].copy_from_slice(&z.0.to_be_bytes());
    out[8..].copy_from_slice(&z.1.to_be_bytes());
    out
}

fn aes_block(cipher: &Aes256, block: &[u8; 16]) -> [u8; 16] {
    use aes::cipher::generic_array::GenericArray;
    let mut data = GenericArray::clone_from_slice(block);
    cipher.encrypt_block(&mut data);
    let mut out = [0u8; 16];
    out.copy_from_slice(&data);
    out
}

fn seal_bytes(plain: &[u8], salt: &[u8; 8], nonce: &[u8; 12], requested_at: &str) -> String {
    let mut key = base_key();
    for i in 0..8 {
        key[i] ^= salt[i];
    }
    let cipher = Aes256::new_from_slice(&key).expect("AES-256 key length is fixed");
    let h = aes_block(&cipher, &[0u8; 16]);
    let mut j0 = [0u8; 16];
    j0[..12].copy_from_slice(nonce);
    j0[15] = 1;
    let s0 = aes_block(&cipher, &j0);

    let mut ct = Vec::with_capacity(plain.len());
    let mut counter = 2u32;
    const BATCH_BLOCKS: usize = 1024;
    let mut blocks: Vec<Block> = Vec::with_capacity(BATCH_BLOCKS);
    let mut offset = 0usize;
    while offset < plain.len() {
        let end = plain.len().min(offset + BATCH_BLOCKS * 16);
        let chunk = &plain[offset..end];
        let count = chunk.len().div_ceil(16);
        blocks.clear();
        for index in 0..count {
            let mut block = Block::default();
            block[..12].copy_from_slice(nonce);
            block[12..].copy_from_slice(&counter.wrapping_add(index as u32).to_be_bytes());
            blocks.push(block);
        }
        cipher.encrypt_blocks(&mut blocks);
        for (index, chunk_block) in chunk.chunks(16).enumerate() {
            let keystream = &blocks[index];
            for (pos, byte) in chunk_block.iter().enumerate() {
                ct.push(byte ^ keystream[pos]);
            }
        }
        counter = counter.wrapping_add(count as u32);
        offset = end;
    }
    let s = ghash(&h, requested_at.as_bytes(), &ct);
    let mut tag = [0u8; 16];
    for i in 0..16 {
        tag[i] = s0[i] ^ s[i];
    }
    let mut packed = Vec::with_capacity(12 + ct.len() + 16);
    packed.extend_from_slice(nonce);
    packed.extend_from_slice(&ct);
    packed.extend_from_slice(&tag);
    STANDARD.encode(packed)
}

fn seal_request(plain: &str, now_ms: i64) -> Result<Sealed> {
    let salt: [u8; 8] = util::random(8)?
        .try_into()
        .map_err(|_| Error::http(500, "Trae 请求盐长度无效"))?;
    let nonce: [u8; 12] = util::random(12)?
        .try_into()
        .map_err(|_| Error::http(500, "Trae 请求随机数长度无效"))?;
    let requested_at = (now_ms / 1000).max(0).to_string();
    let body = seal_bytes(plain.as_bytes(), &salt, &nonce, &requested_at);
    Ok(Sealed {
        body,
        pin: util::hex(&salt),
        requested_at,
    })
}

fn platform_profile_for(os: &str) -> (&'static str, &'static str, &'static str, &'static str) {
    match os {
        "mac" => ("mac", "macOS", "macOS", "zsh"),
        "linux" => ("linux", "Linux", "Linux", "bash"),
        "windows" | "win" => ("windows", "Windows", "Windows 10", "powershell7+"),
        _ => ("other", "Other", "Other", "sh"),
    }
}

fn platform_profile() -> Result<(&'static str, &'static str, &'static str, &'static str)> {
    Ok(platform_profile_for(headers::platform()?))
}

fn request_headers(secret: &Value, sealed: &Sealed, now_ms: i64) -> Result<Value> {
    let token = credentials::token(secret)?;
    let uid = util::text(secret, &["uid"]);
    let device_id = device::ug_device_id(secret);
    let machine_id = util::text(secret, &["machineId"]);
    let (device_type, _, os_version, _) = platform_profile()?;
    let trace = util::random_hex(16)?;
    let span = &trace[..16];
    let request_uuid = util::uuid()?;
    Ok(json!({
        "Content-Type": "application/json",
        "Accept": "text/event-stream",
        "User-Agent": "TraeClient/TTNet",
        "Authorization": format!("Cloud-IDE-JWT {token}"),
        "X-Cloudide-Token": token,
        "X-Ide-Token": token,
        "X-Uid": uid,
        "X-App-Id": APP_ID,
        "X-App-Version": CLIENT_VERSION,
        "App-Version": CLIENT_VERSION,
        "X-Ide-Version": CLIENT_VERSION,
        "X-App-Version-Code": CLIENT_VERSION_CODE,
        "X-Ide-Version-Code": CLIENT_VERSION_CODE,
        "X-Ide-Version-Type": "stable",
        "X-Plugin-Channel": "stable_cn",
        "Package-Type": "stable_cn",
        "X-Device-Id": device_id,
        "X-Machine-Id": machine_id,
        "X-Device-Type": device_type,
        "X-OS-Version": os_version,
        "Request-Traffic-Type": "prod",
        "X-User-Region": "CN",
        "X-Harness": "1",
        "X-Bridge-Transport": "aha",
        "X-Agent-Host-Type": "0",
        "X-Lgw-Req-Sdk-Type": "3",
        "X-Custom-Trace-Id": trace,
        "Traceparent": format!("00-{trace}-{span}-01"),
        "X-Flow-Traceparent": format!("04-{trace}-{span}-01"),
        "X-Request-Id": format!("req_{request_uuid}"),
        "X-Trae-Request-Id": request_uuid,
        "X-Request-Pin": sealed.pin,
        "X-Requested-At": sealed.requested_at,
        "X-Requested-At-Ms": now_ms.to_string(),
    }))
}

fn part_image_url(part: &Value) -> Option<String> {
    let Value::Object(fields) = part else {
        return None;
    };
    if let Some(raw) = fields.get("image_url") {
        if let Some(url) = raw.as_str().filter(|u| !u.trim().is_empty()) {
            return Some(url.trim().to_string());
        }
        if let Some(url) = raw.get("url").and_then(Value::as_str).filter(|u| !u.trim().is_empty()) {
            return Some(url.trim().to_string());
        }
    }
    let kind = fields.get("type").and_then(Value::as_str).unwrap_or("");
    if matches!(kind, "image_url" | "input_image" | "image") {
        for key in ["url", "image", "data"] {
            if let Some(url) = fields.get(key).and_then(Value::as_str).filter(|u| !u.trim().is_empty()) {
                return Some(url.trim().to_string());
            }
        }
        if fields.contains_key("image_url") {
            return Some(String::new());
        }
    }
    None
}

fn collect_part_text(part: &Value, out: &mut Vec<String>, urls: &mut Vec<String>) {
    match part {
        Value::String(text) => {
            if !text.is_empty() {
                out.push(text.clone());
            }
        }
        Value::Object(fields) => {
            if let Some(url) = part_image_url(part) {
                if url.is_empty() {
                    out.push("[图片]".to_string());
                } else {
                    urls.push(url);
                    out.push(format!("[图片 #{}]", urls.len()));
                }
                return;
            }
            for key in ["text", "content"] {
                if let Some(value) = fields.get(key) {
                    match value {
                        Value::String(text) => {
                            if !text.is_empty() {
                                out.push(text.clone());
                                return;
                            }
                        }
                        Value::Array(_) | Value::Object(_) => {
                            let mut nested = Vec::new();
                            collect_content_text(value, &mut nested, urls);
                            if !nested.is_empty() {
                                out.push(nested.join("\n"));
                                return;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
        _ => {}
    }
}

fn collect_content_text(content: &Value, out: &mut Vec<String>, urls: &mut Vec<String>) {
    match content {
        Value::String(text) => {
            if !text.is_empty() {
                out.push(text.clone());
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_part_text(item, out, urls);
            }
        }
        Value::Object(_) => collect_part_text(content, out, urls),
        _ => {}
    }
}

fn content_text(content: &Value, urls: &mut Vec<String>) -> String {
    let mut parts = Vec::new();
    collect_content_text(content, &mut parts, urls);
    parts.join("\n").trim().to_string()
}

fn call_function(call: &Value) -> &Value {
    call.get("function")
        .or_else(|| call.get("function_call"))
        .filter(|value| value.is_object())
        .unwrap_or(call)
}

fn flatten_messages(body: &Value) -> Result<(String, String, Vec<String>)> {
    let messages = body["messages"].as_array().ok_or_else(|| Error::http(400, "Trae 请求必须包含 messages 数组"))?;
    let mut call_names: HashMap<String, String> = HashMap::new();
    for message in messages {
        if let Some(calls) = message["tool_calls"].as_array() {
            for call in calls {
                let id = call["id"].as_str().unwrap_or("");
                let function = call_function(call);
                let name = function["name"].as_str().unwrap_or("");
                if !id.is_empty() && !name.is_empty() {
                    call_names.insert(id.to_string(), name.to_string());
                }
            }
        }
    }
    let mut blocks: Vec<String> = Vec::new();
    let mut system_texts: Vec<String> = Vec::new();
    let mut image_urls: Vec<String> = Vec::new();
    let mut seen_non_system = false;
    for message in messages {
        if !message.is_object() {
            continue;
        }
        let role = message["role"].as_str().unwrap_or("user").trim().to_ascii_lowercase();
        if role == "system" || role == "developer" {
            let text = content_text(&message["content"], &mut image_urls);
            if !text.is_empty() {
                system_texts.push(text);
            }
            continue;
        }
        seen_non_system = true;
        let text = content_text(&message["content"], &mut image_urls);
        match role.as_str() {
            "user" => blocks.push(format!("User: {text}")),
            "assistant" => {
                let mut out = if text.is_empty() {
                    "Assistant:".to_string()
                } else {
                    format!("Assistant: {text}")
                };
                if let Some(calls) = message["tool_calls"].as_array() {
                    for call in calls {
                        if !call.is_object() {
                            continue;
                        }
                        let function = call_function(call);
                        let name = function["name"]
                            .as_str()
                            .or_else(|| call["name"].as_str())
                            .unwrap_or("")
                            .trim();
                        let args = function
                            .get("arguments")
                            .or_else(|| call.get("arguments"))
                            .or_else(|| call.get("args"));
                        let args_text = match args {
                            None | Some(Value::Null) => String::new(),
                            Some(Value::String(value)) => value.clone(),
                            Some(value) => value.to_string(),
                        };
                        let id = call["id"].as_str().unwrap_or("");
                        out.push_str(&format!(
                            "\n[Assistant called tool {name} (call_id={id}) with arguments: {args_text}]"
                        ));
                    }
                }
                blocks.push(out);
            }
            "tool" | "function" => {
                let id = message["tool_call_id"]
                    .as_str()
                    .or_else(|| message["id"].as_str())
                    .unwrap_or("");
                let name = message["name"]
                    .as_str()
                    .filter(|v| !v.is_empty())
                    .or_else(|| call_names.get(id).map(String::as_str))
                    .unwrap_or("")
                    .trim();
                let label = if name.is_empty() {
                    format!("Tool result (call_id={id})")
                } else {
                    format!("Tool result (call_id={id}, name={name})")
                };
                blocks.push(format!("{label}:\n{text}"));
            }
            other => blocks.push(format!("{}: {text}", if other.is_empty() { "user" } else { other })),
        }
    }
    if !seen_non_system || blocks.is_empty() {
        return Err(Error::http(400, "Trae agent-v3 请求缺少非系统消息").with_code("trae_agent_v3_unavailable"));
    }
    Ok((blocks.join("\n\n"), system_texts.join("\n\n"), image_urls))
}

fn tool_declaration(body: &Value) -> (Value, Value, Vec<DeclaredTool>) {
    let mut choice_name: Option<String> = None;
    match body.get("tool_choice") {
        Some(Value::String(choice)) => {
            let low = choice.trim().to_ascii_lowercase();
            if low == "none" {
                return (json!([]), json!({}), Vec::new());
            }
            if !low.is_empty() && !matches!(low.as_str(), "auto" | "required" | "any") {
                choice_name = Some(choice.trim().to_string());
            }
        }
        Some(Value::Object(fields)) => {
            let function = fields
                .get("function")
                .filter(|v| v.is_object())
                .unwrap_or(body.get("tool_choice").unwrap());
            if let Some(name) = function.get("name").and_then(Value::as_str).map(str::trim) {
                if !name.is_empty() {
                    choice_name = Some(name.to_string());
                }
            }
        }
        _ => {}
    }
    let mut specs: Vec<Value> = Vec::new();
    let mut names: Vec<String> = Vec::new();
    let mut declared: Vec<DeclaredTool> = Vec::new();
    let mut seen: HashSet<String> = HashSet::new();
    if let Some(tools) = body["tools"].as_array() {
        for tool in tools {
            if !tool.is_object() {
                continue;
            }
            let function = tool.get("function").filter(|v| v.is_object()).unwrap_or(tool);
            let name = function["name"].as_str().map(str::trim).unwrap_or("");
            if name.is_empty() || !seen.insert(name.to_string()) {
                continue;
            }
            if choice_name.as_deref().is_some_and(|choice| choice != name) {
                continue;
            }
            let description = function["description"].as_str().unwrap_or("");
            let empty_schema = json!({"type":"object","properties":{}});
            let (parameters, schema) = match function.get("parameters") {
                Some(Value::String(raw)) => match serde_json::from_str::<Value>(raw) {
                    Ok(parsed) if parsed.is_object() => (parsed, raw.clone()),
                    _ => (empty_schema.clone(), empty_schema.to_string()),
                },
                Some(value) if value.is_object() => (value.clone(), value.to_string()),
                _ => (empty_schema.clone(), empty_schema.to_string()),
            };
            specs.push(json!({
                "name": name,
                "full_label": format!("client_{name}"),
                "description": description,
                "input_schema": schema,
            }));
            names.push(name.to_string());
            declared.push(DeclaredTool {
                name: name.to_string(),
                description: description.to_string(),
                parameters,
            });
        }
    }
    if specs.is_empty() {
        return (json!([]), json!({}), Vec::new());
    }
    (
        json!([{ "server_name": "client", "defer_loading_server_name": "client", "tools": specs }]),
        json!({ "client": names }),
        declared,
    )
}

fn civil_from_days(days: i64) -> (i64, u32, u32) {
    let z = days + 719468;
    let era = (if z >= 0 { z } else { z - 146096 }) / 146097;
    let doe = (z - era * 146097) as u64;
    let yoe = (doe - doe / 1460 + doe / 36524 - doe / 146096) / 365;
    let y = yoe as i64 + era * 400;
    let doy = doe - (365 * yoe + yoe / 4 - yoe / 100);
    let mp = (5 * doy + 2) / 153;
    let d = doy - (153 * mp + 2) / 5 + 1;
    let m = if mp < 10 { mp + 3 } else { mp - 9 };
    (y + if m <= 2 { 1 } else { 0 }, m as u32, d as u32)
}

fn local_date_parts(now_ms: i64) -> (String, String, String) {
    let days = (now_ms / 1000 + 8 * 3600).div_euclid(86400);
    let (year, month, day) = civil_from_days(days);
    let weekday = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
        [((days + 3).rem_euclid(7)) as usize];
    (
        format!("{year:04}-{month:02}-{day:02}"),
        format!("{year:04}{month:02}{day:02} 00:00:00, {weekday}"),
        "".to_string(),
    )
}

fn render_variables(
    uid: &str,
    device_id: &str,
    model_key: &str,
    prompt: &str,
    now_ms: i64,
) -> Value {
    let (date, current_time, _) = local_date_parts(now_ms);
    let platform = platform_profile().unwrap_or(("windows", "Windows", "Windows 10", "powershell7+"));
    let (system_type, os_version, shell) = (platform.1, platform.2, platform.3);
    let user_key = if device_id.is_empty() { uid } else { device_id };
    let mut variables = json!({
        "agent_name": "Agent",
        "agent_type": "solo_agent",
        "is_solo_mode": true,
        "is_in_chat_mode": false,
        "is_in_plan_v2": true,
        "finish_tool_name": "finish",
        "response_can_be_text": true,
        "native_function_call": true,
        "is_auto_mode": false,
        "powered_by": model_key,
        "date": date,
        "current_time": current_time,
        "user_timezone": "Asia/Shanghai",
        "workspace_folder": "",
        "workspace_folders": "",
        "workspace_rule": "",
        "global_rule": "",
        "left_turns": null,
        "enable_multi_agent_reader": false,
        "sub_agents": null,
        "parent_agent_instruction": null,
        "user_auto_run_prompt": null,
        "custom_agent_prompt": Value::Null,
        "system_type": system_type,
        "locale": "zh-cn",
        "language_settings": "zh-cn",
        "environment_context": "",
        "os_version": os_version,
        "available_commands": null,
        "actived_environments": "",
        "supported_environments": "",
        "init_env_enabled": "true",
        "has_terminal_info": true,
        "max_terminals_count": 5,
        "available_terminals_count": 0,
        "available_terminals": "<available_terminal>\nNo available terminals. Running command will automatically create a new terminal.\n</available_terminal>",
        "terminal_shell_type": shell,
    });
    let tail = json!({
        "memory_info": null,
        "project_chat_memory_folder": "",
        "chat_memory_folder": "",
        "project_id_for_chat_memory": "",
        "enable_chat_memory_with_history": false,
        "enable_todo_list": true,
        "empty_todo_list": true,
        "current_filename": "",
        "brand": "Trae",
        "hash_workspace": false,
        "hash_code": 0,
        "hash_file": 0,
        "hash_folder": 0,
        "is_command": false,
        "identifier": "",
        "is_inline_chat": false,
        "badge_clickable": true,
        "workspace_path": "",
        "file_path": null,
        "is_workspace_folder_changed": false,
        "is_worktree": false,
        "home_dir": "",
        "unique_user_id": user_key,
        "workspace_id": "",
        "user_data_dir": "",
        "skills_dir": null,
        "vm_session_base_dir": null,
        "work_dir": null,
        "upload_dir": null,
        "design_libraries_dir": null,
        "enable_terminal_tool": null,
        "enable_plan_mode": null,
        "language": "",
        // solo_agent 读取 input 作为用户提示词；raw_input 留空，避免把长上下文重复打包进请求体。
        "raw_input": "",
        "input": prompt,
        "doc_type": "",
        "sandbox_mode_enabled": "true",
        "sandbox_filesystem_config": "",
        "sandbox_network_config": null,
        "ralph_loop_context": null,
        "is_scheduled_task": null,
    });
    if let (Some(map), Some(tail)) = (variables.as_object_mut(), tail.as_object()) {
        for (key, value) in tail {
            map.insert(key.clone(), value.clone());
        }
    }
    variables
}

struct ContextPlan {
    raw_rules: Value,
    input: String,
    user_input: Option<String>,
}

const MAX_RAW_RULE_BYTES: usize = 60_000;

fn mode_type_for(route: &Route) -> i64 {
    let is_max = route.max_window.is_some()
        || route
            .model_name
            .as_deref()
            .is_some_and(|name| name.ends_with("__max"));
    if is_max { 2 } else { 0 }
}

fn context_plan(system_prompt: &str, prompt: &str) -> ContextPlan {
    if system_prompt.is_empty() {
        return ContextPlan {
            raw_rules: json!([]),
            input: prompt.to_string(),
            user_input: None,
        };
    }
    // 上游 raw_rules 按 UTF-8 字节累计预算：达到 60,000 字节后该条及后续规则会被静默替换为省略提示。
    if system_prompt.len() < MAX_RAW_RULE_BYTES {
        return ContextPlan {
            raw_rules: json!([{
                "file_path": "SYSTEM_INSTRUCTIONS.md",
                "content": system_prompt,
                "rule_type": "always_apply",
            }]),
            input: prompt.to_string(),
            user_input: None,
        };
    }
    // 超预算时改由 variables.user_input 承载规则块并保留用户问题（该变量非空时会取代 input 成为正文）。
    let user_input = format!(
        "<system-reminder>\n<rules>\n<user_rules description=\"These are rules set by the user that you should follow if appropriate.\">\n{system_prompt}\n</user_rules>\n\n</rules>\n</system-reminder>\n\n{prompt}"
    );
    ContextPlan {
        raw_rules: json!([]),
        input: String::new(),
        user_input: Some(user_input),
    }
}

fn build_task_body(
    secret: &Value,
    route: &Route,
    chat_body: &Value,
    conversation_id: &str,
    now_ms: i64,
) -> Result<(Value, Vec<DeclaredTool>)> {
    build_task_body_with(
        secret,
        route,
        chat_body,
        conversation_id,
        now_ms,
        &|urls| super::images_v3::resolve_images(secret, urls),
        &util::random_hex,
    )
}

fn build_task_body_with(
    secret: &Value,
    route: &Route,
    chat_body: &Value,
    conversation_id: &str,
    now_ms: i64,
    uploader: &dyn Fn(&[String]) -> Result<Vec<String>>,
    rand_hex: &dyn Fn(usize) -> Result<String>,
) -> Result<(Value, Vec<DeclaredTool>)> {
    let token = credentials::token(secret)?;
    let uid = util::text(secret, &["uid"]);
    let device_id = device::ug_device_id(secret);
    let machine_id = util::text(secret, &["machineId"]);
    if uid.is_empty() || !device::is_15_digits(&device_id) || !device::is_64_hex(&machine_id) {
        return Err(Error::http(500, "Trae agent-v3 缺少可用账号设备标识").with_code("trae_agent_v3_unavailable"));
    }
    let config_name = route.config_name.trim();
    if config_name.is_empty() {
        return Err(Error::http(400, "Trae agent-v3 缺少模型配置名").with_code("trae_agent_v3_unavailable"));
    }
    let (prompt, system_prompt, image_urls) = flatten_messages(chat_body)?;
    let plan = context_plan(&system_prompt, &prompt);
    let image_ids = if image_urls.is_empty() {
        Vec::new()
    } else {
        let ids = uploader(&image_urls)?;
        if ids.len() != image_urls.len() || ids.iter().any(|id| id.trim().is_empty()) {
            return Err(Error::http(502, "Trae agent-v3 图片上传结果不完整").with_code("trae_image_upload_failed"));
        }
        ids
    };
    let (mcp_tools, mcp_names, declared_tools) = tool_declaration(chat_body);
    let effort = chat_body
        .get("reasoning_effort")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let model_name = route
        .model_name
        .as_deref()
        .map(str::trim)
        .filter(|value| !value.is_empty())
        .unwrap_or(config_name);
    let mut variables = render_variables(&uid, &device_id, model_name, &plan.input, now_ms);
    if let Some(user_input_var) = &plan.user_input {
        variables["user_input"] = json!(user_input_var);
    }
    // 长上下文只下发一次；query 仅保留协议结构，避免重复正文撑大请求体与加密开销。
    let query_json = json!([{ "type": "text", "data": { "content": "" } }]).to_string();
    let session_id = rand_hex(12)?;
    let user_input_id = rand_hex(12)?;
    let raw_rules = plan.raw_rules;
    let mut body = json!({
        "agent_id": null,
        "tunnel_id": null,
        "is_custom_model": false,
        "provider": "",
        "conversation_id": conversation_id,
        "session_id": session_id,
        "user_id": uid,
        "device_id": device_id,
        "ide_version": CLIENT_VERSION,
        "plugin_channel": "stable_cn",
        "agent_type": "solo_agent",
        "function": "solo_agent",
        "config_name": config_name,
        "model_name": model_name,
        "config_source": 1,
        "agent_version": "v3",
        "mode_type": mode_type_for(route),
        "is_solo_mode": true,
        "session_type": "side_chat",
        "permission_profile_id": "auto_approval",
        "extra": { "auth_token": token, "user_scope": "marscode" },
        "query": query_json,
        "user_input": {
            "id": user_input_id,
            "messages": [{ "type": "text", "text_content": "" }],
            "query": "",
        },
        "history_id_list": [],
        "missing_history": null,
        "available_tool_list": [],
        "mcp_tool_list": mcp_tools,
        "mcp_tool_name": mcp_names,
        "render_context": { "variables": variables.to_string(), "references": {} },
        "request_seq": 1,
        "queue_id": null,
        "custom_agent_list": [],
        "custom_subagent_info": {},
        "extra_config": {
            "disable_parallel_agent": true,
            "enable_todo_list": true,
            "enable_core_memory": false,
            "enable_ask_user_question_tool_user_config": true,
            "enable_init_command_user_config": false,
            "enable_chat_memory_user_config": false,
            "enable_cloud_memory_client_config": false,
            "disable_exit_plan_mode_tool": true,
            "visible_session_ids": null,
            "hooks_configured": false,
        },
        "skill_list": [],
        "skill_list_changed": false,
        "access_type": 0,
        "is_remote_req": false,
        "mcp_folder_base_path": "",
        "enable_decouple_model_extra_config": true,
        "history_message_limit": 600,
        "raw_rules": raw_rules,
    });
    if !image_ids.is_empty() {
        let mut user_messages = vec![json!({ "type": "text", "text_content": "" })];
        let mut query_items = vec![json!({ "type": "text", "data": { "content": "" } })];
        for image_id in &image_ids {
            user_messages.push(json!({ "type": "image", "image_id": image_id }));
            query_items.push(json!({ "type": "image", "data": { "image_id": image_id } }));
        }
        let query_json = serde_json::to_string(&query_items)
            .map_err(|_| Error::http(500, "Trae agent-v3 图片 query 序列化失败"))?;
        body["query"] = json!(query_json);
        body["user_input"]["messages"] = Value::Array(user_messages);
        body["user_input"]["query"] = json!(query_json);
    }
    if let Some(effort) = effort {
        body["reasoning_effort_level"] = json!(effort);
    }
    Ok((body, declared_tools))
}

pub fn prepare(
    secret: &Value,
    route: &Route,
    chat_body: &Value,
    conversation_id: &str,
) -> Result<Request> {
    let now_ms = util::now()?;
    let (body, tools) = build_task_body(secret, route, chat_body, conversation_id, now_ms)?;
    let plain = serde_json::to_string(&body)
        .map_err(|_| Error::http(500, "Trae agent-v3 请求序列化失败"))?;
    let sealed = seal_request(&plain, now_ms)?;
    let headers = request_headers(secret, &sealed, now_ms)?;
    Ok(Request {
        headers,
        body: sealed.body.into_bytes(),
        tools,
    })
}

fn state_binding(secret: &Value) -> String {
    util::digest(
        format!(
            "{}\0{}\0{}",
            account::identity(secret),
            util::text(secret, &["deviceId"]),
            util::text(secret, &["machineId"])
        )
        .as_bytes(),
    )
}

fn valid_salt(value: Option<&Value>) -> Option<String> {
    let salt = value?.as_str()?;
    (salt.len() == 32 && salt.bytes().all(|b| b.is_ascii_hexdigit())).then(|| salt.to_string())
}

fn read_salt(secret: &Value) -> Result<String> {
    let binding = state_binding(secret);
    let state = sdk::state::get(Scope::Account, CONV_STATE_KEY, 1)?;
    if state.compatible && state.value["binding"] == binding {
        if let Some(salt) = valid_salt(state.value.get("salt")) {
            return Ok(salt);
        }
    }
    let salt = util::random_hex(16)?;
    if state.compatible {
        let value = json!({ "binding": binding, "salt": salt });
        if sdk::state::compare_exchange(Scope::Account, CONV_STATE_KEY, 1, state.revision, value, 0).unwrap_or(false) {
            return Ok(salt);
        }
        if let Ok(fresh) = sdk::state::get(Scope::Account, CONV_STATE_KEY, 1) {
            if fresh.compatible && fresh.value["binding"] == binding {
                if let Some(existing) = valid_salt(fresh.value.get("salt")) {
                    return Ok(existing);
                }
            }
        }
    }
    Ok(salt)
}

pub fn rotate_salt(secret: &Value) -> Result<String> {
    let binding = state_binding(secret);
    let mut last = None;
    for _ in 0..2 {
        let state = match sdk::state::get(Scope::Account, CONV_STATE_KEY, 1) {
            Ok(state) => state,
            Err(error) => return Err(error),
        };
        let fresh = util::random_hex(16)?;
        let value = json!({ "binding": binding, "salt": fresh });
        if state.compatible
            && sdk::state::compare_exchange(Scope::Account, CONV_STATE_KEY, 1, state.revision, value, 0)?
        {
            return Ok(fresh);
        }
        if let Ok(now) = sdk::state::get(Scope::Account, CONV_STATE_KEY, 1) {
            if now.compatible && now.value["binding"] == binding {
                if let Some(salt) = valid_salt(now.value.get("salt")) {
                    last = Some(salt);
                }
            }
        }
    }
    last.ok_or_else(|| Error::http(503, "Trae agent-v3 会话标识轮换失败").with_code("trae_conversation_rotate_failed"))
}

pub fn conversation_id(salt: &str, session: &str) -> String {
    let mut hasher = Sha256::new();
    hasher.update(b"trae-agent-v3-conversation\0");
    hasher.update(salt.as_bytes());
    hasher.update(b"\0");
    hasher.update(session.as_bytes());
    let digest = hasher.finalize();
    let mut bytes = [0u8; 16];
    bytes.copy_from_slice(&digest[..16]);
    bytes[6] = (bytes[6] & 0x0f) | 0x40;
    bytes[8] = (bytes[8] & 0x3f) | 0x80;
    let h = util::hex(&bytes);
    format!("{}-{}-{}-{}-{}", &h[..8], &h[8..12], &h[12..16], &h[16..20], &h[20..])
}

pub fn load_conversation(secret: &Value, session: &str) -> Result<(String, String)> {
    let salt = read_salt(secret)?;
    Ok((conversation_id(&salt, session), salt))
}

fn normalize_reason(raw: &str) -> Option<String> {
    match raw.trim().to_ascii_lowercase().as_str() {
        "" => None,
        "stop" | "end_turn" => Some("stop".into()),
        "tool_calls" | "tool_use" | "function_call" => Some("tool_calls".into()),
        "length" | "max_tokens" | "max_output_tokens" | "max_length" => Some("length".into()),
        "content_filter" | "sensitive" | "safety" => Some("content_filter".into()),
        _ => None,
    }
}

struct ToolSlot {
    id: String,
    name: String,
    fragments: Vec<Value>,
}

#[derive(Default)]
struct ConsumeState {
    saw_terminal: bool,
    finish_reason: Option<String>,
    task_completion: Option<bool>,
    has_text: bool,
    slots: Vec<(String, ToolSlot)>,
    order: Vec<String>,
    usages: Vec<Value>,
}

fn collect_tool_event(data: &Value, state: &mut ConsumeState) {
    let id = util::text(data, &["toolcall_id", "tool_call_id", "toolCallId"]);
    let name = util::text(data, &["tool_name", "name"]);
    if id.is_empty() && name.is_empty() {
        return;
    }
    let key = if id.is_empty() { format!("name:{name}") } else { id.clone() };
    let index = match state.slots.iter().position(|(slot_key, _)| *slot_key == key) {
        Some(index) => index,
        None => {
            state.slots.push((
                key.clone(),
                ToolSlot {
                    id: if id.is_empty() { format!("call_{}", util::random_hex(12).unwrap_or_default()) } else { id.clone() },
                    name: name.clone(),
                    fragments: Vec::new(),
                },
            ));
            state.order.push(key.clone());
            state.slots.len() - 1
        }
    };
    let slot = &mut state.slots[index].1;
    if !name.is_empty() {
        slot.name = name;
    }
    let args = data.get("arguments").or_else(|| data.get("args")).filter(|value| !value.is_null());
    if let Some(args) = args {
        match args {
            Value::String(text) if !text.is_empty() => slot.fragments.push(Value::String(text.clone())),
            Value::Object(_) | Value::Array(_) => slot.fragments.push(args.clone()),
            _ => {}
        }
    }
}

fn parse_fragment_object(fragment: &Value) -> Option<serde_json::Map<String, Value>> {
    match fragment {
        Value::Object(map) => Some(map.clone()),
        Value::String(text) => serde_json::from_str::<Value>(text).ok().and_then(|v| v.as_object().cloned()),
        _ => None,
    }
}

fn merge_tool_args(fragments: &[Value]) -> Value {
    let strings: Vec<&str> = fragments.iter().filter_map(Value::as_str).collect();
    if !strings.is_empty()
        && strings
            .iter()
            .any(|text| serde_json::from_str::<Value>(text).ok().and_then(|v| v.as_object().cloned()).is_none())
    {
        let joined = strings.concat();
        if let Ok(Value::Object(map)) = serde_json::from_str::<Value>(&joined) {
            return Value::Object(map);
        }
    }
    struct Field {
        text: String,
        is_str: bool,
        raw: Option<Value>,
    }
    let mut acc: HashMap<String, Field> = HashMap::new();
    let mut order: Vec<String> = Vec::new();
    for fragment in fragments {
        let Some(map) = parse_fragment_object(fragment) else {
            continue;
        };
        for (key, value) in map {
            let entry = acc.entry(key.clone()).or_insert_with(|| {
                order.push(key);
                Field {
                    text: String::new(),
                    is_str: false,
                    raw: None,
                }
            });
            if let Value::String(text) = value {
                if text.is_empty() {
                    continue;
                }
                entry.is_str = true;
                if !entry.text.is_empty() && text.starts_with(entry.text.as_str()) {
                    entry.text = text;
                } else {
                    entry.text.push_str(&text);
                }
            } else {
                entry.raw = Some(value);
            }
        }
    }
    if order.is_empty() {
        for fragment in fragments.iter().rev() {
            if let Some(map) = parse_fragment_object(fragment) {
                return Value::Object(map);
            }
        }
        return json!({});
    }
    let mut out = serde_json::Map::new();
    for key in order {
        if let Some(field) = acc.get(&key) {
            if field.is_str {
                out.insert(key, Value::String(field.text.clone()));
            } else if let Some(value) = &field.raw {
                out.insert(key, value.clone());
            }
        }
    }
    Value::Object(out)
}

fn unwrap_tool_call(name: &str, args: Value, allowed: &HashSet<String>) -> (String, Value) {
    let name = name.trim();
    if name == "run_mcp" {
        if let Value::Object(map) = &args {
            let inner = map
                .get("tool_name")
                .or_else(|| map.get("name"))
                .and_then(Value::as_str)
                .map(str::trim)
                .unwrap_or("");
            if !inner.is_empty() {
                let mut inner_name = inner.to_string();
                if !allowed.is_empty()
                    && !allowed.contains(&inner_name)
                    && inner_name.starts_with("client_")
                    && allowed.contains(&inner_name[7..])
                {
                    inner_name = inner_name[7..].to_string();
                }
                let mut real_args = map.get("args").cloned().unwrap_or(Value::Null);
                if real_args.is_null() {
                    if let Some(value) = map.get("arguments") {
                        real_args = value.clone();
                    }
                }
                if let Value::String(text) = real_args {
                    real_args = serde_json::from_str::<Value>(&text)
                        .unwrap_or_else(|_| json!({"arguments": text}));
                }
                if !real_args.is_object() {
                    real_args = json!({});
                }
                return (inner_name, real_args);
            }
        }
    }
    let mut final_name = name.to_string();
    if !allowed.is_empty()
        && !allowed.contains(&final_name)
        && final_name.starts_with("client_")
        && allowed.contains(&final_name[7..])
    {
        final_name = final_name[7..].to_string();
    }
    (final_name, if args.is_object() { args } else { json!({}) })
}

fn normalize_tool_name(name: &str) -> String {
    name.chars()
        .filter(|ch| ch.is_ascii_alphanumeric())
        .map(|ch| ch.to_ascii_lowercase())
        .collect()
}

fn schema_type_allows(schema: &Value, value_type: &str) -> bool {
    match schema.get("type") {
        None => true,
        Some(Value::String(expected)) => {
            expected == value_type || (expected == "number" && value_type == "integer")
        }
        Some(Value::Array(items)) => items.iter().filter_map(Value::as_str).any(|expected| {
            expected == value_type || (expected == "number" && value_type == "integer")
        }),
        Some(_) => false,
    }
}

fn value_fits_schema(value: &Value, schema: &Value) -> bool {
    if let Some(allowed) = schema.get("enum").and_then(Value::as_array) {
        if !allowed.contains(value) {
            return false;
        }
    }
    let value_type = match value {
        Value::Null => "null",
        Value::Bool(_) => "boolean",
        Value::Number(number) if number.is_i64() || number.is_u64() => "integer",
        Value::Number(_) => "number",
        Value::String(_) => "string",
        Value::Array(_) => "array",
        Value::Object(_) => "object",
    };
    schema_type_allows(schema, value_type)
}

fn args_fit_tool(args: &Value, tool: &DeclaredTool) -> bool {
    let Some(args) = args.as_object() else {
        return false;
    };
    let props = tool.parameters.get("properties").and_then(Value::as_object);
    let required = tool.parameters.get("required").and_then(Value::as_array);
    if let Some(required) = required {
        if required
            .iter()
            .filter_map(Value::as_str)
            .any(|key| !args.contains_key(key))
        {
            return false;
        }
    }
    match props {
        Some(props) => args.iter().all(|(key, value)| {
            props
                .get(key)
                .is_some_and(|schema| value_fits_schema(value, schema))
        }),
        None => args.is_empty() && required.map_or(true, |items| items.is_empty()),
    }
}

fn has_unnegated(text: &str, needle: &str) -> bool {
    let lower = text.to_ascii_lowercase();
    let mut offset = 0usize;
    while let Some(found) = lower[offset..].find(needle) {
        let index = offset + found;
        let before = &lower[..index];
        let tail: String = before
            .chars()
            .rev()
            .take(24)
            .collect::<String>()
            .chars()
            .rev()
            .collect();
        let negated = ["not ", "never ", "without ", "n't "]
            .iter()
            .any(|prefix| tail.contains(prefix));
        if !negated {
            return true;
        }
        offset = index + needle.len();
    }
    false
}

fn description_carries_context(text: &str) -> bool {
    ["fork", "inherit", "already sees"]
        .iter()
        .any(|needle| has_unnegated(text, needle))
}

fn is_fresh_agent_tool(tool: &DeclaredTool) -> bool {
    if tool.name.contains("__") {
        return false;
    }
    let normalized = normalize_tool_name(&tool.name);
    let starts_agent = matches!(normalized.as_str(), "task" | "agent" | "subagent")
        || ["spawn", "run", "start", "launch"].iter().any(|prefix| {
            normalized
                .strip_prefix(prefix)
                .is_some_and(|rest| matches!(rest, "agent" | "subagent"))
        });
    if !starts_agent {
        return false;
    }
    let Some(props) = tool.parameters.get("properties").and_then(Value::as_object) else {
        return false;
    };
    let Some(prompt) = props.get("prompt") else {
        return false;
    };
    if !schema_type_allows(prompt, "string") {
        return false;
    }
    if props.keys().any(|key| key.to_ascii_lowercase().contains("fork")) {
        return false;
    }
    let prompt_hint = prompt.get("description").and_then(Value::as_str).unwrap_or("");
    !description_carries_context(&tool.description) && !description_carries_context(prompt_hint)
}

fn map_task_to_agent(args: &Value, tools: &[DeclaredTool]) -> Option<(String, Value)> {
    let candidates: Vec<&DeclaredTool> = tools
        .iter()
        .filter(|tool| is_fresh_agent_tool(tool))
        .collect();
    if candidates.len() != 1 {
        return None;
    }
    let target = candidates[0];
    let map = args.as_object()?;
    let mut work: Option<&str> = None;
    for key in ["query", "prompt"] {
        let Some(value) = map.get(key) else {
            continue;
        };
        if value.is_null() || value.as_str() == Some("") {
            continue;
        }
        let text = value.as_str()?;
        if text.trim().is_empty() {
            return None;
        }
        if work.is_some_and(|existing| existing != text) {
            return None;
        }
        work = Some(text);
    }
    let work = work?.trim();
    let kind = map
        .get("subagent_type")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let language = map
        .get("response_language")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|value| !value.is_empty());
    let props = target.parameters.get("properties").and_then(Value::as_object)?;
    let mut out = serde_json::Map::new();
    for (key, value) in map {
        if matches!(
            key.as_str(),
            "query" | "prompt" | "subagent_type" | "response_language"
        ) {
            continue;
        }
        if value.is_null() || value.as_str() == Some("") {
            continue;
        }
        out.insert(key.clone(), value.clone());
    }
    out.insert("prompt".to_string(), json!(work));
    if let Some(language) = language {
        if props.contains_key("response_language") {
            out.insert("response_language".to_string(), json!(language));
        }
    }
    if let Some(kind) = kind {
        if let Some(field) = ["subagent_type", "agent_type", "agent_preset", "agent"]
            .iter()
            .find(|field| props.contains_key(**field))
        {
            if let Some(prop) = props.get(*field) {
                let keep = match prop.get("enum").and_then(Value::as_array) {
                    Some(values) => values.iter().any(|item| item.as_str() == Some(kind)),
                    None => {
                        *field == "subagent_type"
                            && !matches!(
                                kind.to_ascii_lowercase().as_str(),
                                "search" | "generalpurposetask" | "linuxoperationexpert"
                            )
                    }
                };
                if keep && !out.contains_key(*field) {
                    out.insert((*field).to_string(), json!(kind));
                }
            }
        }
    }
    let out = Value::Object(out);
    args_fit_tool(&out, target).then(|| (target.name.clone(), out))
}

fn resolve_declared_call(
    name: String,
    args: Value,
    allowed: &HashSet<String>,
    tools: &[DeclaredTool],
) -> Option<(String, Value)> {
    if name.is_empty() {
        return None;
    }
    if allowed.contains(&name) {
        return Some((name, args));
    }
    if tools.is_empty() {
        return None;
    }
    let normalized = normalize_tool_name(&name);
    let same: Vec<&DeclaredTool> = tools
        .iter()
        .filter(|tool| normalize_tool_name(&tool.name) == normalized)
        .collect();
    if same.len() == 1 && args_fit_tool(&args, same[0]) {
        return Some((same[0].name.clone(), args));
    }
    if normalized == "task" {
        return map_task_to_agent(&args, tools);
    }
    None
}

fn build_tool_calls(state: &ConsumeState, tools: &[DeclaredTool]) -> Result<Vec<Value>> {
    let allowed: HashSet<String> = tools.iter().map(|tool| tool.name.clone()).collect();
    let mut calls = Vec::new();
    for key in &state.order {
        let Some((_, slot)) = state.slots.iter().find(|(slot_key, _)| slot_key == key) else {
            continue;
        };
        let merged = merge_tool_args(&slot.fragments);
        let (name, args) = unwrap_tool_call(&slot.name, merged, &allowed);
        let Some((name, args)) = resolve_declared_call(name, args, &allowed, tools) else {
            continue;
        };
        let id = if slot.id.trim().is_empty() {
            format!("call_{}", util::random_hex(12)?)
        } else {
            slot.id.trim().to_string()
        };
        calls.push(json!({
            "index": calls.len(),
            "id": id,
            "type": "function",
            "function": { "name": name, "arguments": args.to_string() },
        }));
    }
    Ok(calls)
}

fn reasoning_tokens_of(frame: &Value) -> Option<i64> {
    frame
        .get("reasoning_tokens")
        .and_then(util::integer)
        .or_else(|| {
            frame
                .pointer("/completion_tokens_details/reasoning_tokens")
                .and_then(util::integer)
        })
        .filter(|value| *value >= 0)
}

fn merge_turn_usage(frames: &[Value]) -> Option<Value> {
    let frames: Vec<&Value> = frames.iter().filter(|frame| frame.is_object()).collect();
    if frames.is_empty() {
        return None;
    }
    // 同一内部调用重复上报相同 prompt 时视为快照更新，只保留该组最后一条。
    let mut distinct: Vec<&Value> = Vec::new();
    for (index, frame) in frames.iter().enumerate() {
        let current = frame.get("prompt_tokens").and_then(util::integer);
        let next = frames
            .get(index + 1)
            .and_then(|frame| frame.get("prompt_tokens"))
            .and_then(util::integer);
        if current.is_some() && current == next {
            continue;
        }
        distinct.push(frame);
    }
    let first = *distinct.first()?;
    if distinct.len() == 1 {
        return Some(first.clone());
    }
    let sum = |pick: &dyn Fn(&Value) -> Option<i64>| -> i64 {
        distinct
            .iter()
            .filter_map(|frame| pick(frame))
            .filter(|value| *value >= 0)
            .fold(0i64, |total, value| total.saturating_add(value))
    };
    let completion = sum(&|frame| {
        frame.get("completion_tokens").and_then(util::integer)
    });
    let reasoning = sum(&reasoning_tokens_of);
    let mut merged = first.clone();
    merged["completion_tokens"] = json!(completion);
    if reasoning > 0 || merged.get("reasoning_tokens").is_some() {
        merged["reasoning_tokens"] = json!(reasoning);
    }
    if let Some(details) = merged
        .get_mut("completion_tokens_details")
        .and_then(Value::as_object_mut)
    {
        if reasoning > 0 || details.contains_key("reasoning_tokens") {
            details.insert("reasoning_tokens".to_string(), json!(reasoning));
        }
    }
    if let Some(prompt) = merged.get("prompt_tokens").and_then(util::integer) {
        merged["total_tokens"] = json!(prompt.saturating_add(completion));
    }
    Some(merged)
}

fn process_event(event: Event, output: &mut Output, state: &mut ConsumeState) -> Result<()> {
    match event {
        Event::Error(error) => output.apply_with_backfill(Event::Error(error), |_, _, _| None)?,
        Event::Metadata { session_id } => {
            output.apply_with_backfill(Event::Metadata { session_id }, |_, _, _| None)?;
        }
        Event::Usage(value) => {
            if value.is_object() {
                state.usages.push(value);
            }
        }
        Event::Output {
            text,
            reasoning,
            tools,
        } => {
            if !text.is_empty() {
                state.has_text = true;
            }
            output.apply_with_backfill(
                Event::Output {
                    text,
                    reasoning,
                    tools,
                },
                |_, _, _| None,
            )?;
        }
        Event::AgentThought { text, reasoning } => {
            if !text.is_empty() {
                state.has_text = true;
            }
            output.apply_with_backfill(
                Event::Output {
                    text,
                    reasoning,
                    tools: None,
                },
                |_, _, _| None,
            )?;
        }
        Event::AgentToolCall(data) => collect_tool_event(&data, state),
        Event::AgentTurnCompletion {
            reason,
            task_completion,
        } => {
            state.saw_terminal = true;
            if let Some(task_completion) = task_completion {
                state.task_completion = Some(task_completion);
            }
            if let Some(reason) = normalize_reason(&reason) {
                state.finish_reason = Some(reason);
            }
        }
        Event::Done { reason, usage } => {
            state.saw_terminal = true;
            if let Some(reason) = normalize_reason(&reason) {
                state.finish_reason = Some(reason);
            }
            if let Some(usage) = usage {
                if usage.is_object() {
                    state.usages.push(usage);
                }
            }
        }
        Event::Other => {}
    }
    Ok(())
}

pub fn consume(
    mut response: http::Response,
    output: &mut Output,
    tools: &[DeclaredTool],
) -> Result<()> {
    let mut decoder = Decoder::default();
    let mut state = ConsumeState::default();
    loop {
        let bytes = match response.read() {
            Ok(Some(bytes)) => bytes,
            Ok(None) => {
                match decoder.finish() {
                    Ok(events) => {
                        for event in events {
                            process_event(event, output, &mut state)?;
                            if output.failure.is_some() || output.terminal {
                                break;
                            }
                        }
                    }
                    Err(error) => output.fail(error)?,
                }
                break;
            }
            Err(error) => {
                output.fail(errors::transport(error))?;
                break;
            }
        };
        let events = match decoder.push(&bytes) {
            Ok(events) => events,
            Err(error) => {
                output.fail(error)?;
                break;
            }
        };
        let mut stop = false;
        for event in events {
            process_event(event, output, &mut state)?;
            if output.failure.is_some() || output.terminal {
                stop = true;
                break;
            }
        }
        if stop {
            break;
        }
    }
    let merged_usage = merge_turn_usage(&state.usages);
    if output.failure.is_some() || output.terminal {
        if let Some(usage) = merged_usage {
            output.apply_with_backfill(Event::Usage(usage), |_, _, _| None)?;
        }
        return output.end();
    }
    if !state.saw_terminal {
        if let Some(usage) = merged_usage {
            output.apply_with_backfill(Event::Usage(usage), |_, _, _| None)?;
        }
        output.fail(
            Error::http(502, "Trae agent-v3 流在完成事件前中断")
                .with_code("trae_missing_terminal"),
        )?;
        return output.end();
    }
    let calls = build_tool_calls(&state, tools)?;
    if calls.is_empty() && !state.has_text {
        let message = if state.task_completion == Some(false) {
            "Trae agent-v3 任务未完成且没有返回回答"
        } else {
            "Trae agent-v3 未返回有效回答"
        };
        if let Some(usage) = merged_usage {
            output.apply_with_backfill(Event::Usage(usage), |_, _, _| None)?;
        }
        // 保留当前输出，交由上层换会话重试或回退；不在这里提前结束流。
        return Err(Error::http(502, message).with_code("trae_empty_response"));
    }
    if let Some(usage) = merged_usage {
        output.apply_with_backfill(Event::Usage(usage), |_, _, _| None)?;
    }
    if !calls.is_empty() {
        let reason = match state.finish_reason.as_deref() {
            Some("length") => "length",
            Some("content_filter") => "content_filter",
            _ => "tool_calls",
        };
        output.apply_with_backfill(
            Event::Output {
                text: String::new(),
                reasoning: String::new(),
                tools: Some(Value::Array(calls)),
            },
            |_, _, _| None,
        )?;
        output.apply_with_backfill(
            Event::Done {
                reason: reason.into(),
                usage: None,
            },
            |_, _, _| None,
        )?;
    } else {
        let reason = state.finish_reason.unwrap_or_else(|| "stop".into());
        output.apply_with_backfill(
            Event::Done {
                reason,
                usage: None,
            },
            |_, _, _| None,
        )?;
    }
    output.end()
}

pub fn should_fallback(error: &Error) -> bool {
    matches!(error.upstream_code, Some(4001 | 4023 | 1005))
        || matches!(
            error.code.as_deref(),
            Some("trae_model_unavailable" | "trae_agent_v3_unavailable" | "trae_empty_response")
        )
        || matches!(error.status, Some(400 | 404 | 405 | 415))
        || super::images_v3::is_fallback_error(error)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn seals_request_body_with_expected_aes_gcm_vector() {
        let salt = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let nonce = [0x10, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b];
        let sealed = seal_bytes("{\"hello\":\"世界\"}".as_bytes(), &salt, &nonce, "1797927000");
        assert_eq!(
            sealed,
            "EBESExQVFhcYGRobwiYN3GTTnSZLuNPompHtmO0/qAuolF4jgMnAeXNYKVQBDw=="
        );
    }

    #[test]
    fn sealed_batches_match_single_block_reference() {
        use base64::Engine as _;
        let plain: Vec<u8> = (0..(1024 * 16 + 37)).map(|i| (i * 31 % 251) as u8).collect();
        let salt = [1u8, 2, 3, 4, 5, 6, 7, 8];
        let nonce = [0x10u8, 0x11, 0x12, 0x13, 0x14, 0x15, 0x16, 0x17, 0x18, 0x19, 0x1a, 0x1b];
        let requested_at = "1797927000";
        let mut key = base_key();
        for i in 0..8 {
            key[i] ^= salt[i];
        }
        let cipher = Aes256::new_from_slice(&key).unwrap();
        let h = aes_block(&cipher, &[0u8; 16]);
        let mut j0 = [0u8; 16];
        j0[..12].copy_from_slice(&nonce);
        j0[15] = 1;
        let s0 = aes_block(&cipher, &j0);
        let mut ct = Vec::with_capacity(plain.len());
        let mut counter = 2u32;
        for chunk in plain.chunks(16) {
            let mut block = [0u8; 16];
            block[..12].copy_from_slice(&nonce);
            block[12..].copy_from_slice(&counter.to_be_bytes());
            let keystream = aes_block(&cipher, &block);
            for (index, byte) in chunk.iter().enumerate() {
                ct.push(byte ^ keystream[index]);
            }
            counter = counter.wrapping_add(1);
        }
        let s = ghash(&h, requested_at.as_bytes(), &ct);
        let mut tag = [0u8; 16];
        for i in 0..16 {
            tag[i] = s0[i] ^ s[i];
        }
        let mut packed = Vec::with_capacity(12 + ct.len() + 16);
        packed.extend_from_slice(&nonce);
        packed.extend_from_slice(&ct);
        packed.extend_from_slice(&tag);
        assert_eq!(seal_bytes(&plain, &salt, &nonce, requested_at), STANDARD.encode(packed));
    }

    #[test]
    fn conversation_id_is_uuid_and_salt_dependent() {
        let first = conversation_id("0123456789abcdef0123456789abcdef", "session-1");
        let second = conversation_id("0123456789abcdef0123456789abcdef", "session-1");
        let rotated = conversation_id("fedcba9876543210fedcba9876543210", "session-1");
        assert_eq!(first, second);
        assert_ne!(first, rotated);
        assert_eq!(first.len(), 36);
        assert_eq!(first.as_bytes()[14], b'4');
        assert!(matches!(first.as_bytes()[19], b'8' | b'9' | b'a' | b'b'));
    }

    #[test]
    fn unwraps_run_mcp_and_merges_fragments() {
        let fragments = vec![
            json!({"city": "Par"}),
            json!({"city": "Paris"}),
            json!({"days": 3}),
        ];
        let merged = merge_tool_args(&fragments);
        assert_eq!(merged, json!({"city": "Paris", "days": 3}));
        let allowed: HashSet<String> = ["get_weather".to_string()].into_iter().collect();
        let (name, args) = unwrap_tool_call(
            "run_mcp",
            json!({"server_name": "client", "tool_name": "client_get_weather", "args": {"city": "Paris"}}),
            &allowed,
        );
        assert_eq!(name, "get_weather");
        assert_eq!(args, json!({"city": "Paris"}));
    }

    #[test]
    fn flattens_system_and_tool_history() {
        let body = json!({
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "天气如何"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "晴 20C"},
            ]
        });
        let (prompt, system, urls) = flatten_messages(&body).expect("应可展平");
        assert!(urls.is_empty());
        assert_eq!(system, "You are helpful.");
        assert!(prompt.contains("User: 天气如何"));
        assert!(prompt.contains("Assistant:\n[Assistant called tool get_weather (call_id=c1) with arguments: {\"city\":\"Paris\"}]"));
        assert!(prompt.contains("Tool result (call_id=c1, name=get_weather):\n晴 20C"));
    }

    #[test]
    fn flattens_tool_history_after_payload_preparation() {
        let raw = json!({
            "messages": [
                {"role": "system", "content": "You are helpful."},
                {"role": "user", "content": "天气如何"},
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_weather", "arguments": "{\"city\":\"Paris\"}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": "晴 20C"},
            ]
        });
        let prepared = super::super::payload::Prepared::new(raw, "session-id").expect("应可规范化");
        let body = prepared.normalized_body();
        assert!(body["messages"][2]["tool_calls"][0]
            .get("function_call")
            .is_some());
        let (prompt, system, urls) = flatten_messages(body).expect("应可展平");
        assert!(urls.is_empty());
        assert_eq!(system, "You are helpful.");
        assert!(prompt.contains("Assistant:\n[Assistant called tool get_weather (call_id=c1) with arguments: {\"city\":\"Paris\"}]"));
        assert!(prompt.contains("Tool result (call_id=c1, name=get_weather):\n晴 20C"));
    }

    #[test]
    fn local_date_uses_shanghai_midnight() {
        let (date, current, _) = local_date_parts(1_797_792_000_000);
        assert_eq!(date, "2026-12-21");
        assert_eq!(current, "20261221 00:00:00, Monday");
    }

    fn sample_route(max_window: Option<i64>, model_name: &str) -> Route {
        Route {
            config_name: "deepseek-v4.1-flash-1214".to_string(),
            function: "solo_agent".to_string(),
            model_name: Some(model_name.to_string()),
            max_tokens: None,
            max_window,
            supports_images: Some(true),
            reasoning: Vec::new(),
            ide_client: false,
        }
    }

    #[test]
    fn windows_platform_profile_maps_windows_and_win() {
        for os in ["windows", "win"] {
            assert_eq!(
                platform_profile_for(os),
                ("windows", "Windows", "Windows 10", "powershell7+")
            );
        }
    }

    #[test]
    fn mode_type_and_model_name_follow_route_tier() {
        let dev = sample_route(None, "deepseek-v4.1-flash-1214__dev");
        assert_eq!(mode_type_for(&dev), 0);
        let max = sample_route(Some(872_000), "deepseek-v4.1-flash-1214__max");
        assert_eq!(mode_type_for(&max), 2);
    }

    #[test]
    fn context_plan_keeps_small_system_in_raw_rules() {
        let empty = context_plan("", "User: hi");
        assert_eq!(empty.raw_rules, json!([]));
        assert_eq!(empty.input, "User: hi");
        assert!(empty.user_input.is_none());

        let ascii_ok = "x".repeat(59_999);
        let small = context_plan(&ascii_ok, "User: hi");
        assert_eq!(small.raw_rules[0]["content"], json!(ascii_ok));
        assert_eq!(small.raw_rules[0]["rule_type"], json!("always_apply"));
        assert_eq!(small.input, "User: hi");
        assert!(small.user_input.is_none());

        let cn_ok = "规".repeat(19_999);
        assert_eq!(cn_ok.len(), 59_997);
        let small_cn = context_plan(&cn_ok, "User: hi");
        assert_eq!(small_cn.raw_rules[0]["content"], json!(cn_ok));
        assert!(small_cn.user_input.is_none());
    }

    #[test]
    fn context_plan_overflow_system_uses_user_input_without_loss() {
        for big in ["x".repeat(60_000), "规".repeat(20_000), "y".repeat(300_000)] {
            let prompt = "User: 末尾用户问题标记 Q_TAIL_99";
            let plan = context_plan(&big, prompt);
            assert_eq!(plan.raw_rules, json!([]));
            assert_eq!(plan.input, "", "input 置空避免重复打包长正文");
            let ui = plan.user_input.expect("超预算 system 必须走 user_input 而非丢弃");
            assert!(ui.contains(&big), "超长 system 必须一字不丢完整保留");
            assert!(ui.starts_with("<system-reminder>\n<rules>\n<user_rules"));
            assert!(ui.contains("</user_rules>\n\n</rules>\n</system-reminder>"));
            assert!(ui.ends_with(prompt), "用户问题必须保留在 user_input 尾部");
        }
    }

    #[test]
    fn merges_raw_json_string_slices_for_run_mcp() {
        let full = r#"{"server_name":"client","tool_name":"client_get_weather","args":{"city":"Paris","days":2}}"#;
        let mid = full.len() / 2;
        let fragments = vec![
            json!(&full[..mid]),
            json!(&full[mid..]),
        ];
        let merged = merge_tool_args(&fragments);
        let allowed: HashSet<String> = ["get_weather".to_string()].into_iter().collect();
        let (name, args) = unwrap_tool_call("run_mcp", merged, &allowed);
        assert_eq!(name, "get_weather");
        assert_eq!(args, json!({"city":"Paris","days":2}));
    }

    fn declared_tool(
        name: &str,
        description: &str,
        properties: Value,
        required: &[&str],
    ) -> DeclaredTool {
        DeclaredTool {
            name: name.to_string(),
            description: description.to_string(),
            parameters: json!({
                "type": "object",
                "properties": properties,
                "required": required,
            }),
        }
    }

    fn agent_tool() -> DeclaredTool {
        declared_tool(
            "Agent",
            "Launch a new agent to handle complex, multi-step tasks. Each agent type has specific capabilities and tools available to it.",
            json!({
                "description": {"type": "string"},
                "prompt": {"type": "string"},
                "subagent_type": {"type": "string"},
                "run_in_background": {"type": "boolean"},
            }),
            &["description", "prompt"],
        )
    }

    #[test]
    fn merges_multi_call_usage_like_reference() {
        let frames = vec![
            json!({"prompt_tokens": 251114, "completion_tokens": 309, "reasoning_tokens": 124, "total_tokens": 251423}),
            json!({"prompt_tokens": 251503, "completion_tokens": 109, "reasoning_tokens": 44, "total_tokens": 251612}),
            json!({"prompt_tokens": 256463, "completion_tokens": 194, "reasoning_tokens": 9, "total_tokens": 256657}),
        ];
        let merged = merge_turn_usage(&frames).expect("多段用量应可合并");
        assert_eq!(merged["prompt_tokens"], json!(251114));
        assert_eq!(merged["completion_tokens"], json!(612));
        assert_eq!(merged["reasoning_tokens"], json!(177));
        assert_eq!(merged["total_tokens"], json!(251726));

        let duplicated = vec![
            json!({"prompt_tokens": 100, "completion_tokens": 10, "reasoning_tokens": 4}),
            json!({"prompt_tokens": 100, "completion_tokens": 12, "reasoning_tokens": 5}),
            json!({"prompt_tokens": 110, "completion_tokens": 3, "reasoning_tokens": 1}),
        ];
        let merged = merge_turn_usage(&duplicated).expect("重复 prompt 应视为同一调用快照");
        assert_eq!(merged["prompt_tokens"], json!(100));
        assert_eq!(merged["completion_tokens"], json!(15));
        assert_eq!(merged["reasoning_tokens"], json!(6));

        let single = vec![json!({"prompt_tokens": 50, "completion_tokens": 7, "reasoning_tokens": 2})];
        assert_eq!(merge_turn_usage(&single).unwrap(), single[0]);
        assert!(merge_turn_usage(&[]).is_none());
    }

    #[test]
    fn empty_response_can_fall_back_when_nothing_streamed() {
        let err = Error::http(502, "Trae agent-v3 任务未完成且没有返回回答")
            .with_code("trae_empty_response");
        assert!(should_fallback(&err));
    }

    #[test]
    fn build_tool_calls_only_emits_declared_tools() {
        let mut state = ConsumeState::default();
        state.slots.push((
            "tc1".to_string(),
            ToolSlot {
                id: "tc1".to_string(),
                name: "todo_write".to_string(),
                fragments: vec![json!({"todos": []})],
            },
        ));
        state.order.push("tc1".to_string());
        state.slots.push((
            "tc2".to_string(),
            ToolSlot {
                id: "tc2".to_string(),
                name: "run_mcp".to_string(),
                fragments: vec![json!({"server_name":"client","tool_name":"client_get_weather","args":{"city":"Paris"}})],
            },
        ));
        state.order.push("tc2".to_string());

        let tools = vec![declared_tool(
            "get_weather",
            "天气",
            json!({"city": {"type": "string"}}),
            &["city"],
        )];
        let calls = build_tool_calls(&state, &tools).expect("构建工具调用成功");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["index"], json!(0));
        assert_eq!(calls[0]["function"]["name"], json!("get_weather"));

        let empty = build_tool_calls(&state, &[]).expect("未声明工具时不回传工具调用");
        assert!(empty.is_empty());
    }

    #[test]
    fn maps_upstream_task_call_to_declared_agent() {
        let mut state = ConsumeState::default();
        state.slots.push((
            "tc1".to_string(),
            ToolSlot {
                id: "call_task".to_string(),
                name: "Task".to_string(),
                fragments: vec![
                    json!({"description": "查看现有"}),
                    json!({"description": "提供商插件实现", "query": "在"}),
                    json!({"query": "仓库 E:\\WWW\\agent2api"}),
                    json!({"query": " 中，调查现有提供商插件"}),
                    json!({"query": "。", "subagent_type": "Explore", "response_language": "中文"}),
                ],
            },
        ));
        state.order.push("tc1".to_string());
        let tools = vec![
            agent_tool(),
            declared_tool(
                "Read",
                "读取文件",
                json!({"file_path": {"type": "string"}}),
                &["file_path"],
            ),
        ];
        let calls = build_tool_calls(&state, &tools).expect("构建工具调用成功");
        assert_eq!(calls.len(), 1);
        assert_eq!(calls[0]["id"], json!("call_task"));
        assert_eq!(calls[0]["function"]["name"], json!("Agent"));
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(args["description"], json!("查看现有提供商插件实现"));
        assert_eq!(
            args["prompt"],
            json!("在仓库 E:\\WWW\\agent2api 中，调查现有提供商插件。")
        );
        assert_eq!(args["subagent_type"], json!("Explore"));
        assert!(args.get("query").is_none());
        assert!(args.get("response_language").is_none());
    }

    #[test]
    fn maps_run_mcp_task_and_normalized_declared_names() {
        let mut state = ConsumeState::default();
        state.slots.push((
            "tc1".to_string(),
            ToolSlot {
                id: "c1".to_string(),
                name: "run_mcp".to_string(),
                fragments: vec![json!({
                    "server_name": "client",
                    "tool_name": "Task",
                    "args": {"description": "看目录", "query": "列出目录", "subagent_type": "Explore"}
                })],
            },
        ));
        state.order.push("tc1".to_string());
        state.slots.push((
            "tc2".to_string(),
            ToolSlot {
                id: "c2".to_string(),
                name: "ReadFile".to_string(),
                fragments: vec![json!({"path": "/a.txt"})],
            },
        ));
        state.order.push("tc2".to_string());
        let tools = vec![
            agent_tool(),
            declared_tool(
                "read_file",
                "读取文件",
                json!({"path": {"type": "string"}}),
                &["path"],
            ),
        ];
        let calls = build_tool_calls(&state, &tools).expect("构建工具调用成功");
        assert_eq!(calls.len(), 2);
        assert_eq!(calls[0]["function"]["name"], json!("Agent"));
        let args: Value =
            serde_json::from_str(calls[0]["function"]["arguments"].as_str().unwrap()).unwrap();
        assert_eq!(
            args,
            json!({"description": "看目录", "prompt": "列出目录", "subagent_type": "Explore"})
        );
        assert_eq!(calls[1]["function"]["name"], json!("read_file"));
    }

    #[test]
    fn task_mapping_requires_unique_fresh_agent_tool() {
        let mut state = ConsumeState::default();
        state.slots.push((
            "tc1".to_string(),
            ToolSlot {
                id: "c1".to_string(),
                name: "Task".to_string(),
                fragments: vec![json!({"description": "查", "query": "查一下", "subagent_type": "Explore"})],
            },
        ));
        state.order.push("tc1".to_string());

        let no_agent = vec![declared_tool(
            "Read",
            "读取文件",
            json!({"file_path": {"type": "string"}}),
            &["file_path"],
        )];
        assert!(build_tool_calls(&state, &no_agent).unwrap().is_empty());

        let ambiguous = vec![
            agent_tool(),
            declared_tool(
                "subagent",
                "Launch a new agent.",
                json!({"description": {"type": "string"}, "prompt": {"type": "string"}}),
                &["description", "prompt"],
            ),
        ];
        assert!(build_tool_calls(&state, &ambiguous).unwrap().is_empty());

        let fork_only = vec![declared_tool(
            "Agent",
            "Launch an agent that inherits this conversation.",
            json!({"description": {"type": "string"}, "prompt": {"type": "string"}}),
            &["description", "prompt"],
        )];
        assert!(build_tool_calls(&state, &fork_only).unwrap().is_empty());
    }

    #[test]
    fn task_mapping_validates_schema_fit() {
        let mut missing = ConsumeState::default();
        missing.slots.push((
            "tc1".to_string(),
            ToolSlot {
                id: "c1".to_string(),
                name: "Task".to_string(),
                fragments: vec![json!({"query": "查一下", "subagent_type": "Explore"})],
            },
        ));
        missing.order.push("tc1".to_string());
        assert!(build_tool_calls(&missing, &[agent_tool()]).unwrap().is_empty());

        let mut typed = ConsumeState::default();
        typed.slots.push((
            "tc2".to_string(),
            ToolSlot {
                id: "c2".to_string(),
                name: "Task".to_string(),
                fragments: vec![json!({"description": "查", "query": "查一下", "subagent_type": "search"})],
            },
        ));
        typed.order.push("tc2".to_string());
        let required_kind = vec![declared_tool(
            "Agent",
            "Launch a new agent.",
            json!({
                "description": {"type": "string"},
                "prompt": {"type": "string"},
                "subagent_type": {"type": "string", "enum": ["Explore", "general"]}
            }),
            &["description", "prompt", "subagent_type"],
        )];
        assert!(build_tool_calls(&typed, &required_kind).unwrap().is_empty());
    }

    fn sample_secret() -> Value {
        json!({
            "accessToken": "test-token",
            "uid": "1234567890123456",
            "deviceId": "123456789012345",
            "machineId": "a".repeat(64),
        })
    }

    #[test]
    fn flattens_images_into_numbered_markers_and_collects_urls() {
        let body = json!({
            "messages": [
                {"role": "system", "content": "sys"},
                {"role": "user", "content": [
                    {"type": "text", "text": "第一张"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}},
                    {"type": "text", "text": "中间"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,BBB"}}
                ]},
                {"role": "assistant", "content": "收到"},
                {"role": "tool", "tool_call_id": "c1", "content": [
                    {"type": "text", "text": "工具截图"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,CCC"}}
                ]}
            ]
        });
        let (prompt, system, urls) = flatten_messages(&body).expect("展平成功");
        assert_eq!(system, "sys");
        assert_eq!(
            urls,
            vec![
                "data:image/png;base64,AAA".to_string(),
                "data:image/png;base64,BBB".to_string(),
                "data:image/png;base64,CCC".to_string(),
            ]
        );
        assert!(prompt.contains("第一张\n[图片 #1]\n中间\n[图片 #2]"), "图片编号占位应保留位置: {prompt}");
        assert!(prompt.contains("工具截图\n[图片 #3]"), "工具结果里的图也要编号: {prompt}");
        assert!(!prompt.contains("base64,"), "base64 不应泄漏进提示词文本");
    }

    #[test]
    fn build_task_body_attaches_image_ids_in_user_input_and_query_without_duplicating_text() {
        let body = json!({
            "messages": [
                {"role": "user", "content": [
                    {"type": "text", "text": "图里写了什么"},
                    {"type": "image_url", "image_url": {"url": "data:image/png;base64,AAA"}}
                ]}
            ]
        });
        let route = sample_route(Some(872_000), "kimi-k3.2-flash__max");
        let called = std::cell::RefCell::new(Vec::<String>::new());
        let uploader = |urls: &[String]| -> Result<Vec<String>> {
            *called.borrow_mut() = urls.to_vec();
            Ok(urls.iter().map(|_| "img-id-1".to_string()).collect())
        };
        let (task, _) = build_task_body_with(&sample_secret(), &route, &body, "conv-1", 1_797_792_000_000, &uploader, &|n| Ok("ab".repeat(n)))
            .expect("构建带图任务成功");
        assert_eq!(called.borrow().len(), 1);
        let img_item = json!({"type": "image", "image_id": "img-id-1"});
        assert_eq!(task["user_input"]["messages"][1], img_item);
        let q: Vec<Value> = serde_json::from_str(task["query"].as_str().unwrap()).unwrap();
        assert_eq!(q[1], json!({"type": "image", "data": {"image_id": "img-id-1"}}));
        let vars: Value = serde_json::from_str(task["render_context"]["variables"].as_str().unwrap()).unwrap();
        let vi = vars["input"].as_str().unwrap_or("");
        assert!(vi.contains("图里写了什么") && vi.contains("[图片 #1]"), "文字应在 variables.input: {vi}");
        assert_eq!(vars["input"], vi, "变量对象应有效");
        assert_eq!(vars["user_input"], Value::Null, "未超预算时 variables.user_input 不重复文字");
        assert_eq!(task["user_input"]["messages"][0]["text_content"], json!(""), "文字不重复塞进 user_input text_content");
    }

    #[test]
    fn build_task_body_propagates_image_upload_fallback_error() {
        let body = json!({
            "messages": [{"role": "user", "content": [{"type": "image_url", "image_url": {"url": "https://example.com/x.png"}}]}]
        });
        let route = sample_route(None, "kimi-k3.2-flash__dev");
        let uploader = |_urls: &[String]| -> Result<Vec<String>> {
            Err(super::super::images_v3::parse_inline_image("https://example.com/x.png", 1024).unwrap_err())
        };
        let err = build_task_body_with(&sample_secret(), &route, &body, "conv-1", 1_797_792_000_000, &uploader, &|n| Ok("ab".repeat(n))).unwrap_err();
        assert!(should_fallback(&err), "图片上传失败应触发回退旧通道: {err:?}");
    }

}
