//! Trae agent-v3 图片附件：内联图片解码校验、CRC32 与官方资源上传接口封装。
//! 只处理 data:image base64；按内容摘要缓存在账号 state，跨工具调用轮次复用 image_id 而不重复上传。

use std::collections::HashMap;

use super::{credentials, device, errors};
use agent2api_wasm_sdk::{
    self as sdk, json, state::Scope, Error, Result, Value,
};
use base64::{engine::general_purpose::STANDARD, Engine};
use sha2::{Digest, Sha256};

pub const MAX_IMAGE_BYTES: usize = 8 * 1024 * 1024;
pub const MAX_TOTAL_IMAGE_BYTES: usize = 20 * 1024 * 1024;

const TASK_ORIGIN: &str = "https://api5-normal.mchost.guru";
const UPLOAD_URL_PATH: &str = "/api/ide/v1/get_resource_upload_url";
const UPLOAD_COMMIT_PATH: &str = "/api/ide/v1/commit_resource_upload_result";
const CLIENT_VERSION: &str = "3.4.38";
const CLIENT_VERSION_CODE: &str = "20261124";
const APP_ID: &str = "6eefa01c-1036-4c7e-9ca5-d891f63bfcd8";
const CACHE_KEY: &str = "agent-v3-image-cache";
const CACHE_SCHEMA: u32 = 1;
const MAX_CACHE_ITEMS: usize = 512;

#[derive(Debug)]
pub struct InlineImage {
    pub bytes: Vec<u8>,
    pub mime: &'static str,
    pub ext: &'static str,
}

fn fallback(message: &str, code: &str) -> Error {
    Error::http(400, message).with_code(code)
}

fn upload_failed(message: String) -> Error {
    Error::http(502, message).with_code("trae_image_upload_failed")
}

pub fn is_fallback_error(error: &Error) -> bool {
    matches!(
        error.code.as_deref(),
        Some(
            "trae_image_upload_failed"
                | "trae_image_remote_url"
                | "trae_image_invalid"
                | "trae_image_too_large"
        )
    )
}

pub fn parse_inline_image(url: &str, limit: usize) -> Result<InlineImage> {
    let url = url.trim();
    let rest = url.strip_prefix("data:").ok_or_else(|| {
        fallback("Trae agent-v3 图片仅支持内联 base64 地址", "trae_image_remote_url")
    })?;
    let (header, encoded) = rest.split_once(',').ok_or_else(|| {
        fallback("Trae 图片 data URL 缺少逗号分隔", "trae_image_invalid")
    })?;
    let lower_header = header.trim().to_ascii_lowercase();
    let mut parts = lower_header.split(';');
    let mime_raw = parts.next().unwrap_or("");
    if parts.next() != Some("base64") {
        return Err(fallback("Trae 图片 data URL 非 base64 编码", "trae_image_invalid"));
    }
    let (mime, ext) = match mime_raw {
        "image/png" => ("image/png", "png"),
        "image/jpeg" | "image/jpg" => ("image/jpeg", "jpg"),
        "image/webp" => ("image/webp", "webp"),
        "image/gif" => ("image/gif", "gif"),
        _ => {
            return Err(fallback("Trae 图片格式不在 png/jpeg/webp/gif 范围内", "trae_image_invalid"));
        }
    };
    if encoded.len() > 4 * (limit / 3 + 1) {
        return Err(fallback("Trae 图片超过单张大小上限", "trae_image_too_large"));
    }
    let bytes = STANDARD.decode(encoded.trim()).map_err(|_| {
        fallback("Trae 图片 base64 内容损坏", "trae_image_invalid")
    })?;
    if bytes.is_empty() {
        return Err(fallback("Trae 图片内容为空", "trae_image_invalid"));
    }
    if bytes.len() > limit {
        return Err(fallback("Trae 图片超过单张大小上限", "trae_image_too_large"));
    }
    Ok(InlineImage { bytes, mime, ext })
}

pub fn crc32_hex(data: &[u8]) -> String {
    let mut crc: u32 = 0xFFFF_FFFF;
    for &byte in data {
        crc ^= u32::from(byte);
        for _ in 0..8 {
            crc = if crc & 1 != 0 { (crc >> 1) ^ 0xEDB8_8320 } else { crc >> 1 };
        }
    }
    format!("{:08x}", !crc)
}

pub fn unwrap_envelope(value: &Value) -> &Value {
    for key in ["Result", "result", "data", "Data"] {
        if let Some(inner) = value.get(key) {
            if inner.is_object()
                && (inner.get("store_infos").is_some()
                    || inner.get("storeInfos").is_some()
                    || inner.get("upload_hosts").is_some()
                    || inner.get("uploadHosts").is_some())
            {
                return inner;
            }
        }
    }
    value
}

pub fn first_upload_host(value: &Value) -> String {
    match value {
        Value::String(host) => host.trim().to_string(),
        Value::Array(items) => {
            for item in items {
                match item {
                    Value::String(host) if !host.trim().is_empty() => return host.trim().to_string(),
                    Value::Object(_) => {
                        for key in ["host", "url", "upload_host", "domain"] {
                            if let Some(host) = item.get(key).and_then(Value::as_str) {
                                if !host.trim().is_empty() {
                                    return host.trim().to_string();
                                }
                            }
                        }
                    }
                    _ => {}
                }
            }
            String::new()
        }
        _ => String::new(),
    }
}

pub fn find_override_id(value: &Value) -> Option<String> {
    match value {
        Value::Object(fields) => {
            for key in ["override_resource_id", "overrideResourceId"] {
                if let Some(id) = fields.get(key).and_then(Value::as_str).map(str::trim) {
                    if !id.is_empty() {
                        return Some(id.to_string());
                    }
                }
            }
            fields.values().find_map(find_override_id)
        }
        Value::Array(items) => items.iter().find_map(find_override_id),
        _ => None,
    }
}

fn sha256_hex(bytes: &[u8]) -> String {
    let digest = Sha256::digest(bytes);
    super::util::hex(&digest)
}

fn cache_get(digest: &str) -> Option<String> {
    let state = sdk::state::get(Scope::Account, CACHE_KEY, CACHE_SCHEMA).ok()?;
    if !state.compatible {
        return None;
    }
    state
        .value
        .get(digest)
        .and_then(Value::as_str)
        .filter(|s| !s.is_empty() && s.len() <= 2048)
        .map(str::to_string)
}

fn cache_put(digest: &str, image_id: &str) {
    for _ in 0..2 {
        let Ok(state) = sdk::state::get(Scope::Account, CACHE_KEY, CACHE_SCHEMA) else {
            return;
        };
        let mut map: HashMap<String, String> = if state.compatible {
            serde_json::from_value(state.value.clone()).unwrap_or_default()
        } else {
            HashMap::new()
        };
        if map.get(digest).is_some_and(|v| v == image_id) {
            return;
        }
        if map.len() >= MAX_CACHE_ITEMS {
            if let Some(oldest) = map.keys().next().cloned() {
                map.remove(&oldest);
            }
        }
        map.insert(digest.to_string(), image_id.to_string());
        let Ok(value) = serde_json::to_value(&map) else {
            return;
        };
        if value.to_string().len() > 200 * 1024 {
            return;
        }
        let ttl_ms = 7 * 24 * 3_600_000;
        if sdk::state::compare_exchange(
            Scope::Account,
            CACHE_KEY,
            CACHE_SCHEMA,
            state.revision,
            value,
            ttl_ms,
        )
        .unwrap_or(false)
        {
            return;
        }
    }
}

fn api_headers(secret: &Value, accept: &str) -> Result<Value> {
    let token = credentials::token(secret)?;
    let mut headers = json!({
        "Content-Type": "application/json",
        "Accept": accept,
        "User-Agent": "TraeClient/TTNet",
        "Authorization": format!("Cloud-IDE-JWT {token}"),
        "X-Cloudide-Token": token,
        "X-Ide-Token": token,
        "X-App-Id": APP_ID,
        "App-Version": CLIENT_VERSION,
        "X-App-Version": CLIENT_VERSION,
        "X-Ide-Version": CLIENT_VERSION,
        "X-App-Version-Code": CLIENT_VERSION_CODE,
        "X-Ide-Version-Code": CLIENT_VERSION_CODE,
        "X-Ide-Version-Type": "stable",
        "X-Plugin-Channel": "stable_cn",
        "Package-Type": "stable_cn",
        "Request-Traffic-Type": "prod",
        "X-User-Region": "CN",
        "X-Harness": "1",
        "X-Bridge-Transport": "aha",
        "X-Agent-Host-Type": "0",
        "X-Lgw-Req-Sdk-Type": "3",
    });
    for (field, header) in [("uid", "X-Uid"), ("machineId", "X-Machine-Id"), ("deviceId", "X-Device-Id")] {
        let raw = super::util::text(secret, &[field]);
        let value = if field == "deviceId" {
            device::ug_device_id(secret)
        } else if field == "machineId" && !super::device::is_64_hex(&raw) {
            sha256_hex(format!("trae-cn-machine\0{raw}\0{}", super::util::text(secret, &["uid"])).as_bytes())
        } else {
            raw
        };
        let value = super::util::header(&value, 480)?;
        if !value.is_empty() {
            headers[header] = json!(value);
        }
    }
    Ok(headers)
}

fn read_json_reply(response: sdk::http::Response, label: &str) -> Result<Value> {
    let status = response.status;
    let bytes = response.bytes(4 * 1024 * 1024).map_err(errors::transport)?;
    if !(200..300).contains(&status) {
        let body = serde_json::from_slice::<Value>(&bytes).unwrap_or(Value::Null);
        let upstream = errors::upstream(status, &body);
        return Err(upload_failed(format!("Trae 图片{label}被上游拒绝（HTTP {status}，code {:?}）", upstream.upstream_code)));
    }
    serde_json::from_slice(&bytes).map_err(|_| upload_failed(format!("Trae 图片{label}响应格式异常")))
}

fn upload_one(secret: &Value, image: &InlineImage, digest: &str) -> Result<String> {
    let url = format!("{TASK_ORIGIN}{UPLOAD_URL_PATH}");
    let body = json!({
        "targets": [format!("{}.{}", uuid_v4()?, image.ext)],
        "biz_type": "image",
    });
    let response = sdk::http::open("POST", &url, api_headers(secret, "application/json")?, Some(&body))
        .map_err(errors::transport)?;
    let meta = read_json_reply(response, "上传凭证申请")?;
    let info = unwrap_envelope(&meta);
    let stores = info
        .get("store_infos")
        .or_else(|| info.get("storeInfos"))
        .and_then(Value::as_array);
    let store = stores
        .and_then(|list| list.first())
        .ok_or_else(|| upload_failed("Trae 图片上传凭证缺少 store_infos".into()))?;
    let store_uri = store
        .get("store_uri")
        .or_else(|| store.get("storeUri"))
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .ok_or_else(|| upload_failed("Trae 图片上传凭证缺少 store_uri".into()))?
        .to_string();
    let auth = store
        .get("auth")
        .or_else(|| store.get("Authorization"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();
    let session_key = info
        .get("session_key")
        .or_else(|| info.get("sessionKey"))
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_string();

    let raw_host = info
        .get("upload_hosts")
        .or_else(|| info.get("uploadHosts"))
        .map(first_upload_host)
        .unwrap_or_default();
    let put_url = if store_uri.starts_with("https://") {
        store_uri.clone()
    } else {
        let host = raw_host.trim_end_matches('/');
        if host.is_empty() {
            return Err(upload_failed("Trae 图片上传凭证缺少 upload_hosts".into()));
        }
        let origin = if host.starts_with("https://") {
            host.to_string()
        } else if host.starts_with("http://") {
            host.replacen("http://", "https://", 1)
        } else {
            format!("https://{host}")
        };
        format!("{origin}/{}", store_uri.trim_start_matches('/'))
    };

    let mut put_headers = json!({
        "Content-Type": image.mime,
        "Content-CRC32": crc32_hex(&image.bytes),
    });
    if !auth.is_empty() {
        put_headers["Authorization"] = json!(auth);
    }
    let response = sdk::http::open_raw("PUT", &put_url, put_headers, Some(&image.bytes))
        .map_err(|err| upload_failed(format!("Trae 图片字节上传连接失败：{}", err.message)))?;
    let put_status = response.status;
    let put_bytes = response.bytes(1024 * 1024).map_err(|err| upload_failed(format!("Trae 图片字节上传读取失败：{}", err.message)))?;
    if !(200..300).contains(&put_status) {
        let text = String::from_utf8_lossy(&put_bytes);
        return Err(upload_failed(format!("Trae 图片字节上传失败（HTTP {put_status}）：{}", text.chars().take(120).collect::<String>())));
    }

    let commit_url = format!("{TASK_ORIGIN}{UPLOAD_COMMIT_PATH}");
    let commit_body = json!({
        "oids": [store_uri],
        "success_oids": [store_uri],
        "session_key": session_key,
        "biz_type": "image",
    });
    let mut override_id = store
        .get("override_resource_id")
        .or_else(|| store.get("overrideResourceId"))
        .and_then(Value::as_str)
        .map(str::to_string);
    if let Ok(resp) = sdk::http::open("POST", &commit_url, api_headers(secret, "application/json")?, Some(&commit_body)) {
        if let Ok(bytes) = resp.bytes(1024 * 1024) {
            if let Ok(value) = serde_json::from_slice::<Value>(&bytes) {
                if let Some(found) = find_override_id(&value) {
                    override_id = Some(found);
                }
            }
        }
    }
    let image_id = override_id.unwrap_or(store_uri);
    cache_put(digest, &image_id);
    Ok(image_id)
}

fn uuid_v4() -> Result<String> {
    super::util::uuid()
}

pub fn resolve_images(secret: &Value, urls: &[String]) -> Result<Vec<String>> {
    let mut ids = Vec::with_capacity(urls.len());
    let mut total_bytes = 0usize;
    for url in urls {
        let remaining = MAX_TOTAL_IMAGE_BYTES.saturating_sub(total_bytes);
        if remaining == 0 {
            return Err(fallback("Trae 单次请求图片总大小超过上限", "trae_image_too_large"));
        }
        let image = parse_inline_image(url, MAX_IMAGE_BYTES.min(remaining))?;
        total_bytes += image.bytes.len();
        let digest = sha256_hex(&image.bytes);
        if let Some(cached) = cache_get(&digest) {
            ids.push(cached);
        } else {
            ids.push(upload_one(secret, &image, &digest)?);
        }
    }
    Ok(ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent2api_wasm_sdk::json;

    fn data_url(mime: &str, bytes: &[u8]) -> String {
        format!("data:{mime};base64,{}", STANDARD.encode(bytes))
    }

    #[test]
    fn parses_supported_inline_images_and_rejects_bad_inputs() {
        let png = [137, 80, 78, 71, 13, 10, 26, 10, 1, 2, 3];
        let parsed = parse_inline_image(&data_url("image/png", &png), MAX_IMAGE_BYTES).expect("png 解析成功");
        assert_eq!(parsed.mime, "image/png");
        assert_eq!(parsed.ext, "png");
        assert_eq!(parsed.bytes, png);

        for mime in ["image/jpeg", "image/webp", "image/gif"] {
            let item = parse_inline_image(&data_url(mime, b"abc"), MAX_IMAGE_BYTES).expect("常见图片格式均支持");
            assert_eq!(item.mime, mime);
        }

        let remote = parse_inline_image("https://example.com/a.png", MAX_IMAGE_BYTES).unwrap_err();
        assert!(is_fallback_error(&remote), "远程 URL 应回退兼容通道: {remote:?}");

        let bad_mime = parse_inline_image(&data_url("image/svg+xml", b"<svg/>"), MAX_IMAGE_BYTES).unwrap_err();
        assert!(is_fallback_error(&bad_mime), "不支持格式应回退兼容通道: {bad_mime:?}");

        let broken = parse_inline_image("data:image/png;base64,%%%", MAX_IMAGE_BYTES).unwrap_err();
        assert!(is_fallback_error(&broken), "损坏 base64 应回退兼容通道: {broken:?}");
    }

    #[test]
    fn enforces_single_image_size_limit() {
        let big = vec![0u8; 1024];
        let url = data_url("image/png", &big);
        let err = parse_inline_image(&url, 512).unwrap_err();
        assert!(is_fallback_error(&err), "超限应回退兼容通道: {err:?}");
    }

    #[test]
    fn crc32_matches_known_vectors() {
        assert_eq!(crc32_hex(b""), "00000000");
        assert_eq!(crc32_hex(b"123456789"), "cbf43926");
        assert_eq!(crc32_hex(b"The quick brown fox jumps over the lazy dog"), "414fa339");
    }

    #[test]
    fn extracts_upload_envelope_fields_and_override_id() {
        let nested = json!({
            "code": 0,
            "Result": {
                "session_key": "sk",
                "store_infos": [{ "store_uri": "bucket/path/a.png", "auth": "tok" }],
                "upload_hosts": ["tos-d-lf.bytedancevod.com"]
            }
        });
        let env = unwrap_envelope(&nested);
        assert_eq!(env["session_key"], json!("sk"));
        assert_eq!(first_upload_host(&env["upload_hosts"]), "tos-d-lf.bytedancevod.com");
        let host_obj = json!([{ "host": "https://tos-d-x.bytedancevod.com" }, "other"]);
        assert_eq!(first_upload_host(&host_obj), "https://tos-d-x.bytedancevod.com");
        assert_eq!(first_upload_host(&json!("only.example.com")), "only.example.com");

        let committed = json!({ "data": { "items": [{ "overrideResourceId": "override-123" }] } });
        assert_eq!(find_override_id(&committed).as_deref(), Some("override-123"));
        assert_eq!(find_override_id(&json!({"ok": true})), None);
    }
}
