//! 网络全部经宿主、沿调用账号/登录 flow 代理；不接收插件自由代理或主机覆盖。

use agent2api_wasm_sdk::{http, json, Error, Result, Value};

use super::{errors, sign, ACCOUNT_BASE, INTEGRATION_BASE, WORKSPACE_BASE};

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RewardVerification {
    pub verification_id: String,
    pub captcha_id: String,
}

#[derive(Debug)]
pub enum WorkspaceError {
    Auth(Error),
    Disabled(Error),
    Precondition(Error),
    NotFound(Error),
    Network(Error),
    Business {
        status: u16,
        code: String,
        message: String,
        verification: Option<RewardVerification>,
    },
}

impl WorkspaceError {
    pub fn detail(&self) -> String {
        match self {
            Self::Auth(error)
            | Self::Disabled(error)
            | Self::Precondition(error)
            | Self::NotFound(error)
            | Self::Network(error) => error.message.clone(),
            Self::Business {
                status,
                code,
                message,
                ..
            } => {
                if !message.is_empty() {
                    message.clone()
                } else if !code.is_empty() {
                    code.clone()
                } else {
                    format!("HTTP {status}")
                }
            }
        }
    }
}

pub fn read_json(response: http::Response, operation: &str, secrets: &[&str]) -> Result<Value> {
    let status = response.status;
    let bytes = response.bytes(4 * 1024 * 1024).map_err(|mut error| {
        error.message = format!("{operation}响应读取失败");
        error
    })?;
    let payload: Value = serde_json::from_slice(&bytes).map_err(|_| {
        if status == 401 {
            Error::http(401, "Loomy 登录态已失效，请重新登录")
        } else {
            Error::http(
                if (400..600).contains(&status) {
                    status
                } else {
                    502
                },
                format!("{operation}未返回有效 JSON"),
            )
        }
    })?;
    if !(200..300).contains(&status) {
        return Err(errors::http_error(status, &payload, secrets));
    }
    Ok(payload)
}

pub fn signed_post(path: &str, body: &Value, operation: &str, secrets: &[&str]) -> Result<Value> {
    let bytes = body.to_string().into_bytes();
    let headers = sign::headers(path, &bytes)?;
    let response = http::open_raw(
        "POST",
        &format!("{ACCOUNT_BASE}{path}"),
        headers,
        Some(&bytes),
    )
    .map_err(|mut error| {
        error.message = format!("{operation}网络请求失败");
        error
    })?;
    read_json(response, operation, secrets)
}

pub fn token_request(
    method: &str,
    path: &str,
    session: &str,
    body: Option<&Value>,
    operation: &str,
) -> Result<Value> {
    if session.is_empty() {
        return Err(Error::http(401, "Loomy 账号缺少 session"));
    }
    let headers = json!({ "token": session, "Authorization": format!("Bearer {session}"),
        "X-Loomy-Client": super::CLIENT_IDENTITY,
        "Content-Type": "application/json", "Accept": "application/json" });
    let response = http::open(method, &format!("{INTEGRATION_BASE}{path}"), headers, body)
        .map_err(|mut error| {
            error.message = format!("{operation}网络请求失败");
            error
        })?;
    let payload = read_json(response, operation, &[session])?;
    if payload.get("error").is_some_and(|error| !error.is_null()) {
        return Err(errors::http_error(502, &payload, &[session]));
    }
    Ok(payload)
}

pub fn workspace_headers(session: &str, has_body: bool) -> Value {
    let mut headers = json!({
        "token": session,
        "Authorization": format!("Bearer {session}"),
        "X-Loomy-Client": super::CLIENT_IDENTITY,
        "Accept": "application/json"
    });
    if has_body {
        headers["Content-Type"] = json!("application/json");
        headers["Origin"] = json!(WORKSPACE_BASE);
    }
    headers
}

fn valid_verification_id(value: &str) -> bool {
    !value.is_empty() && value.len() <= 1024 && value.bytes().all(|byte| byte.is_ascii_graphic())
}

fn valid_captcha_id(value: &str) -> bool {
    !value.is_empty()
        && value.len() <= 128
        && value
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || byte == b'_' || byte == b'-')
}

fn verification_action(payload: &Value) -> bool {
    [
        payload,
        &payload["details"],
        &payload["error"],
        &payload["error"]["details"],
        &payload["data"],
    ]
    .iter()
    .any(|source| {
        source
            .get("action")
            .and_then(Value::as_str)
            .is_some_and(|action| action.eq_ignore_ascii_case("verify"))
    })
}

fn verification_of(payload: &Value) -> Option<RewardVerification> {
    [
        payload,
        &payload["details"],
        &payload["error"],
        &payload["error"]["details"],
        &payload["data"],
    ]
    .iter()
    .find_map(|source| {
        if !source.is_object() {
            return None;
        }
        let verification_id = ["verificationId", "verification_id"]
            .iter()
            .find_map(|key| source.get(*key).and_then(Value::as_str))
            .map(str::trim)
            .filter(|value| valid_verification_id(value))?;
        let captcha_id = ["captchaId", "captcha_id"]
            .iter()
            .find_map(|key| source.get(*key).and_then(Value::as_str))
            .map(str::trim)
            .filter(|value| valid_captcha_id(value))
            .unwrap_or_default()
            .to_string();
        Some(RewardVerification {
            verification_id: verification_id.to_string(),
            captcha_id,
        })
    })
}

pub fn parse_workspace_reply(
    status: u16,
    payload: &Value,
    operation: &str,
    session: &str,
) -> std::result::Result<Value, WorkspaceError> {
    let raw_code = errors::business_code(payload);
    let raw_message = errors::redacted(&errors::message(payload), &[session]);
    if status == 401 || errors::is_workspace_auth(&raw_code) {
        return Err(WorkspaceError::Auth(
            Error::http(401, "Loomy 登录态已失效，请重新登录")
                .with_code("loomy_authentication"),
        ));
    }
    if errors::is_disabled(&raw_code) || raw_message.contains("账号已被停用") {
        let mut error = Error::http(
            403,
            if raw_message.is_empty() {
                "Loomy 账号已被停用".to_string()
            } else {
                format!("{operation}失败：{raw_message}")
            },
        )
        .with_code("loomy_account_disabled");
        error.upstream_code = Some(100003);
        return Err(WorkspaceError::Disabled(error));
    }
    let require_verification = raw_code.eq_ignore_ascii_case("FREE_REWARD_VERIFICATION_REQUIRED")
        || verification_action(payload);
    if require_verification {
        return Err(WorkspaceError::Business {
            status,
            code: "FREE_REWARD_VERIFICATION_REQUIRED".to_string(),
            message: raw_message,
            verification: verification_of(payload),
        });
    }
    if (200..300).contains(&status) && payload["success"] == true {
        if let Some(data) = payload
            .pointer("/data/data")
            .filter(|value| value.is_object())
            .or_else(|| payload.get("data").filter(|value| value.is_object()))
        {
            return Ok(data.clone());
        }
    }
    if status == 404 && raw_code.is_empty() {
        return Err(WorkspaceError::NotFound(Error::http(
            404,
            format!("{operation}接口不存在（HTTP 404）"),
        )));
    }
    Err(WorkspaceError::Business {
        status,
        code: raw_code,
        message: raw_message,
        verification: None,
    })
}

/// Loomy 2.0 Workspace 接口请求：保留非 2xx 响应体里的字符串业务码，供签到与积分查询精确分流。
pub fn workspace_request(
    method: &str,
    path: &str,
    session: &str,
    body: Option<&Value>,
    operation: &str,
) -> std::result::Result<Value, WorkspaceError> {
    workspace_request_with_verification(method, path, session, body, operation, None)
}

pub fn workspace_request_with_verification(
    method: &str,
    path: &str,
    session: &str,
    body: Option<&Value>,
    operation: &str,
    verification_id: Option<&str>,
) -> std::result::Result<Value, WorkspaceError> {
    if session.is_empty() {
        return Err(WorkspaceError::Auth(
            Error::http(401, "Loomy 账号缺少 session").with_code("loomy_authentication"),
        ));
    }
    let mut headers = workspace_headers(session, body.is_some());
    if let Some(verification_id) = verification_id {
        let verification_id = verification_id.trim();
        if !valid_verification_id(verification_id) {
            return Err(WorkspaceError::Business {
                status: 428,
                code: "FREE_REWARD_VERIFICATION_INVALID".to_string(),
                message: "安全验证凭据无效".to_string(),
                verification: None,
            });
        }
        headers["X-Loomy-Reward-Verification"] = json!(verification_id);
    }
    let response = http::open(method, &format!("{WORKSPACE_BASE}{path}"), headers, body).map_err(
        |mut error| {
            error.message = format!("{operation}网络请求失败");
            WorkspaceError::Network(error)
        },
    )?;
    let status = response.status;
    let bytes = response.bytes(4 * 1024 * 1024).map_err(|mut error| {
        error.message = format!("{operation}响应读取失败");
        WorkspaceError::Network(error)
    })?;
    let payload: Value = match serde_json::from_slice(&bytes) {
        Ok(value) => value,
        Err(_) => {
            if status == 401 {
                return Err(WorkspaceError::Auth(
                    Error::http(401, "Loomy 登录态已失效，请重新登录")
                        .with_code("loomy_authentication"),
                ));
            }
            if status == 404 {
                return Err(WorkspaceError::NotFound(Error::http(
                    404,
                    format!("{operation}接口不存在（HTTP 404）"),
                )));
            }
            return Err(WorkspaceError::Network(Error::http(
                if (400..600).contains(&status) {
                    status
                } else {
                    502
                },
                format!("{operation}未返回有效 JSON"),
            )));
        }
    };
    parse_workspace_reply(status, &payload, operation, session)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn workspace_reply_parses_success_and_typed_errors() {
        let ok = json!({
            "success": true,
            "data": { "permanent": 1443, "daily": 0, "dailyCheckIn": { "status": "available" } }
        });
        let data = parse_workspace_reply(200, &ok, "积分汇总", "sec").unwrap();
        assert_eq!(data["permanent"], 1443);

        let unauth = json!({ "success": false, "code": "UNAUTHENTICATED", "message": "expired" });
        assert!(matches!(
            parse_workspace_reply(401, &unauth, "积分汇总", "sec"),
            Err(WorkspaceError::Auth(_))
        ));
        assert!(matches!(
            parse_workspace_reply(200, &unauth, "积分汇总", "sec"),
            Err(WorkspaceError::Auth(_))
        ));

        let disabled = json!({ "success": false, "code": "100003", "desc": "账号已被停用" });
        assert!(matches!(
            parse_workspace_reply(403, &disabled, "积分汇总", "sec"),
            Err(WorkspaceError::Disabled(_))
        ));

        let captcha = json!({
            "success": false,
            "code": "FREE_REWARD_VERIFICATION_REQUIRED",
            "error": "需要完成验证 sec"
        });
        match parse_workspace_reply(403, &captcha, "每日签到", "sec") {
            Err(WorkspaceError::Business {
                status,
                code,
                message,
                ..
            }) => {
                assert_eq!(status, 403);
                assert_eq!(code, "FREE_REWARD_VERIFICATION_REQUIRED");
                assert_eq!(message, "需要完成验证 [已隐藏]");
            }
            other => panic!("unexpected result: {other:?}"),
        }

        let not_found = json!({ "error": "not found" });
        assert!(matches!(
            parse_workspace_reply(404, &not_found, "积分汇总", "sec"),
            Err(WorkspaceError::NotFound(_))
        ));
    }

    #[test]
    fn workspace_headers_include_v2_client_and_origin_for_post() {
        let get_headers = workspace_headers("sess-1", false);
        assert_eq!(get_headers["token"], "sess-1");
        assert_eq!(get_headers["Authorization"], "Bearer sess-1");
        assert_eq!(get_headers["X-Loomy-Client"], super::super::CLIENT_IDENTITY);
        assert!(get_headers.get("Origin").is_none());

        let post_headers = workspace_headers("sess-1", true);
        assert_eq!(post_headers["Content-Type"], "application/json");
        assert_eq!(post_headers["Origin"], WORKSPACE_BASE);
    }

    #[test]
    fn captures_reward_verification_from_error_body_and_details() {
        let payload = json!({
            "success": false,
            "code": "FREE_REWARD_VERIFICATION_REQUIRED",
            "error": "需要完成安全验证",
            "verificationId": "verify-123456",
            "captchaId": "e413ccd653dcac337756536bc4d32413",
            "expiresAt": 1_798_400_000_000i64
        });
        match parse_workspace_reply(403, &payload, "每日签到", "sec") {
            Err(WorkspaceError::Business {
                code, verification, ..
            }) => {
                assert_eq!(code, "FREE_REWARD_VERIFICATION_REQUIRED");
                let verification = verification.expect("应提取安全验证参数");
                assert_eq!(verification.verification_id, "verify-123456");
                assert_eq!(verification.captcha_id, "e413ccd653dcac337756536bc4d32413");
            }
            other => panic!("unexpected result: {other:?}"),
        }

        let envelope = json!({
            "success": false,
            "message": "需要验证",
            "details": {
                "action": "verify",
                "verification_id": "verify-abc",
                "captcha_id": "e413ccd653dcac337756536bc4d32413"
            }
        });
        match parse_workspace_reply(200, &envelope, "每日签到", "sec") {
            Err(WorkspaceError::Business {
                status,
                code,
                verification,
                ..
            }) => {
                assert_eq!(status, 200);
                assert_eq!(code, "FREE_REWARD_VERIFICATION_REQUIRED");
                let verification = verification.expect("应提取 details 中的验证参数");
                assert_eq!(verification.verification_id, "verify-abc");
                assert_eq!(verification.captcha_id, "e413ccd653dcac337756536bc4d32413");
            }
            other => panic!("unexpected result: {other:?}"),
        }
    }

    #[test]
    fn rejects_unsafe_verification_header_values() {
        let result = workspace_request_with_verification(
            "POST",
            "/api/test",
            "sec",
            Some(&json!({})),
            "测试",
            Some("bad\r\nvalue"),
        );
        assert!(matches!(
            result,
            Err(WorkspaceError::Business {
                status: 428,
                code,
                ..
            }) if code == "FREE_REWARD_VERIFICATION_INVALID"
        ));
    }
}
