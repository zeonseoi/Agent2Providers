//! Loomy 2.0 每日手动签到：先读 Workspace 积分汇总核对 dailyCheckIn.status，
//! 仅在 status == "available" 时带北京时间 businessDate 提交 daily-check-in，绝不盲发、绝不假报成功。

use agent2api_wasm_sdk::{self as sdk, json, AccountLock, Result, Value};
use chrono::NaiveDate;

use super::{
    account, balance,
    client::{self, RewardVerification, WorkspaceError},
    verification,
};

const FIRST_LOGIN_PATH: &str = "/api/workspace/points/first-login";
const DAILY_CHECK_IN_PATH: &str = "/api/workspace/points/daily-check-in";
const VERIFY_PATH: &str = "/api/workspace/points/reward-verification/verify";
const CHECKIN_BUDGET_MS: i64 = 110_000;
const MAX_VERIFY_ATTEMPTS: usize = 3;
const MIN_VERIFY_REMAINING_MS: i64 = 15_000;

fn acquire_lock() -> std::result::Result<AccountLock, WorkspaceError> {
    AccountLock::acquire().map_err(WorkspaceError::Precondition)
}

fn beijing_date(now_ms: i64) -> String {
    chrono::DateTime::from_timestamp_millis(now_ms + 8 * 3_600_000)
        .map(|dt| dt.format("%Y-%m-%d").to_string())
        .unwrap_or_default()
}

fn valid_business_date(value: &str) -> bool {
    let trimmed = value.trim();
    trimmed.len() == 10 && NaiveDate::parse_from_str(trimmed, "%Y-%m-%d").is_ok()
}

fn format_points(value: f64) -> String {
    if value.is_finite() && value.fract() == 0.0 && value >= 0.0 && value <= i64::MAX as f64 {
        (value as i64).to_string()
    } else {
        value.to_string()
    }
}

fn report(outcome: &str, credit: Option<String>, message: String) -> Value {
    json!({
        "outcome": outcome,
        "credit": credit,
        "streak": null,
        "message": message
    })
}

fn read_summary_with_init<FRead, FInit>(
    fetch_summary: &mut FRead,
    init_first_login: &mut FInit,
) -> std::result::Result<Value, WorkspaceError>
where
    FRead: FnMut() -> std::result::Result<Value, WorkspaceError>,
    FInit: FnMut() -> std::result::Result<Value, WorkspaceError>,
{
    let summary = fetch_summary()?;
    if balance::has_workspace_fields(&summary) {
        return Ok(summary);
    }
    // 极少数未建档新号：先幂等初始化 Workspace 积分档案再重读一次状态。
    match init_first_login() {
        Ok(_) => {}
        Err(WorkspaceError::Auth(error)) => return Err(WorkspaceError::Auth(error)),
        Err(WorkspaceError::Disabled(error)) => return Err(WorkspaceError::Disabled(error)),
        Err(WorkspaceError::Precondition(error)) => {
            return Err(WorkspaceError::Precondition(error))
        }
        Err(_) => {}
    }
    fetch_summary()
}

fn run_checkin<FRead, FInit, FSubmit, FVerify, FPrepare, FNow>(
    mut fetch_summary: FRead,
    mut init_first_login: FInit,
    mut submit_checkin: FSubmit,
    mut verify_reward: FVerify,
    mut prepare_verification: FPrepare,
    mut now_ms: FNow,
    manual: bool,
) -> Result<Value>
where
    FRead: FnMut() -> std::result::Result<Value, WorkspaceError>,
    FInit: FnMut() -> std::result::Result<Value, WorkspaceError>,
    FSubmit: FnMut(&str, Option<&str>) -> std::result::Result<Value, WorkspaceError>,
    FVerify: FnMut(&RewardVerification, &str) -> std::result::Result<(), WorkspaceError>,
    FPrepare: FnMut(&str, &str, &str, bool, i64) -> Result<String>,
    FNow: FnMut() -> i64,
{
    let deadline = now_ms().saturating_add(CHECKIN_BUDGET_MS);
    let mut date_retries = 0usize;
    'read_state: loop {
        let summary = match read_summary_with_init(&mut fetch_summary, &mut init_first_login) {
            Ok(summary) => summary,
            Err(WorkspaceError::Auth(error))
            | Err(WorkspaceError::Disabled(error))
            | Err(WorkspaceError::Precondition(error)) => {
                return Err(error);
            }
            Err(error) => {
                return Ok(report(
                    "failed",
                    None,
                    format!("每日签到状态读取失败：{}", error.detail()),
                ));
            }
        };

        let Some(checkin) = summary.get("dailyCheckIn").filter(|value| value.is_object()) else {
            return Ok(report(
                "inactive",
                None,
                "上游未返回每日签到状态".to_string(),
            ));
        };
        let status = checkin["status"].as_str().map(str::trim).unwrap_or("");
        match status {
            "claimed" => {
                let daily = balance::number(&summary, "daily")
                    .or_else(|| balance::number(&summary, "dailyBalance"));
                let message = match daily {
                    Some(value) => {
                        format!("今日已领取每日赠送积分（当前每日余额 {}）", format_points(value))
                    }
                    None => "今日已领取每日赠送积分".to_string(),
                };
                return Ok(report("done", None, message));
            }
            "inactive" => {
                return Ok(report(
                    "inactive",
                    None,
                    "今日每日签到活动未开启".to_string(),
                ));
            }
            "available" => {}
            other => {
                let label = if other.is_empty() { "未返回" } else { other };
                return Ok(report(
                    "ineligible",
                    None,
                    format!("当前每日签到状态不可领取（{label}）"),
                ));
            }
        }

        let business_date = checkin["businessDate"]
            .as_str()
            .map(str::trim)
            .filter(|value| valid_business_date(value))
            .map(str::to_string)
            .unwrap_or_else(|| beijing_date(now_ms()));
        if !valid_business_date(&business_date) {
            return Ok(report(
                "failed",
                None,
                "无法确定有效的每日签到业务日期".to_string(),
            ));
        }

        let plan_id = format!("loomy_daily_checkin:{business_date}");
        let plan_name = "Loomy 每日签到积分";
        let mut verification_id: Option<String> = None;
        let mut verify_attempts = 0usize;

        loop {
            match submit_checkin(&business_date, verification_id.as_deref()) {
                Ok(data) => {
                    let after_ci = data.get("dailyCheckIn").filter(|value| value.is_object());
                    let confirmed = after_ci.is_some_and(|item| {
                        item["status"].as_str().map(str::trim) == Some("claimed")
                            && item["businessDate"].as_str().map(str::trim)
                                == Some(business_date.as_str())
                    });
                    if !confirmed {
                        return Ok(report(
                            "failed",
                            None,
                            "每日签到结果暂未确认，请刷新积分核对".to_string(),
                        ));
                    }
                    let amount = after_ci
                        .and_then(|item| balance::number(item, "amount"))
                        .or_else(|| balance::number(checkin, "amount"))
                        .filter(|value| *value > 0.0);
                    let credit = amount.map(format_points);

                    // 领取已确认后尽力回读一次最新每日余额用于提示；回读失败绝不推翻已成功的领取结果。
                    let daily_after = match fetch_summary() {
                        Ok(after_summary) => balance::number(&after_summary, "daily")
                            .or_else(|| balance::number(&after_summary, "dailyBalance")),
                        Err(WorkspaceError::Auth(error))
                        | Err(WorkspaceError::Disabled(error))
                        | Err(WorkspaceError::Precondition(error)) => return Err(error),
                        Err(_) => None,
                    };
                    let message = match (&credit, daily_after) {
                        (Some(credit), Some(daily)) => format!(
                            "每日赠送积分已领取（+{credit}，当前每日余额 {}）",
                            format_points(daily)
                        ),
                        (Some(credit), None) => format!("每日赠送积分已领取（+{credit}）"),
                        (None, Some(daily)) => {
                            format!("每日赠送积分已领取（当前每日余额 {}）", format_points(daily))
                        }
                        (None, None) => "每日赠送积分已领取".to_string(),
                    };
                    return Ok(report("claimed", credit, message));
                }
                Err(WorkspaceError::Auth(error))
                | Err(WorkspaceError::Disabled(error))
                | Err(WorkspaceError::Precondition(error)) => {
                    return Err(error);
                }
                Err(WorkspaceError::Business {
                    code,
                    message,
                    verification,
                    ..
                }) => {
                    let normalized = code.trim().to_ascii_uppercase();
                    if normalized == "DAILY_CHECK_IN_DATE_CHANGED" {
                        if date_retries == 0 {
                            date_retries += 1;
                            continue 'read_state;
                        }
                        return Ok(report(
                            "failed",
                            None,
                            "每日签到业务日期连续变化，请稍后重试".to_string(),
                        ));
                    }
                    if normalized == "FREE_REWARD_VERIFICATION_REQUIRED" {
                        let Some(challenge) = verification else {
                            if verification_id.take().is_some()
                                && verify_attempts < MAX_VERIFY_ATTEMPTS
                            {
                                continue;
                            }
                            return Ok(report(
                                "captcha",
                                None,
                                "今日签到需要安全验证，请在 Loomy 官方客户端内手动领取".to_string(),
                            ));
                        };
                        if verify_attempts >= MAX_VERIFY_ATTEMPTS {
                            return Ok(report(
                                "captcha",
                                None,
                                "安全验证未通过或已失效，请重新签到并完成验证".to_string(),
                            ));
                        }
                        if deadline.saturating_sub(now_ms()) < MIN_VERIFY_REMAINING_MS {
                            return Ok(report(
                                "captcha",
                                None,
                                "安全验证剩余时间不足，请稍后重新签到".to_string(),
                            ));
                        }
                        verify_attempts += 1;
                        let captcha_id = verification::normalize_captcha_id(&challenge.captcha_id);
                        let param = match prepare_verification(
                            &plan_id,
                            plan_name,
                            &captcha_id,
                            manual,
                            deadline,
                        ) {
                            Ok(param) => param,
                            Err(error) if error.status == Some(428) => {
                                return Ok(report("captcha", None, error.message));
                            }
                            Err(error) => return Err(error),
                        };
                        match verify_reward(&challenge, &param) {
                            Ok(()) => {
                                verification_id = Some(challenge.verification_id);
                                continue;
                            }
                            Err(WorkspaceError::Auth(error))
                            | Err(WorkspaceError::Disabled(error))
                            | Err(WorkspaceError::Precondition(error)) => return Err(error),
                            Err(WorkspaceError::Business { code, .. })
                                if code.eq_ignore_ascii_case(
                                    "FREE_REWARD_VERIFICATION_INVALID",
                                ) =>
                            {
                                verification_id = None;
                                if verify_attempts < MAX_VERIFY_ATTEMPTS
                                    && deadline.saturating_sub(now_ms()) >= MIN_VERIFY_REMAINING_MS
                                {
                                    continue;
                                }
                                return Ok(report(
                                    "captcha",
                                    None,
                                    "安全验证未通过或已失效，请重新签到并完成验证".to_string(),
                                ));
                            }
                            Err(error) => {
                                let detail = error.detail();
                                let text = if detail.is_empty() {
                                    "安全验证提交失败，请稍后重试".to_string()
                                } else {
                                    format!("安全验证提交失败：{detail}")
                                };
                                return Ok(report("failed", None, text));
                            }
                        }
                    }
                    if normalized == "FREE_REWARD_VERIFICATION_INVALID" {
                        verification_id = None;
                        if verify_attempts < MAX_VERIFY_ATTEMPTS
                            && deadline.saturating_sub(now_ms()) >= MIN_VERIFY_REMAINING_MS
                        {
                            continue;
                        }
                        return Ok(report(
                            "captcha",
                            None,
                            "安全验证未通过或已失效，请重新签到".to_string(),
                        ));
                    }
                    if normalized == "FREE_REWARD_REJECTED" {
                        let text = if message.is_empty() {
                            "当前账号暂不满足每日积分领取条件".to_string()
                        } else {
                            message
                        };
                        return Ok(report("ineligible", None, text));
                    }
                    let detail = if !message.is_empty() {
                        message
                    } else if !code.is_empty() {
                        code
                    } else {
                        "上游未确认领取结果".to_string()
                    };
                    return Ok(report(
                        "failed",
                        None,
                        format!("每日赠送积分领取失败：{detail}"),
                    ));
                }
                Err(error) => {
                    return Ok(report(
                        "failed",
                        None,
                        format!("每日赠送积分领取失败：{}", error.detail()),
                    ));
                }
            }
        }
    }
}

pub fn claim(manual: bool) -> Result<Value> {
    let before_lock = account::current()?;
    run_checkin(
        || {
            let _lock = acquire_lock()?;
            account::ensure_current(&before_lock).map_err(WorkspaceError::Precondition)?;
            let record = account::current().map_err(WorkspaceError::Precondition)?;
            balance::read_workspace_summary(&record)
        },
        || {
            let _lock = acquire_lock()?;
            account::ensure_current(&before_lock).map_err(WorkspaceError::Precondition)?;
            let record = account::current().map_err(WorkspaceError::Precondition)?;
            let session = account::token(&record["secret"]).map_err(WorkspaceError::Auth)?;
            let data = client::workspace_request(
                "POST",
                FIRST_LOGIN_PATH,
                &session,
                Some(&json!({})),
                "每日积分档案初始化",
            )?;
            account::ensure_current(&record).map_err(WorkspaceError::Precondition)?;
            Ok(data)
        },
        |business_date, verification_id| {
            let _lock = acquire_lock()?;
            account::ensure_current(&before_lock).map_err(WorkspaceError::Precondition)?;
            let record = account::current().map_err(WorkspaceError::Precondition)?;
            let session = account::token(&record["secret"]).map_err(WorkspaceError::Auth)?;
            let data = client::workspace_request_with_verification(
                "POST",
                DAILY_CHECK_IN_PATH,
                &session,
                Some(&json!({ "businessDate": business_date })),
                "每日积分签到",
                verification_id,
            )?;
            account::ensure_current(&record).map_err(WorkspaceError::Precondition)?;
            Ok(data)
        },
        |challenge, param| {
            let _lock = acquire_lock()?;
            account::ensure_current(&before_lock).map_err(WorkspaceError::Precondition)?;
            let record = account::current().map_err(WorkspaceError::Precondition)?;
            let session = account::token(&record["secret"]).map_err(WorkspaceError::Auth)?;
            let Some(materials) = verification::parse_materials(param) else {
                return Err(WorkspaceError::Business {
                    status: 428,
                    code: "FREE_REWARD_VERIFICATION_INVALID".to_string(),
                    message: "安全验证结果格式无效".to_string(),
                    verification: None,
                });
            };
            let body = json!({
                "verificationId": challenge.verification_id,
                "lot_number": materials.lot_number,
                "captcha_output": materials.captcha_output,
                "pass_token": materials.pass_token,
                "gen_time": materials.gen_time
            });
            client::workspace_request(
                "POST",
                VERIFY_PATH,
                &session,
                Some(&body),
                "积分领取安全验证",
            )?;
            account::ensure_current(&record).map_err(WorkspaceError::Precondition)?;
            Ok(())
        },
        |plan_id, plan_name, captcha_id, manual, deadline| {
            verification::prepare(plan_id, plan_name, captcha_id, manual, deadline)
        },
        sdk::now,
        manual,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use agent2api_wasm_sdk::Error;

    fn run_plain<FRead, FInit, FSubmit, FNow>(
        mut fetch_summary: FRead,
        mut init_first_login: FInit,
        mut submit_checkin: FSubmit,
        mut now_ms: FNow,
    ) -> Result<Value>
    where
        FRead: FnMut() -> std::result::Result<Value, WorkspaceError>,
        FInit: FnMut() -> std::result::Result<Value, WorkspaceError>,
        FSubmit: FnMut(&str) -> std::result::Result<Value, WorkspaceError>,
        FNow: FnMut() -> i64,
    {
        run_checkin(
            &mut fetch_summary,
            &mut init_first_login,
            |date, verification_id| {
                assert!(verification_id.is_none(), "普通流程不应携带验证头");
                submit_checkin(date)
            },
            |_, _| unreachable!("普通流程不应提交安全验证"),
            |_, _, _, _, _| unreachable!("普通流程不应发起安全验证"),
            &mut now_ms,
            false,
        )
    }

    #[test]
    fn beijing_date_handles_utc_boundary_and_year_rollover() {
        let before_midnight = chrono::DateTime::parse_from_rfc3339("2026-12-31T15:59:59Z")
            .unwrap()
            .timestamp_millis();
        let after_midnight = chrono::DateTime::parse_from_rfc3339("2026-12-31T16:00:00Z")
            .unwrap()
            .timestamp_millis();
        assert_eq!(beijing_date(before_midnight), "2026-12-31");
        assert_eq!(beijing_date(after_midnight), "2027-01-01");
    }

    #[test]
    fn already_claimed_inactive_and_unknown_never_post_checkin() {
        for (status, expected_outcome) in [
            ("claimed", "done"),
            ("inactive", "inactive"),
            ("paused", "ineligible"),
        ] {
            let mut submits = 0;
            let result = run_plain(
                || {
                    Ok(json!({
                        "permanent": 1443,
                        "daily": 5000,
                        "dailyCheckIn": { "status": status, "amount": 5000, "businessDate": "2026-12-27" }
                    }))
                },
                || unreachable!("initialized account must not call first-login"),
                |_| {
                    submits += 1;
                    Ok(json!({}))
                },
                || 1_798_358_400_000,
            )
            .unwrap();
            assert_eq!(submits, 0, "status={status} should not submit checkin");
            assert_eq!(result["outcome"], expected_outcome);
            assert!(result["credit"].is_null());
        }
    }

    #[test]
    fn available_submits_business_date_and_returns_claimed_with_credit() {
        let mut reads = 0;
        let mut submitted_date = String::new();
        let result = run_plain(
            || {
                reads += 1;
                if reads == 1 {
                    Ok(json!({
                        "permanent": 1443,
                        "daily": 0,
                        "dailyCheckIn": { "status": "available", "amount": 5000, "businessDate": "2026-12-27" }
                    }))
                } else {
                    Ok(json!({
                        "permanent": 1443,
                        "daily": 5000,
                        "dailyCheckIn": { "status": "claimed", "amount": 5000, "businessDate": "2026-12-27" }
                    }))
                }
            },
            || unreachable!(),
            |date| {
                submitted_date = date.to_string();
                Ok(json!({
                    "dailyCheckIn": { "status": "claimed", "amount": 5000, "businessDate": date }
                }))
            },
            || 1_798_358_400_000,
        )
        .unwrap();
        assert_eq!(submitted_date, "2026-12-27");
        assert_eq!(reads, 2);
        assert_eq!(result["outcome"], "claimed");
        assert_eq!(result["credit"], "5000");
        assert!(result["message"].as_str().unwrap().contains("当前每日余额 5000"));
    }

    #[test]
    fn date_changed_refreshes_summary_and_retries_once() {
        let mut reads = 0;
        let mut submitted = Vec::new();
        let result = run_plain(
            || {
                reads += 1;
                let date = if reads == 1 { "2026-12-26" } else { "2026-12-27" };
                let status = if reads <= 2 { "available" } else { "claimed" };
                let daily = if reads <= 2 { 0 } else { 5000 };
                Ok(json!({
                    "permanent": 1000,
                    "daily": daily,
                    "dailyCheckIn": { "status": status, "amount": 5000, "businessDate": date }
                }))
            },
            || unreachable!(),
            |date| {
                submitted.push(date.to_string());
                if submitted.len() == 1 {
                    Err(WorkspaceError::Business {
                        status: 409,
                        code: "DAILY_CHECK_IN_DATE_CHANGED".into(),
                        message: "date changed".into(),
                        verification: None,
                    })
                } else {
                    Ok(json!({
                        "dailyCheckIn": { "status": "claimed", "amount": 5000, "businessDate": date }
                    }))
                }
            },
            || 1_798_358_400_000,
        )
        .unwrap();
        assert_eq!(submitted, vec!["2026-12-26", "2026-12-27"]);
        assert_eq!(result["outcome"], "claimed");
        assert_eq!(result["credit"], "5000");
    }

    #[test]
    fn maps_captcha_rejected_and_unconfirmed_without_false_positive() {
        let captcha = run_plain(
            || {
                Ok(json!({
                    "permanent": 1000,
                    "daily": 0,
                    "dailyCheckIn": { "status": "available", "amount": 5000, "businessDate": "2026-12-27" }
                }))
            },
            || unreachable!(),
            |_| {
                Err(WorkspaceError::Business {
                    status: 403,
                    code: "FREE_REWARD_VERIFICATION_REQUIRED".into(),
                    message: "captcha".into(),
                    verification: None,
                })
            },
            || 1_798_358_400_000,
        )
        .unwrap();
        assert_eq!(captcha["outcome"], "captcha");

        let rejected = run_plain(
            || {
                Ok(json!({
                    "permanent": 1000,
                    "daily": 0,
                    "dailyCheckIn": { "status": "available", "amount": 5000, "businessDate": "2026-12-27" }
                }))
            },
            || unreachable!(),
            |_| {
                Err(WorkspaceError::Business {
                    status: 403,
                    code: "FREE_REWARD_REJECTED".into(),
                    message: "风控限制".into(),
                    verification: None,
                })
            },
            || 1_798_358_400_000,
        )
        .unwrap();
        assert_eq!(rejected["outcome"], "ineligible");
        assert_eq!(rejected["message"], "风控限制");

        // 响应日期与提交日期不一致时绝不报成功。
        let mismatched = run_plain(
            || {
                Ok(json!({
                    "permanent": 1000,
                    "daily": 0,
                    "dailyCheckIn": { "status": "available", "amount": 5000, "businessDate": "2026-12-27" }
                }))
            },
            || unreachable!(),
            |_| {
                Ok(json!({
                    "dailyCheckIn": { "status": "claimed", "amount": 5000, "businessDate": "2026-12-26" }
                }))
            },
            || 1_798_358_400_000,
        )
        .unwrap();
        assert_eq!(mismatched["outcome"], "failed");
    }

    #[test]
    fn empty_profile_calls_first_login_once_before_reading_summary() {
        let mut reads = 0;
        let mut inits = 0;
        let result = run_plain(
            || {
                reads += 1;
                if reads == 1 {
                    Ok(json!({}))
                } else {
                    Ok(json!({
                        "permanent": 5000,
                        "daily": 5000,
                        "dailyCheckIn": { "status": "claimed", "amount": 5000, "businessDate": "2026-12-27" }
                    }))
                }
            },
            || {
                inits += 1;
                Ok(json!({}))
            },
            |_| unreachable!(),
            || 1_798_358_400_000,
        )
        .unwrap();
        assert_eq!(inits, 1);
        assert_eq!(reads, 2);
        assert_eq!(result["outcome"], "done");
    }

    #[test]
    fn captcha_flow_verifies_materials_and_retries_with_verification_header() {
        let mut reads = 0;
        let mut submits: Vec<(String, Option<String>)> = Vec::new();
        let mut prepares = 0;
        let mut verified = Vec::new();
        let result = run_checkin(
            || {
                reads += 1;
                if reads == 1 {
                    Ok(json!({
                        "permanent": 1000,
                        "daily": 0,
                        "dailyCheckIn": { "status": "available", "amount": 5000, "businessDate": "2026-12-29" }
                    }))
                } else {
                    Ok(json!({
                        "permanent": 1000,
                        "daily": 5000,
                        "dailyCheckIn": { "status": "claimed", "amount": 5000, "businessDate": "2026-12-29" }
                    }))
                }
            },
            || unreachable!(),
            |date, verification_id| {
                submits.push((date.to_string(), verification_id.map(str::to_string)));
                if verification_id.is_none() {
                    Err(WorkspaceError::Business {
                        status: 403,
                        code: "FREE_REWARD_VERIFICATION_REQUIRED".into(),
                        message: "verify".into(),
                        verification: Some(RewardVerification {
                            verification_id: "verify-1".into(),
                            captcha_id: "e413ccd653dcac337756536bc4d32413".into(),
                        }),
                    })
                } else {
                    Ok(json!({
                        "dailyCheckIn": { "status": "claimed", "amount": 5000, "businessDate": date }
                    }))
                }
            },
            |challenge, param| {
                verified.push((challenge.verification_id.clone(), param.to_string()));
                assert!(verification::parse_materials(param).is_some());
                Ok(())
            },
            |plan_id, plan_name, captcha_id, manual, _| {
                prepares += 1;
                assert!(plan_id.contains("2026-12-29"));
                assert_eq!(plan_name, "Loomy 每日签到积分");
                assert_eq!(captcha_id, "e413ccd653dcac337756536bc4d32413");
                assert!(!manual);
                Ok(json!({
                    "lot_number": "lot",
                    "captcha_output": "output",
                    "pass_token": "token",
                    "gen_time": "1798516800"
                })
                .to_string())
            },
            || 1_798_520_000_000,
            false,
        )
        .unwrap();
        assert_eq!(prepares, 1);
        assert_eq!(verified.len(), 1);
        assert_eq!(verified[0].0, "verify-1");
        assert_eq!(submits.len(), 2);
        assert_eq!(submits[0].1, None);
        assert_eq!(submits[1].1.as_deref(), Some("verify-1"));
        assert_eq!(result["outcome"], "claimed");
        assert_eq!(result["credit"], "5000");
    }

    #[test]
    fn auth_error_propagates_to_host_for_relogin() {
        let err = run_plain(
            || Err(WorkspaceError::Auth(Error::http(401, "expired").with_code("loomy_authentication"))),
            || unreachable!(),
            |_| unreachable!(),
            || 1_798_358_400_000,
        )
        .unwrap_err();
        assert_eq!(err.status, Some(401));
        assert_eq!(err.code.as_deref(), Some("loomy_authentication"));
    }
}
