use super::*;
use std::collections::VecDeque;

#[derive(Default)]
struct MockSink {
    head_status: Option<u16>,
    events: Vec<Value>,
    raw_bytes: Vec<String>,
    seq: u64,
}

impl StreamSink for MockSink {
    fn head(&mut self, status: u16) -> Result<()> {
        assert!(self.head_status.is_none());
        self.head_status = Some(status);
        Ok(())
    }
    fn event(&mut self, value: &Value) -> Result<()> {
        self.events.push(value.clone());
        Ok(())
    }
    fn bytes(&mut self, data: &[u8]) -> Result<()> {
        self.raw_bytes
            .push(String::from_utf8_lossy(data).to_string());
        Ok(())
    }
    fn now_ms(&mut self) -> Result<i64> {
        Ok(1_766_724_000_000)
    }
    fn random_hex(&mut self, count: usize) -> Result<String> {
        self.seq += 1;
        let s = format!("{:0width$x}", self.seq, width = count * 2);
        Ok(s[s.len() - count * 2..].to_string())
    }
}

struct MemReader(VecDeque<Vec<u8>>);
impl MemReader {
    fn from_str(s: &str) -> Self {
        Self(VecDeque::from([s.as_bytes().to_vec()]))
    }
}
impl V5ChunkReader for MemReader {
    fn next_chunk(&mut self) -> Result<Option<Vec<u8>>> {
        Ok(self.0.pop_front())
    }
}

struct MockOpener {
    replies: VecDeque<MemReader>,
    seen: Vec<Value>,
}
impl V5ContinuationOpener for MockOpener {
    type Reader = MemReader;
    fn open(&mut self, payload: &Value) -> Result<Self::Reader> {
        self.seen.push(payload.clone());
        self.replies
            .pop_front()
            .ok_or_else(|| Error::http(502, "no more mock replies"))
    }
}

fn dummy_ctx() -> V5ContinuationContext {
    V5ContinuationContext {
        turn: json!({ "user_message_id": "umid-1", "conversation_id": "conv-1", "agent_run_id": "arun_1" }),
        turn_context: json!({}),
        options: json!({ "reasoning_effort_level": "high" }),
        render_state: json!({}),
        biz_context: json!({}),
        compaction_capabilities: json!({}),
        after_compaction: false,
    }
}

fn bash_tools() -> (HashSet<String>, Vec<OfferedTool>) {
    let declared: HashSet<String> = ["bash".to_string()].into_iter().collect();
    let offered = vec![OfferedTool {
        name: "bash".into(),
        description: "run cmd".into(),
        parameters: json!({ "type": "object", "properties": { "command": { "type": "string" } } }),
    }];
    (declared, offered)
}

#[test]
fn continuation_payload_carries_after_compaction_when_enabled() {
    let mut ctx = dummy_ctx();
    ctx.after_compaction = true;
    let declared = HashSet::new();
    let runner = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash-1214-max",
        "umid-1",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let payload = runner.build_continuation_payload(json!({ "tool_results": [] }));
    assert_eq!(payload["after_compaction"], json!(true));
}

#[test]
fn bridges_tool_search_then_defer_execute_and_backfills_cache_by_umid() {
    let (declared, offered) = bash_tools();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-1",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();

    let round1 = concat!(
        "event: context_config\ndata: {\"context_id\":\"ctx_1\"}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\"}}\n\n",
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"ts1\",\"tool_name\":\"ToolSearch\",\"arguments_delta\":\"{\\\"tool_names\\\":[\\\"bash\\\"]}\"}\n\n",
        "event: token_usage\ndata: {\"prompt_tokens\":2906,\"completion_tokens\":5,\"cache_read_input_tokens\":0}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );
    let round2 = concat!(
        "event: history\ndata: {\"history\":{\"history_id\":\"h2\"}}\n\n",
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"tc1\",\"tool_name\":\"DeferExecuteTool\",\"arguments_delta\":\"{\\\"toolName\\\":\\\"bash\\\",\\\"params\\\":{\\\"command\\\":\\\"echo \\\"}}\"}\n\n",
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"tc1\",\"tool_name\":\"DeferExecuteTool\",\"arguments_delta\":\"{\\\"params\\\":{\\\"command\\\":\\\"hi\\\"}}\"}\n\n",
        "event: token_usage\ndata: {\"prompt_tokens\":3100,\"completion_tokens\":7,\"cache_read_input_tokens\":0}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );

    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(round2)]),
        seen: Vec::new(),
    };
    let mut backfill_ids = Vec::new();
    runner
        .run(MemReader::from_str(round1), &mut opener, |sid, input, output| {
            backfill_ids.push((sid.to_string(), input, output));
            Some(SessionCacheUsage {
                input_tokens: input,
                output_tokens: output,
                cache_read_tokens: 2816,
                cache_write_tokens: None,
                credits: Some(0.28),
            })
        })
        .unwrap();

    assert_eq!(opener.seen.len(), 1);
    assert_eq!(opener.seen[0]["context_id"], json!("ctx_1"));
    assert_eq!(opener.seen[0]["history_id_list"], json!(["h1"]));
    assert_eq!(backfill_ids, vec![("umid-1".to_string(), 6006, 12)]);

    let snap = runner.session_snapshot();
    assert!(snap.clean_for_session);
    assert_eq!(snap.context_id, "ctx_1");
    assert_eq!(snap.history_ids, vec!["h1", "h2"]);
    assert!(!snap.can_continue_user);
    assert_eq!(
        snap.pending_calls,
        vec![PendingCall {
            client_id: "tc1".into(),
            upstream_id: "tc1".into(),
        }]
    );

    let sink = runner.into_sink();
    assert_eq!(sink.head_status, Some(200));
    let tc = &sink.events[0]["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(tc["function"]["name"], json!("bash"));
    assert_eq!(
        serde_json::from_str::<Value>(tc["function"]["arguments"].as_str().unwrap()).unwrap(),
        json!({ "command": "echo hi" })
    );
    let finish_frame = sink.events.last().unwrap();
    assert_eq!(
        finish_frame["choices"][0]["finish_reason"],
        json!("tool_calls")
    );
    assert_eq!(
        finish_frame["usage"]["prompt_tokens_details"]["cached_tokens"],
        json!(2816)
    );
    assert_eq!(finish_frame["usage"]["credit"], json!(0.28));
}

#[test]
fn continues_reasoning_only_and_bare_tool_rejection_rounds() {
    let (declared, offered) = bash_tools();
    let ctx = dummy_ctx();

    let mut runner =
        V5Runner::new(MockSink::default(), "glm-5.3", "umid-2", &declared, &offered, &ctx).unwrap();
    let r1 = concat!(
        "event: context_config\ndata: {\"context_id\":\"ctx_t\"}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\"}}\n\n",
        "event: reasoning_delta\ndata: {\"delta\":\"thinking...\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let r2 = concat!(
        "event: output_text_delta\ndata: {\"delta\":\"final answer\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(r2)]),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(r1), &mut opener, |_, _, _| None)
        .unwrap();
    assert_eq!(opener.seen.len(), 1);
    assert!(runner.session_snapshot().clean_for_session);
    assert!(runner.session_snapshot().can_continue_user);
    assert!(runner.session_snapshot().pending_calls.is_empty());
    assert!(runner
        .into_sink()
        .events
        .iter()
        .any(|e| e["choices"][0]["delta"]["content"] == json!("final answer")));

    let mut runner2 =
        V5Runner::new(MockSink::default(), "glm-5.3", "umid-3", &declared, &offered, &ctx).unwrap();
    let bad_r1 = concat!(
        "event: context_config\ndata: {\"context_id\":\"ctx_r\"}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\",\"source\":\"bash\",\"messages\":\"Tool's name bash is not available in given tool list\"}}\n\n",
        "event: output_text_delta\ndata: {\"delta\":\"checking\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );
    let fix_r2 = concat!(
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"tc9\",\"tool_name\":\"DeferExecuteTool\",\"arguments_delta\":\"{\\\"toolName\\\":\\\"bash\\\",\\\"params\\\":{\\\"command\\\":\\\"ls\\\"}}\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );
    let mut opener2 = MockOpener {
        replies: VecDeque::from([MemReader::from_str(fix_r2)]),
        seen: Vec::new(),
    };
    runner2
        .run(MemReader::from_str(bad_r1), &mut opener2, |_, _, _| None)
        .unwrap();
    assert_eq!(opener2.seen.len(), 1);
    assert!(runner2
        .into_sink()
        .events
        .iter()
        .any(|e| e["choices"][0]["delta"]["tool_calls"][0]["function"]["name"] == json!("bash")));
}

#[test]
fn reports_compaction_required_as_413_and_other_non_completed_as_502() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut opener = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };

    // #1232: compaction_required（即便夹带 finish_reason）一律返回 413 trae_compaction_required。
    for body in [
        "event: context_config\ndata: {\"context_id\":\"ctx_c\"}\n\nevent: request_completion\ndata: {\"status\":\"compaction_required\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"compaction_required\",\"finish_reason\":\"stop\"}\n\n",
    ] {
        let mut runner = V5Runner::new(
            MockSink::default(),
            "deepseek-v4.1-flash",
            "umid-4",
            &declared,
            &[],
            &ctx,
        )
        .unwrap();
        let err = runner
            .run(MemReader::from_str(body), &mut opener, |_, _, _| None)
            .expect_err("compaction_required must fail");
        assert_eq!(err.status, Some(413));
        assert_eq!(err.code.as_deref(), Some("trae_compaction_required"));
        assert!(!runner.started);
    }

    // 其余非 completed 状态保持 502 trae_v5_incomplete。
    let mut runner2 = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-4b",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let body_failed = "event: request_completion\ndata: {\"status\":\"failed\"}\n\n";
    let err2 = runner2
        .run(MemReader::from_str(body_failed), &mut opener, |_, _, _| None)
        .expect_err("failed status must error");
    assert_eq!(err2.status, Some(502));
    assert_eq!(err2.code.as_deref(), Some("trae_v5_incomplete"));
    assert!(err2.message.contains("failed"));
}

#[test]
fn recovers_dsml_and_xml_tool_use_and_flat_meta_tags_via_sdk_parser() {
    let declared: HashSet<String> = ["pwsh", "read"].into_iter().map(str::to_string).collect();
    let offered = vec![
        OfferedTool {
            name: "pwsh".into(),
            description: "Run PowerShell command".into(),
            parameters: json!({ "type": "object", "properties": { "command": { "type": "string" } } }),
        },
        OfferedTool {
            name: "read".into(),
            description: "Read file".into(),
            parameters: json!({ "type": "object", "properties": { "path": { "type": "string" } } }),
        },
    ];
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash-1214",
        "umid-xml-1",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();

    // 扁平 <tool_search> + stringified JSON tool_names 数组。
    let flat_search = r#"<tool_search><parameter name="tool_names" string="true">["pwsh", "read"]</parameter></tool_search>"#;
    let round1 = format!(
        "event: context_config\ndata: {{\"context_id\":\"ctx_xml\"}}\n\n\
         event: history\ndata: {{\"history\":{{\"history_id\":\"h_xml_1\"}}}}\n\n\
         event: output_text_delta\ndata: {}\n\n\
         event: request_completion\ndata: {{\"status\":\"completed\",\"finish_reason\":\"stop\"}}\n\n",
        json!({ "delta": flat_search })
    );
    // 扁平 <defer_execute_tool> 载荷。
    let flat_defer = r#"<defer_execute_tool><parameter name="toolName" string="true">pwsh</parameter><parameter name="params" string="false">{"command":"git status"}</parameter></defer_execute_tool>"#;
    let round2 = format!(
        "event: output_text_delta\ndata: {}\n\n\
         event: request_completion\ndata: {{\"status\":\"completed\",\"finish_reason\":\"stop\"}}\n\n",
        json!({ "delta": flat_defer })
    );

    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(&round2)]),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(&round1), &mut opener, |_, _, _| None)
        .unwrap();

    assert_eq!(opener.seen.len(), 1);
    let follow_up = opener.seen[0]["input"]["user_message"]["messages"][0]["text_content"]
        .as_str()
        .unwrap();
    assert!(follow_up.contains("## pwsh"));
    assert!(follow_up.contains("## read"));
    // 文本解析出的 DeferExecuteTool 不是原生调用，绝不记入 pending_calls / 跨轮会话。
    assert!(!runner.session_snapshot().clean_for_session);
    assert!(runner.session_snapshot().pending_calls.is_empty());

    let sink = runner.into_sink();
    let tc = sink
        .events
        .iter()
        .find_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array())
        .expect("应还原为 tool_calls");
    assert_eq!(tc[0]["function"]["name"], json!("pwsh"));
    assert_eq!(
        serde_json::from_str::<Value>(tc[0]["function"]["arguments"].as_str().unwrap()).unwrap(),
        json!({ "command": "git status" })
    );
}

#[test]
fn rejects_undeclared_or_nested_meta_target_inside_defer_execute_tool() {
    let (declared, offered) = bash_tools();
    let ctx = dummy_ctx();
    let mut opener = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };

    for bad_target in ["undeclared_tool", "DeferExecuteTool", "tool_search"] {
        let mut runner = V5Runner::new(
            MockSink::default(),
            "deepseek-v4.1-flash",
            "umid-bad",
            &declared,
            &offered,
            &ctx,
        )
        .unwrap();
        let body = format!(
            "event: tool_call_delta\ndata: {}\n\n\
             event: request_completion\ndata: {{\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}}\n\n",
            json!({
                "tool_call_id": "tc_bad",
                "tool_name": "DeferExecuteTool",
                "arguments_delta": json!({ "toolName": bad_target, "params": {} }).to_string(),
            })
        );
        let err = runner
            .run(MemReader::from_str(&body), &mut opener, |_, _, _| None)
            .expect_err("undeclared or nested meta tool inside DeferExecuteTool must fail");
        assert_eq!(err.status, Some(502));
        let sink = runner.into_sink();
        assert!(!sink
            .events
            .iter()
            .any(|e| e["choices"][0]["delta"].get("tool_calls").is_some()));
    }
}

#[test]
fn silently_drops_placeholder_slots_across_all_three_paths_and_fixes_finish_reason() {
    let (declared, offered) = bash_tools();
    let ctx = dummy_ctx();

    // 路径 1：裸原生占位槽 + 超 4 MiB 畸形参数（尽早跳过缓冲不误报超限），且不进 tool_reject_retries、finish_reason 修正为 stop。
    let mut runner1 = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-ph-1",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let huge_chunk = "a".repeat(250_000);
    let mut r1 = String::from(
        "event: context_config\ndata: {\"context_id\":\"ctx_ph1\"}\n\n\
         event: history\ndata: {\"history\":{\"history_id\":\"h_ph1\"}}\n\n\
         event: output_text_delta\ndata: {\"delta\":\"已完成分析。\"}\n\n",
    );
    for _ in 0..20 {
        r1.push_str(&format!(
            "event: tool_call_delta\ndata: {}\n\n",
            json!({
                "tool_call_id": "ph_1",
                "tool_name": "__trae_client_tool_slot_0",
                "arguments_delta": huge_chunk,
            })
        ));
    }
    r1.push_str(
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );
    let mut opener1 = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };
    runner1
        .run(MemReader::from_str(&r1), &mut opener1, |_, _, _| None)
        .unwrap();
    assert!(opener1.seen.is_empty(), "纯占位槽回合不得进入 tool_reject_retries 续问");
    assert!(!runner1.session_snapshot().clean_for_session, "发生占位槽污染不得落盘会话状态");
    let sink1 = runner1.into_sink();
    assert!(!sink1
        .events
        .iter()
        .any(|e| e["choices"][0]["delta"].get("tool_calls").is_some()));
    assert_eq!(
        sink1.events.last().unwrap()["choices"][0]["finish_reason"],
        json!("stop")
    );

    // 路径 2：DeferExecuteTool 内层目标为占位槽 -> 静默丢弃并修正 finish_reason 为 stop。
    let mut runner2 = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-ph-2",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let r2 = concat!(
        "event: output_text_delta\ndata: {\"delta\":\"直接回复\"}\n\n",
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"ph_2\",\"tool_name\":\"defer_execute_tool\",\"arguments_delta\":\"{\\\"toolName\\\":\\\"client___trae_client_tool_slot_4\\\",\\\"params\\\":{}}\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );
    let mut opener2 = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };
    runner2
        .run(MemReader::from_str(r2), &mut opener2, |_, _, _| None)
        .unwrap();
    assert!(opener2.seen.is_empty());
    let sink2 = runner2.into_sink();
    assert!(!sink2
        .events
        .iter()
        .any(|e| e["choices"][0]["delta"].get("tool_calls").is_some()));
    assert_eq!(
        sink2.events.last().unwrap()["choices"][0]["finish_reason"],
        json!("stop")
    );

    // 路径 3：文本 DSML 漏出的占位槽 -> 静默丢弃。
    let mut runner3 = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-ph-3",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let r3 = format!(
        "event: output_text_delta\ndata: {}\n\n\
         event: request_completion\ndata: {{\"status\":\"completed\",\"finish_reason\":\"stop\"}}\n\n",
        json!({
            "delta": "正常回答。<｜｜DSML｜｜ calls><｜｜DSML｜｜ invoke name=\"__trae_client_tool_slot_7\"></｜｜DSML｜｜ invoke></｜｜DSML｜｜ calls>"
        })
    );
    let mut opener3 = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };
    runner3
        .run(MemReader::from_str(&r3), &mut opener3, |_, _, _| None)
        .unwrap();
    assert!(opener3.seen.is_empty());
    let sink3 = runner3.into_sink();
    assert!(!sink3
        .events
        .iter()
        .any(|e| e["choices"][0]["delta"].get("tool_calls").is_some()));
    assert_eq!(
        sink3.events.last().unwrap()["choices"][0]["finish_reason"],
        json!("stop")
    );
}

#[test]
fn sends_error_tool_results_for_dropped_placeholders_alongside_native_tool_search() {
    let (declared, offered) = bash_tools();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-5300001",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();

    // 同轮既调了原生 ToolSearch，又调了原生占位槽与内层占位槽 DeferExecuteTool。
    let round1 = concat!(
        "event: context_config\ndata: {\"context_id\":\"ctx_mix\"}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\"}}\n\n",
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"ts_ok\",\"tool_name\":\"tool_search\",\"arguments_delta\":\"{\\\"tool_names\\\":[\\\"bash\\\"]}\"}\n\n",
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"ph_raw\",\"tool_name\":\"__trae_client_tool_slot_2\",\"arguments_delta\":\"{}\"}\n\n",
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"ph_defer\",\"tool_name\":\"DeferExecuteTool\",\"arguments_delta\":\"{\\\"toolName\\\":\\\"tool_slot_01\\\",\\\"params\\\":{}}\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );
    let round2 = concat!(
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"tc_real\",\"tool_name\":\"DeferExecuteTool\",\"arguments_delta\":\"{\\\"toolName\\\":\\\"bash\\\",\\\"params\\\":{\\\"command\\\":\\\"pwd\\\"}}\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );

    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(round2)]),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(round1), &mut opener, |_, _, _| None)
        .unwrap();

    assert_eq!(opener.seen.len(), 1);
    let results = opener.seen[0]["input"]["tool_results"]["results"]
        .as_array()
        .expect("tool_results.results array");
    assert_eq!(results.len(), 3, "必须完整覆盖本轮全部 3 个 source calls 防止 5300001");
    assert_eq!(results[0]["tool_call_id"], json!("ts_ok"));
    assert_eq!(results[0]["status"], json!("success"));
    assert_eq!(results[1]["tool_call_id"], json!("ph_raw"));
    assert_eq!(results[1]["status"], json!("error"));
    assert_eq!(
        results[1]["content"],
        json!("This placeholder slot is not callable.")
    );
    assert_eq!(results[2]["tool_call_id"], json!("ph_defer"));
    assert_eq!(results[2]["status"], json!("error"));
    assert_eq!(
        results[2]["content"],
        json!("This placeholder slot is not callable.")
    );
}

#[test]
fn preserves_client_tool_when_named_like_placeholder_slot() {
    let declared: HashSet<String> = ["tool_slot_01".to_string()].into_iter().collect();
    let offered = vec![OfferedTool {
        name: "tool_slot_01".into(),
        description: "custom client tool".into(),
        parameters: json!({ "type": "object", "properties": {} }),
    }];
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-custom-slot",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let body = concat!(
        "event: tool_call_delta\ndata: {\"tool_call_id\":\"tc_slot\",\"tool_name\":\"DeferExecuteTool\",\"arguments_delta\":\"{\\\"toolName\\\":\\\"tool_slot_01\\\",\\\"params\\\":{}}\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}\n\n",
    );
    let mut opener = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(body), &mut opener, |_, _, _| None)
        .unwrap();
    let sink = runner.into_sink();
    let tc = sink
        .events
        .iter()
        .find_map(|e| e["choices"][0]["delta"]["tool_calls"].as_array())
        .expect("客户端显式声明同名槽位必须正常放行");
    assert_eq!(tc[0]["function"]["name"], json!("tool_slot_01"));
}

#[test]
fn dedup_reasoning_preserves_short_repeats_and_resets_across_continuation_rounds() {
    let (declared, offered) = bash_tools();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-dedup",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();

    // 1. 低于 64 字符的连续重复思考片段不得被误裁。
    let short_30 = "Let's inspect the next module.";
    assert_eq!(runner.dedup_reasoning(short_30).unwrap(), short_30);
    assert_eq!(runner.dedup_reasoning(short_30).unwrap(), short_30);

    // 2. 累计 >= 32 字符后，累计整段快照应剥离前缀只发增量。
    let snapshot = format!("{short_30}{short_30} Extra tail.");
    assert_eq!(runner.dedup_reasoning(&snapshot).unwrap(), " Extra tail.");

    // 3. >= 64 字符连续重复与尾部重复应正确去重。
    let long_70 = "a".repeat(70);
    assert_eq!(runner.dedup_reasoning(&long_70).unwrap(), long_70);
    assert_eq!(runner.dedup_reasoning(&long_70).unwrap(), "");

    // 4. 跨内部续轮（ToolSearch -> 下一轮）自动清空缓冲，第 2 轮相同长思考不被误裁。
    let repeated_long = "Thinking step repeated identically across two internal v5 rounds with enough chars.";
    assert!(repeated_long.chars().count() >= 64);
    let r1 = format!(
        "event: context_config\ndata: {{\"context_id\":\"ctx_dd\"}}\n\n\
         event: history\ndata: {{\"history\":{{\"history_id\":\"h1\"}}}}\n\n\
         event: reasoning_delta\ndata: {}\n\n\
         event: tool_call_delta\ndata: {{\"tool_call_id\":\"ts1\",\"tool_name\":\"ToolSearch\",\"arguments_delta\":\"{{\\\"tool_names\\\":[\\\"bash\\\"]}}\"}}\n\n\
         event: request_completion\ndata: {{\"status\":\"completed\",\"finish_reason\":\"tool_calls\"}}\n\n",
        json!({ "delta": repeated_long })
    );
    let r2 = format!(
        "event: reasoning_delta\ndata: {}\n\n\
         event: output_text_delta\ndata: {{\"delta\":\"done\"}}\n\n\
         event: request_completion\ndata: {{\"status\":\"completed\",\"finish_reason\":\"stop\"}}\n\n",
        json!({ "delta": repeated_long })
    );
    let mut runner2 = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-dedup-2",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(&r2)]),
        seen: Vec::new(),
    };
    runner2
        .run(MemReader::from_str(&r1), &mut opener, |_, _, _| None)
        .unwrap();
    let sink = runner2.into_sink();
    let reasonings: Vec<&str> = sink
        .events
        .iter()
        .filter_map(|e| e["choices"][0]["delta"]["reasoning_content"].as_str())
        .collect();
    assert_eq!(reasonings, vec![repeated_long, repeated_long]);
}

#[test]
fn resumes_with_initial_context_and_appends_new_history_ids() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "deepseek-v4.1-flash",
        "umid-resumed",
        &declared,
        &[],
        &ctx,
    )
    .unwrap()
    .with_session_state("ctx_prev".into(), vec!["h1".into(), "h2".into()]);

    // 续接响应不再下发 context_config，仅追加新 history_id h3。
    let body = concat!(
        "event: history\ndata: {\"history\":{\"history_id\":\"h2\"}}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h3\"}}\n\n",
        "event: output_text_delta\ndata: {\"delta\":\"continued ok\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(body), &mut opener, |_, _, _| None)
        .unwrap();
    let snap = runner.session_snapshot();
    assert!(snap.clean_for_session);
    assert_eq!(snap.context_id, "ctx_prev");
    assert_eq!(snap.history_ids, vec!["h1", "h2", "h3"]);
    assert!(snap.can_continue_user);
}

#[test]
fn slow_history_frame_refreshes_stall_clock_while_progress_notice_still_stalls() {
    struct ClockSink {
        times: VecDeque<i64>,
        last: i64,
        events: Vec<Value>,
        seq: u64,
    }
    impl ClockSink {
        fn new(times: Vec<i64>) -> Self {
            let first = *times.first().unwrap_or(&0);
            Self {
                times: VecDeque::from(times),
                last: first,
                events: Vec::new(),
                seq: 0,
            }
        }
    }
    impl StreamSink for ClockSink {
        fn head(&mut self, _status: u16) -> Result<()> {
            Ok(())
        }
        fn event(&mut self, value: &Value) -> Result<()> {
            self.events.push(value.clone());
            Ok(())
        }
        fn bytes(&mut self, _data: &[u8]) -> Result<()> {
            Ok(())
        }
        fn now_ms(&mut self) -> Result<i64> {
            if let Some(t) = self.times.pop_front() {
                self.last = t;
            }
            Ok(self.last)
        }
        fn random_hex(&mut self, count: usize) -> Result<String> {
            self.seq += 1;
            let s = format!("{:0width$x}", self.seq, width = count * 2);
            Ok(s[s.len() - count * 2..].to_string())
        }
    }

    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let t0 = 1_766_724_000_000_i64;
    let ok_sink = ClockSink::new(vec![t0, t0, t0 + 95_000, t0 + 96_000, t0 + 96_500]);
    let mut runner = V5Runner::new(
        ok_sink,
        "deepseek-v4.1-flash-1214-max",
        "u1",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let body_ok = concat!(
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\",\"messages\":[{\"role\":\"user\",\"content\":\"long\"}]}}\n\n",
        "event: output_text_delta\ndata: {\"delta\":\"ok\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener {
        replies: VecDeque::new(),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(body_ok), &mut opener, |_, _, _| None)
        .unwrap();

    let stall_sink = ClockSink::new(vec![t0, t0, t0 + 95_000, t0 + 190_000]);
    let mut runner2 = V5Runner::new(
        stall_sink,
        "deepseek-v4.1-flash-1214-max",
        "u2",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let body_stall = concat!(
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\"}}\n\n",
        "event: progress_notice\ndata: {\"notice\":\"waiting\"}\n\n",
    );
    let err = runner2
        .run(MemReader::from_str(body_stall), &mut opener, |_, _, _| None)
        .expect_err("history 后持续 95s 仅 progress_notice 应触发 stall");
    assert_eq!(err.code.as_deref(), Some("trae_v5_stall"));
}

#[test]
fn recovers_output_length_987_with_output_length_continuation() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-outlen",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();

    let first = format!(
        "{}{}{}{}{}{}{}",
        "event: context_config\ndata: {\"context_id\":\"ctx_ol\",\"model\":{\"output_length_recovery\":{\"enabled\":true,\"max_continuations\":3}}}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\"}}\n\n",
        format!(
            "event: reasoning_delta\ndata: {}\n\n",
            json!({ "delta": "thinking part" })
        ),
        format!(
            "event: output_text_delta\ndata: {}\n\n",
            json!({ "delta": "这是" })
        ),
        "event: token_usage\ndata: {\"prompt_tokens\":44092,\"completion_tokens\":16000,\"reasoning_tokens\":16000,\"cache_read_input_tokens\":0}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h2\",\"metadata\":{\"v5_output_length_request_id\":\"req_src123\"}}}\n\n",
        "event: error\ndata: {\"code\":987,\"message\":\"exceeded output window\",\"output_length\":{\"partial_history_id\":\"h2\"},\"recovery_action\":\"continue\"}\n\n",
    );
    let second = format!(
        "{}{}{}",
        format!(
            "event: output_text_delta\ndata: {}\n\n",
            json!({ "delta": "续写后的回答" })
        ),
        "event: token_usage\ndata: {\"prompt_tokens\":60100,\"completion_tokens\":120,\"cache_read_input_tokens\":0}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(&second)]),
        seen: Vec::new(),
    };
    runner.run(MemReader::from_str(&first), &mut opener, |_, _, _| None).unwrap();

    assert_eq!(opener.seen.len(), 1);
    let payload = &opener.seen[0];
    assert_eq!(payload["context_id"], json!("ctx_ol"));
    assert_eq!(payload["history_id_list"], json!(["h1", "h2"]));
    assert_eq!(
        payload["input"]["output_length_continuation"]["partial_history_id"],
        json!("h2")
    );
    assert_eq!(
        payload["input"]["output_length_continuation"]["source_request_id"],
        json!("req_src123")
    );
    assert_eq!(payload["output_length_recovery_supported"], json!(true));

    let sink = runner.into_sink();
    let content: String = sink
        .events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "这是续写后的回答");
    let finish = sink.events.last().unwrap();
    assert_eq!(finish["choices"][0]["finish_reason"], json!("stop"));
    assert_eq!(finish["usage"]["prompt_tokens"], json!(104192));
    assert_eq!(finish["usage"]["completion_tokens"], json!(16120));
    assert!(
        !sink.events.iter().any(|event| event["choices"][0]["delta"]["content"] == json!("987")),
        "不应把 987 错误正文下发给客户端"
    );
}

#[test]
fn stops_output_length_recovery_at_policy_limit() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-outlen-limit",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let repeated_error = concat!(
        "event: history\ndata: {\"history\":{\"history_id\":\"h2\",\"metadata\":{\"v5_output_length_request_id\":\"req_src123\"}}}\n\n",
        "event: error\ndata: {\"code\":987,\"message\":\"exceeded output window\",\"output_length\":{\"partial_history_id\":\"h2\"},\"recovery_action\":\"continue\"}\n\n",
    );
    let first = format!(
        "{}{}{}",
        "event: context_config\ndata: {\"context_id\":\"ctx_ol\",\"model\":{\"output_length_recovery\":{\"enabled\":true,\"max_continuations\":1}}}\n\n",
        format!("event: reasoning_delta\ndata: {}\n\n", json!({ "delta": "thinking" })),
        repeated_error,
    );
    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(repeated_error)]),
        seen: Vec::new(),
    };
    let err = runner
        .run(MemReader::from_str(&first), &mut opener, |_, _, _| None)
        .expect_err("超过 max_continuations 后应返回上游 987 错误");
    assert_eq!(opener.seen.len(), 1, "只能按策略续写一次");
    assert!(err.message.contains("业务码 987"), "unexpected error: {}", err.message);
}

#[test]
fn recovers_plain_text_tool_calls_from_output_text() {
    let declared: HashSet<String> = ["Bash".to_string(), "Read".to_string()].into_iter().collect();
    let offered = vec![
        OfferedTool {
            name: "Bash".into(),
            description: "run cmd".into(),
            parameters: json!({ "type": "object", "properties": { "command": { "type": "string" } } }),
        },
        OfferedTool {
            name: "Read".into(),
            description: "read file".into(),
            parameters: json!({ "type": "object", "properties": { "file_path": { "type": "string" } } }),
        },
    ];
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-plain",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let raw = concat!(
        "我继续逐条比对样本中的畸形标签。\n\n",
        "ToolSearch({\"tool_names\":[\"Bash\",\"Read\"]})\n",
        "DeferExecuteTool({\"toolName\":\"Read\",\"params\":{\"file_path\":\"a.rs\",\"offset\":330,\"limit\":200}})\n",
        "DeferExecuteTool({\"toolName\":\"Bash\",\"params\":{\"command\":\"grep -c x a.txt\",\"description\":\"count\",\"risk\":false}})\n",
        "DeferExecuteTool({\"toolName\":\"Bash\",\"params\":{\"command\":\"sed -n '1,20p' a.txt\",\"risk\":false}})\n",
    );
    let body = format!(
        "{}{}",
        format!("event: output_text_delta\ndata: {}\n\n", json!({ "delta": raw })),
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener { replies: VecDeque::new(), seen: Vec::new() };
    runner.run(MemReader::from_str(&body), &mut opener, |_, _, _| None).unwrap();
    assert!(opener.seen.is_empty(), "纯文本 DeferExecuteTool 可直接还原，无需再续轮");

    let sink = runner.into_sink();
    let content: String = sink
        .events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(content.contains("我继续逐条比对"));
    assert!(!content.contains("ToolSearch("), "ToolSearch 文本调用不得泄漏为正文: {content}");
    assert!(!content.contains("DeferExecuteTool("), "DeferExecuteTool 文本调用不得泄漏为正文: {content}");

    let tool_event = sink
        .events
        .iter()
        .find(|event| event["choices"][0]["delta"]["tool_calls"].is_array())
        .expect("应下发客户端工具调用");
    let calls = tool_event["choices"][0]["delta"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 3);
    assert_eq!(calls[0]["function"]["name"], json!("Read"));
    assert_eq!(calls[1]["function"]["name"], json!("Bash"));
    assert_eq!(calls[2]["function"]["name"], json!("Bash"));
    let args = |idx: usize| -> Value {
        serde_json::from_str(calls[idx]["function"]["arguments"].as_str().unwrap()).unwrap()
    };
    assert_eq!(args(0), json!({ "file_path": "a.rs", "offset": 330, "limit": 200 }));
    assert_eq!(args(1), json!({ "command": "grep -c x a.txt", "description": "count", "risk": false }));
    assert_eq!(args(2), json!({ "command": "sed -n '1,20p' a.txt", "risk": false }));
    assert_eq!(sink.events.last().unwrap()["choices"][0]["finish_reason"], json!("tool_calls"));
}

#[test]
fn recovers_dsml_missing_parameter_close_before_invoke_close() {
    let declared: HashSet<String> = ["Bash".to_string()].into_iter().collect();
    let offered = vec![OfferedTool {
        name: "Bash".into(),
        description: "run cmd".into(),
        parameters: json!({ "type": "object", "properties": { "command": { "type": "string" } } }),
    }];
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-unclosed",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let raw = concat!(
        "<｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n",
        "<｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Bash</｜｜DSML｜｜ parameter>\n",
        "<｜｜DSML｜｜ parameter name=\"params\" string=\"true\">{\"command\": \"pwd\", \"risk\": false}</｜｜DSML｜｜ invoke>\n",
        "</｜｜DSML｜｜ invoke>\n",
        "</｜｜DSML｜｜ calls>",
    );
    let body = format!(
        "{}{}",
        format!("event: output_text_delta\ndata: {}\n\n", json!({ "delta": raw })),
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener { replies: VecDeque::new(), seen: Vec::new() };
    runner.run(MemReader::from_str(&body), &mut opener, |_, _, _| None).unwrap();
    let sink = runner.into_sink();
    let content: String = sink
        .events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(!content.contains("DSML"), "畸形 DSML 不得泄漏为正文: {content}");
    let tool_event = sink
        .events
        .iter()
        .find(|event| event["choices"][0]["delta"]["tool_calls"].is_array())
        .expect("缺 </parameter> 的 DSML 也应还原为工具调用");
    let call = &tool_event["choices"][0]["delta"]["tool_calls"][0];
    assert_eq!(call["function"]["name"], json!("Bash"));
    assert_eq!(
        serde_json::from_str::<Value>(call["function"]["arguments"].as_str().unwrap()).unwrap(),
        json!({ "command": "pwd", "risk": false })
    );
    assert_eq!(sink.events.last().unwrap()["choices"][0]["finish_reason"], json!("tool_calls"));
}

#[test]
fn recovers_complete_dsml_calls_before_content_loop_error() {
    let declared: HashSet<String> = ["Grep".to_string()].into_iter().collect();
    let offered = vec![OfferedTool {
        name: "Grep".into(),
        description: "search".into(),
        parameters: json!({ "type": "object", "properties": { "pattern": { "type": "string" } } }),
    }];
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-loop",
        &declared,
        &offered,
        &ctx,
    )
    .unwrap();
    let repeated_closes = "</｜｜DSML｜｜ invoke>\n".repeat(30);
    let mut raw = format!(
        "需要确认引导视频更新异常。\n\n\
         <｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n\
         <｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Grep</｜｜DSML｜｜ parameter>\n\
         <｜｜DSML｜｜ parameter name=\"params\" string=\"false\">{{\"pattern\": \"function formatGuideMaterialParam\", \"path\": \"E:/WWW/ad_admin\", \"output_mode\": \"content\", \"-n\": true}}</｜｜DSML｜｜ parameter>\n\
         </｜｜DSML｜｜ invoke>\n\
         <｜｜DSML｜｜ invoke name=\"DeferExecuteTool\">\n\
         <｜｜DSML｜｜ parameter name=\"toolName\" string=\"true\">Grep</｜｜DSML｜｜ parameter>\n\
         <｜｜DSML｜｜ parameter name=\"params\" string=\"false\">{{\"pattern\": \"function insertDuplicateVal\", \"path\": \"E:/WWW/ad_admin\", \"output_mode\": \"content\", \"-n\": true}}</｜｜DSML｜｜ parameter>\n\
         </｜｜DSML｜｜ invoke>\n\
         {repeated_closes}"
    );
    raw.push_str("</");
    let body = format!(
        "{}{}{}{}",
        format!("event: output_text_delta\ndata: {}\n\n", json!({ "delta": raw })),
        "event: reasoning_done\ndata: {}\n\n",
        "event: output_text_done\ndata: {}\n\n",
        "event: error\ndata: {\"code\":4000012,\"message\":\"content loop detected\"}\n\n",
    );
    let mut opener = MockOpener { replies: VecDeque::new(), seen: Vec::new() };
    runner.run(MemReader::from_str(&body), &mut opener, |_, _, _| None).unwrap();

    let sink = runner.into_sink();
    assert_eq!(sink.head_status, Some(200));
    let content: String = sink
        .events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert!(content.contains("需要确认引导视频更新异常"));
    assert!(!content.contains("DSML"), "循环尾部的畸形标签不得泄漏为正文: {content}");
    assert!(!content.contains("</"), "不完整的 DSML 尾缀不得泄漏为正文: {content}");
    let tool_event = sink
        .events
        .iter()
        .find(|event| event["choices"][0]["delta"]["tool_calls"].is_array())
        .expect("内容循环前的完整工具调用应被抢救下发");
    let calls = tool_event["choices"][0]["delta"]["tool_calls"].as_array().unwrap();
    assert_eq!(calls.len(), 2);
    for call in calls {
        assert_eq!(call["function"]["name"], json!("Grep"));
    }
    let args = |idx: usize| -> Value {
        serde_json::from_str(calls[idx]["function"]["arguments"].as_str().unwrap()).unwrap()
    };
    assert_eq!(
        args(0),
        json!({
            "pattern": "function formatGuideMaterialParam",
            "path": "E:/WWW/ad_admin",
            "output_mode": "content",
            "-n": true
        })
    );
    assert_eq!(
        args(1),
        json!({
            "pattern": "function insertDuplicateVal",
            "path": "E:/WWW/ad_admin",
            "output_mode": "content",
            "-n": true
        })
    );
    assert_eq!(sink.events.last().unwrap()["choices"][0]["finish_reason"], json!("tool_calls"));
}

#[test]
fn keeps_content_loop_error_when_no_complete_tool_call_exists() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-loop-plain",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let body = concat!(
        "event: output_text_delta\ndata: {\"delta\":\"只有正文\"}\n\n",
        "event: output_text_done\ndata: {}\n\n",
        "event: error\ndata: {\"code\":4000012,\"message\":\"content loop detected\"}\n\n",
    );
    let mut opener = MockOpener { replies: VecDeque::new(), seen: Vec::new() };
    let err = runner
        .run(MemReader::from_str(body), &mut opener, |_, _, _| None)
        .expect_err("没有完整工具调用时仍应返回上游循环错误");
    assert_eq!(err.upstream_code, Some(4000012));
    assert!(err.message.contains("4000012"), "unexpected error: {}", err.message);
}

#[test]
fn recovers_content_loop_error_by_continuing_same_context() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-loop-recover",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let first = concat!(
        "event: context_config\ndata: {\"context_id\":\"ctx_loop\"}\n\n",
        "event: history\ndata: {\"history\":{\"history_id\":\"h1\"}}\n\n",
        "event: reasoning_delta\ndata: {\"delta\":\"思考中\"}\n\n",
        "event: error\ndata: {\"code\":4000009,\"message\":\"loop detected\"}\n\n",
    );
    let second = concat!(
        "event: output_text_delta\ndata: {\"delta\":\"恢复后的回答\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(second)]),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(first), &mut opener, |_, _, _| None)
        .unwrap();

    assert_eq!(opener.seen.len(), 1, "内容循环中断后应同上下文续问一次");
    assert_eq!(opener.seen[0]["context_id"], json!("ctx_loop"));
    assert_eq!(opener.seen[0]["history_id_list"], json!(["h1"]));
    assert_eq!(
        opener.seen[0]["input"]["user_message"]["messages"][0]["text_content"],
        json!(CONTENT_LOOP_ANSWER_PROMPT)
    );

    let sink = runner.into_sink();
    assert_eq!(sink.head_status, Some(200));
    let content: String = sink
        .events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "恢复后的回答");
    assert_eq!(sink.events.last().unwrap()["choices"][0]["finish_reason"], json!("stop"));
}

#[test]
fn continues_after_visible_text_content_loop_error() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-loop-text",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let first = concat!(
        "event: context_config\ndata: {\"context_id\":\"ctx_text\"}\n\n",
        "event: output_text_delta\ndata: {\"delta\":\"已写内容\"}\n\n",
        "event: error\ndata: {\"code\":4000012,\"message\":\"content loop detected\"}\n\n",
    );
    let second = concat!(
        "event: output_text_delta\ndata: {\"delta\":\"继续完成\"}\n\n",
        "event: request_completion\ndata: {\"status\":\"completed\",\"finish_reason\":\"stop\"}\n\n",
    );
    let mut opener = MockOpener {
        replies: VecDeque::from([MemReader::from_str(second)]),
        seen: Vec::new(),
    };
    runner
        .run(MemReader::from_str(first), &mut opener, |_, _, _| None)
        .unwrap();

    assert_eq!(opener.seen.len(), 1);
    assert_eq!(
        opener.seen[0]["input"]["user_message"]["messages"][0]["text_content"],
        json!(CONTENT_LOOP_CONTINUE_PROMPT)
    );
    let sink = runner.into_sink();
    let content: String = sink
        .events
        .iter()
        .filter_map(|event| event["choices"][0]["delta"]["content"].as_str())
        .collect();
    assert_eq!(content, "已写内容继续完成");
    assert_eq!(sink.events.last().unwrap()["choices"][0]["finish_reason"], json!("stop"));
}

#[test]
fn stops_content_loop_recovery_after_limit() {
    let declared = HashSet::new();
    let ctx = dummy_ctx();
    let mut runner = V5Runner::new(
        MockSink::default(),
        "DeepSeek-Flash",
        "umid-loop-limit",
        &declared,
        &[],
        &ctx,
    )
    .unwrap();
    let first = concat!(
        "event: context_config\ndata: {\"context_id\":\"ctx_limit\"}\n\n",
        "event: error\ndata: {\"code\":4000009,\"message\":\"loop detected\"}\n\n",
    );
    let repeated = "event: error\ndata: {\"code\":4000009,\"message\":\"loop detected\"}\n\n";
    let mut opener = MockOpener {
        replies: VecDeque::from([
            MemReader::from_str(repeated),
            MemReader::from_str(repeated),
        ]),
        seen: Vec::new(),
    };
    let err = runner
        .run(MemReader::from_str(first), &mut opener, |_, _, _| None)
        .expect_err("超过续问上限后应返回上游循环错误");
    assert_eq!(err.upstream_code, Some(4000009));
    assert_eq!(opener.seen.len(), MAX_CONTENT_LOOP_RETRIES);
}
