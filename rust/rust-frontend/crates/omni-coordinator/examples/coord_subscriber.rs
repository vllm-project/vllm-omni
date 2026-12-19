// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::time::{Duration, Instant};

use omni_coordinator::client::{ClientEvent, CoordinatorSubscriber, Freshness, SubscriberConfig};
use serde_json::{json, Value};
use tokio::io::AsyncReadExt;

fn status_str(s: &omni_wire_schema::legacy_json::ReplicaStatus) -> String {
    format!("{s:?}").to_lowercase()
}

fn line(event: &str, f: Freshness<'_>, extra: Value) {
    let mut obj = json!({
        "event": event,
        "state": f.label(),
        "routable": f.routable().is_some(),
        "digest": f.last().map(|s| s.digest.clone()),
    });
    if let Some(s) = f.last() {
        obj["replicas"] = s
            .list
            .replicas
            .iter()
            .map(|r| {
                json!({
                    "stage_id": r.stage_id,
                    "status": status_str(&r.status),
                    "input_addr": r.input_addr,
                })
            })
            .collect();
    }
    if let (Value::Object(o), Value::Object(e)) = (&mut obj, extra) {
        o.extend(e);
    }
    println!("{obj}");
}

#[tokio::main(flavor = "current_thread")]
async fn main() {
    let mut args = std::env::args().skip(1);
    let Some(endpoint) = args.next() else {
        eprintln!("usage: coord_subscriber <tcp://host:port> [max_age_ms]");
        std::process::exit(2);
    };
    let mut config = SubscriberConfig::default();
    if let Some(ms) = args.next() {
        config.max_age = Duration::from_millis(ms.parse().expect("max_age_ms must be an integer"));
    }

    tokio::spawn(async {
        let mut buf = [0u8; 64];
        let mut stdin = tokio::io::stdin();
        while matches!(stdin.read(&mut buf).await, Ok(n) if n > 0) {}
        std::process::exit(0);
    });

    let mut sub = match CoordinatorSubscriber::connect(&endpoint, config).await {
        Ok(s) => s,
        Err(e) => {
            println!("{}", json!({"event": "error", "reason": e.to_string()}));
            std::process::exit(1);
        }
    };
    line("started", sub.freshness(Instant::now()), json!({}));

    loop {
        let ev = match tokio::time::timeout(Duration::from_secs(1), sub.next_event()).await {
            Err(_) => {
                line("tick", sub.freshness(Instant::now()), json!({}));
                continue;
            }
            Ok(Err(e)) => {
                println!("{}", json!({"event": "error", "reason": e.to_string()}));
                std::process::exit(1);
            }
            Ok(Ok(ev)) => ev,
        };
        let now = Instant::now();
        match ev {
            ClientEvent::Connected => line("connected", sub.freshness(now), json!({})),
            ClientEvent::Disconnected => line("disconnected", sub.freshness(now), json!({})),
            ClientEvent::Snapshot(s) => line("snapshot", sub.freshness(now), json!({"seq": s.seq})),
            ClientEvent::Rejected(r) => line(
                "rejected",
                sub.freshness(now),
                json!({"reason": r.to_string()}),
            ),
            ClientEvent::TransportError(e) => {
                line("transport_error", sub.freshness(now), json!({"reason": e}))
            }
        }
    }
}
