// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::io::Read;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

const OVERALL_TIMEOUT: Duration = Duration::from_secs(90);

fn ensure_example() -> PathBuf {
    let out = Command::new(env!("CARGO"))
        .args([
            "build",
            "-q",
            "-p",
            "omni-coordinator",
            "--features",
            "client",
            "--example",
            "coord_subscriber",
            "--message-format=json",
        ])
        .current_dir(env!("CARGO_MANIFEST_DIR"))
        .stderr(Stdio::inherit())
        .output()
        .expect("spawn cargo");
    assert!(
        out.status.success(),
        "building coord_subscriber example failed"
    );
    let path = String::from_utf8_lossy(&out.stdout)
        .lines()
        .filter_map(|l| serde_json::from_str::<serde_json::Value>(l).ok())
        .filter(|v| v["reason"] == "compiler-artifact" && v["target"]["name"] == "coord_subscriber")
        .find_map(|v| v["executable"].as_str().map(PathBuf::from))
        .expect("cargo did not report the coord_subscriber executable");
    assert!(
        path.exists(),
        "example binary missing at {}",
        path.display()
    );
    path
}

fn require_pyzmq() {
    let out = Command::new("python3")
        .args(["-I", "-c", "import zmq"])
        .stdin(Stdio::null())
        .output();
    match out {
        Ok(o) if o.status.success() => {}
        Ok(o) => panic!(
            "python3 cannot import zmq (install pyzmq): {}",
            String::from_utf8_lossy(&o.stderr).trim()
        ),
        Err(e) => panic!("python3 not runnable: {e}"),
    }
}

#[test]
#[ignore = "requires pinned Python source and pyzmq"]
fn rust_subscriber_against_pinned_python_coordinator() {
    let omni_src = std::env::var("OMNI_SRC").unwrap_or_default();
    assert!(
        !omni_src.is_empty(),
        "OMNI_SRC must point at the pinned upstream tree for this ignored test"
    );
    assert!(
        Path::new(&omni_src).join("vllm_omni").is_dir(),
        "OMNI_SRC={omni_src} has no vllm_omni/"
    );
    require_pyzmq();
    let exe = ensure_example();
    let script = Path::new(env!("CARGO_MANIFEST_DIR")).join("tests/py/coord_interop.py");

    let mut child = Command::new("python3")
        .arg("-I")
        .arg(&script)
        .arg("--subscriber")
        .arg(&exe)
        .env("OMNI_SRC", &omni_src)
        .stdin(Stdio::null())
        .stdout(Stdio::piped())
        .stderr(Stdio::piped())
        .spawn()
        .expect("spawn python3");

    let start = Instant::now();
    let status = loop {
        if let Some(st) = child.try_wait().unwrap() {
            break Some(st);
        }
        if start.elapsed() > OVERALL_TIMEOUT {
            let _ = child.kill();
            let _ = child.wait();
            break None;
        }
        std::thread::sleep(Duration::from_millis(50));
    };
    let mut out = String::new();
    let mut err = String::new();
    child.stdout.take().unwrap().read_to_string(&mut out).ok();
    child.stderr.take().unwrap().read_to_string(&mut err).ok();
    let tail = |s: &str| {
        let lines: Vec<&str> = s.lines().collect();
        lines[lines.len().saturating_sub(25)..].join("\n")
    };
    let ok = matches!(status, Some(s) if s.success()) && out.lines().any(|l| l == "PASS");
    assert!(
        ok,
        "python interop failed (status={status:?}, {:?})\n--- stdout ---\n{}\n--- stderr ---\n{}",
        start.elapsed(),
        tail(&out),
        tail(&err)
    );
    eprintln!("{}", tail(&out));
}
