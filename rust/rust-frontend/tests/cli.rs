// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::process::Command;

#[test]
fn reports_workspace_version() {
    let output = Command::new(env!("CARGO_BIN_EXE_vllm-omni-rs"))
        .arg("--version")
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );

    let stdout = String::from_utf8(output.stdout).unwrap();
    let mut lines = stdout.lines();
    assert_eq!(
        lines.next(),
        Some(concat!("vllm-omni-rs ", env!("CARGO_PKG_VERSION")))
    );
    #[cfg(feature = "python-hooks")]
    assert!(lines.next().unwrap().starts_with("Python 3."));
    assert_eq!(lines.next(), None);
}

#[test]
fn rejects_unknown_arguments() {
    let output = Command::new(env!("CARGO_BIN_EXE_vllm-omni-rs"))
        .arg("--unknown")
        .output()
        .unwrap();
    assert!(!output.status.success());
}
