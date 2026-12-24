// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::process::ExitCode;

use omni_orchestrator::replay::replay_bytes;

const USAGE: &str = "usage: omni-replay <trace.json>";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let path = match args.as_slice() {
        [flag] if flag == "-h" || flag == "--help" => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        [path] if !path.starts_with('-') => path,
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    };
    let bytes = match std::fs::read(path) {
        Ok(bytes) => bytes,
        Err(e) => {
            eprintln!("omni-replay: cannot read {path}: {e}");
            return ExitCode::from(2);
        }
    };
    match replay_bytes(&bytes) {
        Ok(report) => {
            println!(
                "ok: {path}: {} steps, {} actions matched",
                report.steps, report.actions
            );
            ExitCode::SUCCESS
        }
        Err(e) => {
            eprintln!("FAIL: {path}: {e}");
            ExitCode::from(1)
        }
    }
}
