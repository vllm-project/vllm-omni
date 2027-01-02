// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::env;
use std::process::ExitCode;

const USAGE: &str = "Usage: vllm-omni-rs --help | --version";

fn main() -> ExitCode {
    let mut args = env::args_os().skip(1);
    let flag = args.next();
    match (flag.as_deref().and_then(|arg| arg.to_str()), args.next()) {
        (Some("--version" | "-V"), None) => {
            println!("vllm-omni-rs {}", rust_omni::VERSION);
            #[cfg(feature = "python-hooks")]
            {
                let (major, minor) = rust_omni::python_version();
                println!("Python {major}.{minor}");
            }
        }
        (Some("--help" | "-h"), None) => println!("{USAGE}"),
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::FAILURE;
        }
    }
    ExitCode::SUCCESS
}
