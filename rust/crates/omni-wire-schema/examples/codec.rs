// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::io::{Read, Write};

fn main() {
    let mut buf = Vec::new();
    let res = std::io::stdin()
        .read_to_end(&mut buf)
        .map_err(|e| e.to_string())
        .and_then(|_| omni_wire_schema::legacy_json::decode(&buf).map_err(|e| e.to_string()))
        .and_then(|l| omni_wire_schema::legacy_json::encode(&l).map_err(|e| e.to_string()))
        .and_then(|out| std::io::stdout().write_all(&out).map_err(|e| e.to_string()));
    if let Err(e) = res {
        eprintln!("codec: {e}");
        std::process::exit(1);
    }
}
