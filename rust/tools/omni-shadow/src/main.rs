// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

#![forbid(unsafe_code)]

mod session;

use std::io::{self, BufRead, Read, Write};
use std::process::ExitCode;

use session::{Reject, Session, MAX_LINE};

const USAGE: &str = "usage: omni-shadow < requests.jsonl";

fn main() -> ExitCode {
    let args: Vec<String> = std::env::args().skip(1).collect();
    match args.as_slice() {
        [] => {}
        [flag] if flag == "-h" || flag == "--help" => {
            println!("{USAGE}");
            return ExitCode::SUCCESS;
        }
        _ => {
            eprintln!("{USAGE}");
            return ExitCode::from(2);
        }
    }
    match run(io::stdin().lock(), io::stdout().lock(), Session::default()) {
        Ok(()) => ExitCode::SUCCESS,
        Err(reject) => {
            eprintln!("omni-shadow: {reject}");
            ExitCode::from(if reject == Reject::Io { 1 } else { 2 })
        }
    }
}

fn run<R: BufRead, W: Write>(
    mut input: R,
    mut output: W,
    mut session: Session,
) -> Result<(), Reject> {
    let mut line = Vec::new();
    while read_line(&mut input, &mut line)? {
        let actions = session.handle(&line)?;
        let mut reply = serde_json::to_vec(&actions).map_err(|_| Reject::Io)?;
        reply.push(b'\n');
        output.write_all(&reply).map_err(|_| Reject::Io)?;
        output.flush().map_err(|_| Reject::Io)?;
    }
    Ok(())
}

fn read_line<R: BufRead>(input: &mut R, buf: &mut Vec<u8>) -> Result<bool, Reject> {
    buf.clear();
    let limit = MAX_LINE as u64 + 1;
    if Read::take(&mut *input, limit)
        .read_until(b'\n', buf)
        .map_err(|_| Reject::Io)?
        == 0
    {
        return Ok(false);
    }
    if buf.pop() != Some(b'\n') {
        return Err(if buf.len() >= MAX_LINE {
            Reject::LineTooLong
        } else {
            Reject::UnterminatedLine
        });
    }
    Ok(true)
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde_json::{json, Value};

    const FRAME: &str = "{\"replicas\": [{\"input_addr\": \"tcp://s0-a:7000\", \"output_addr\": \"tcp://s0-a:7001\", \"stage_id\": 0, \"status\": \"up\", \"queue_length\": 0, \"last_heartbeat\": 1.5, \"registered_at\": 1.0}], \"timestamp\": 2.0}";

    fn start(id: &str) -> String {
        json!({
            "kind": "Step",
            "frame": FRAME,
            "attached": [{ "stage_id": 0, "input_addr": "tcp://s0-a:7000", "replica_id": 3 }],
            "event": { "kind": "start", "id": id },
        })
        .to_string()
    }

    fn serve(input: &[u8]) -> (Result<(), Reject>, Vec<Value>) {
        let mut out = Vec::new();
        let result = run(input, &mut out, Session::default());
        let text = String::from_utf8(out).unwrap();
        assert!(text.is_empty() || text.ends_with('\n'));
        let lines = text
            .lines()
            .map(|l| serde_json::from_str(l).unwrap())
            .collect();
        (result, lines)
    }

    #[test]
    fn one_reply_per_request() {
        let input = format!(
            "{{\"kind\":\"Reset\",\"cursors\":[0,0]}}\n{}\n{}\n",
            start("r0"),
            start("r1")
        );
        let (result, lines) = serve(input.as_bytes());
        assert_eq!(result, Ok(()));
        assert_eq!(lines.len(), 3);
        assert_eq!(lines[0], json!([]));
        assert_eq!(
            lines[2],
            json!([
                { "kind": "route", "id": "r1", "stage": 0,
                  "candidates": ["tcp://s0-a:7000"], "selected": "tcp://s0-a:7000" },
                { "kind": "submit", "id": "r1", "stage": 0, "replica_id": 3 },
            ])
        );
    }

    #[test]
    fn empty_input_is_clean() {
        assert_eq!(serve(b""), (Ok(()), vec![]));
    }

    #[test]
    fn stops_at_first_rejection_without_partial_reply() {
        let input = format!(
            "{{\"kind\":\"Reset\",\"cursors\":[0,0]}}\n{}\n{{\"kind\":\"Step\",\"secret-user-text\":1}}\n{}\n",
            start("r0"),
            start("r1")
        );
        let (result, lines) = serve(input.as_bytes());
        assert_eq!(result, Err(Reject::Malformed));
        assert_eq!(lines.len(), 2);
        assert!(!format!("{}", Reject::Malformed).contains("secret"));
    }

    #[test]
    fn rejects_unterminated_and_oversized_lines() {
        let reset = "{\"kind\":\"Reset\",\"cursors\":[0,0]}";
        assert_eq!(
            serve(reset.as_bytes()),
            (Err(Reject::UnterminatedLine), vec![])
        );

        let mut long = format!("{reset}\n").into_bytes();
        long.extend(std::iter::repeat_n(b' ', MAX_LINE + 1));
        long.push(b'\n');
        let (result, lines) = serve(&long);
        assert_eq!(result, Err(Reject::LineTooLong));
        assert_eq!(lines, vec![json!([])]);

        let mut exact = format!("{reset}\n").into_bytes();
        let step = start("r0");
        exact.extend(step.as_bytes());
        exact.extend(std::iter::repeat_n(b' ', MAX_LINE - step.len()));
        exact.push(b'\n');
        let (result, lines) = serve(&exact);
        assert_eq!(result, Ok(()));
        assert_eq!(lines.len(), 2);
    }

    #[test]
    fn crlf_and_blank_lines() {
        let crlf = "{\"kind\":\"Reset\",\"cursors\":[0,0]}\r\n";
        assert_eq!(serve(crlf.as_bytes()), (Ok(()), vec![json!([])]));
        assert_eq!(serve(b"\n"), (Err(Reject::Malformed), vec![]));
    }

    #[test]
    fn write_failure_is_io() {
        struct Closed;
        impl Write for Closed {
            fn write(&mut self, _: &[u8]) -> io::Result<usize> {
                Err(io::ErrorKind::BrokenPipe.into())
            }
            fn flush(&mut self) -> io::Result<()> {
                Ok(())
            }
        }
        let input = b"{\"kind\":\"Reset\",\"cursors\":[0,0]}\n";
        assert_eq!(run(&input[..], Closed, Session::default()), Err(Reject::Io));
    }
}
