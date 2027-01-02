# Rust development

The [Rust roadmap](https://github.com/vllm-project/vllm-omni/issues/13355)
uses one Cargo workspace. Put new modules in the member that owns the code.

| Member | Where to add code |
| --- | --- |
| `rust-frontend` | CLI and API entrypoints for the `vllm-omni-rs` binary |
| `rust-omni` | Shared Rust code, including orchestration, engines and connectors |
| `rust-native` | Optional Python interoperability through PyO3 |

The binary currently supports `--help` and `--version` for build verification.
Continue to use the existing Python CLI for serving.

## Build and test

Install [rustup](https://rustup.rs/) and a system C linker. On Linux, install
the distribution's C build tools. On macOS, install the Xcode Command Line
Tools. Run Cargo from `rust/` so rustup selects the toolchain, rustfmt and
Clippy pinned in `rust-toolchain.toml`.

```bash
cd rust
cargo build --workspace --locked
cargo run --locked -p rust-frontend -- --version
cargo test --workspace --locked
cargo fmt --all -- --check
cargo clippy --workspace --all-targets --locked -- -D warnings
```

The default build requires no Python, vLLM installation or GPU. The
`--version` command prints the Rust workspace version. To test one member,
run `cargo test --locked -p rust-omni`.

## Verify Python embedding

To exercise the optional `python-hooks` feature, use a CPython installation
with its development package and shared library available to the linker and
runtime loader. From `rust/`, run the following commands.

```bash
export PYO3_PYTHON="$(command -v python3)"
cargo run --locked -p rust-frontend --features python-hooks -- --version
cargo test --locked -p rust-frontend --features python-hooks
```

The second output line reports the embedded Python version, for example
`Python 3.12`. This checks that the binary can initialize the interpreter
without loading any models.

## Continuous integration

The [Rust workflow](../.github/workflows/rust.yml) runs on changes to
`rust/` or the workflow itself. Native Linux x86_64 and ARM64 runners each
build and test the workspace twice, first with default features and then
with `rust-frontend/python-hooks` enabled against CPython 3.12.

## Extend the workspace

- Add shared dependency versions to `[workspace.dependencies]` in the root
  `Cargo.toml`. In each consuming member, set `workspace = true` for that dependency.
- Keep Python and device dependencies optional. Forward features from the
  consuming binary through `rust-omni` to the member that needs them.
- When dependencies change, run `cargo check --workspace` without `--locked`
  and commit the updated `rust/Cargo.lock` with the manifests.
