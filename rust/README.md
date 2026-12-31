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

## Shared memory connector

On Linux, build the optional `_omni_connector` module from `rust/` with
the Python interpreter used by the workers. Keep its target directory
separate from the embedding build.

```bash
export PYO3_PYTHON="$(command -v python3)"
cargo test --locked -p rust-omni --features connectors
(
  export CARGO_TARGET_DIR="$PWD/target/connector"
  PYO3_BUILD_EXTENSION_MODULE=1 cargo rustc --locked --release -p rust-omni \
    --lib --features connectors --crate-type cdylib
  cp "$CARGO_TARGET_DIR/release/librust_omni.so" "$CARGO_TARGET_DIR/release/_omni_connector.so"
)
export PYTHONPATH="$PWD/target/connector/release${PYTHONPATH:+:$PYTHONPATH}"
"$PYO3_PYTHON" -P -c 'import _omni_connector as m; assert m.ABI_VERSION == 3'
"$PYO3_PYTHON" -PS check_shm_interop.py
```

Make this directory available to each worker and set `shm_backend: rust`
in the `SharedMemoryConnector` extra options. Python remains the default.
Build from the workers' checkout. An explicit Rust selection requires ABI 3
and the transport and worker payload entry points. The KV manager also
requires `kv_pack` and `kv_unpack`.

The extension entry points live with the [transport](rust-omni/src/distributed/omni_connectors/)
in `rust-omni`. The Python caller copies the mutable encode
buffer once into immutable bytes. Rust borrows them on write and fills
the final Python bytes object directly on read. File I/O releases the GIL.

MRv2 workers bind the [tensor hooks](rust-native/src/connector/tensor.rs)
to their own serializer and use the [autoregressive merge](rust-native/src/connector/merge.rs).
Python and msgspec retain MessagePack framing and the other hooks.
Rust keeps the GIL when accessing mutable tensor data. Keep the source
unchanged until packing finishes because other Torch threads can still write.

For [KV transfers](rust-native/src/connector/kv.rs), Torch selects the
requested blocks on the source device. Python builds the JSON header.
Rust packs the selected bytes and validates the frame before restoring
independent CPU tensors. Custom metadata must be JSON-serializable.

Python manages locks, scope lifetime and wakeups.
In locked mode Python creates and unlinks each segment to preserve
`multiprocessing` resource tracking. Keep the producer alive through
consumption and use unique keys. Independent resource trackers cannot
coordinate removal when processes exit. Atomic mode requires Linux
`O_TMPFILE`, `/dev/shm` and `/proc/self/fd`. One reader claims the
file by unlinking it. Its open descriptor keeps the bytes alive until
the read finishes. A failed read after that claim loses the payload.
The optional Linux `rustix` dependency supplies the real UID, open flags
and `linkat` for publishing the anonymous file through `/proc/self/fd`.

## Continuous integration

The [Rust workflow](../.github/workflows/rust.yml) runs on changes to
`rust/` or the workflow itself. Native Linux x86_64 and ARM64 runners each
build and test the workspace twice, first with default features and then
with `rust-frontend/python-hooks` enabled against CPython 3.12.
Both runners import the extension in a fresh interpreter and check its
exported symbols. The [wire check](check_shm_interop.py) exchanges bytes
in both directions with a Python standard library peer in both layouts.
It checks lengths, duplicate atomic publication and a second read after
unlink. It also checks empty KV frames, placeholder layers and malformed
frames without Torch. Tensor interoperability tests require a separate
environment with Torch and vLLM.

## Extend the workspace

- Add shared dependency versions to `[workspace.dependencies]` in the root
  `Cargo.toml`. In each consuming member, set `workspace = true` for that dependency.
- Keep Python and device dependencies optional. Forward features from the
  consuming binary through `rust-omni` to the member that needs them.
- When dependencies change, run `cargo check --workspace` without `--locked`
  and commit the updated `rust/Cargo.lock` with the manifests.
