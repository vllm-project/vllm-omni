// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::fs::{self, File};
use std::io::{self, ErrorKind, Write};
use std::os::fd::AsRawFd;
use std::os::unix::fs::{MetadataExt, OpenOptionsExt};
use std::path::{Path, PathBuf};

use rustix::fs::{AtFlags, CWD, OFlags, linkat};

const ROOT: &str = "/dev/shm";
const FLAGS: OFlags = OFlags::NOFOLLOW
    .union(OFlags::CLOEXEC)
    .union(OFlags::NONBLOCK);

fn uid() -> u32 {
    rustix::process::getuid().as_raw()
}

fn open_segment(path: &Path, write: bool) -> io::Result<(File, usize)> {
    let file = File::options()
        .read(!write)
        .write(write)
        .custom_flags(FLAGS.bits() as i32)
        .open(path)?;
    let info = file.metadata()?;
    if info.nlink() == 0 {
        return Err(ErrorKind::NotFound.into());
    }
    if !info.is_file() || info.uid() != uid() || info.nlink() != 1 || info.mode() & 0o077 != 0 {
        return Err(ErrorKind::PermissionDenied.into());
    }
    if info.len() > isize::MAX as u64 {
        return Err(ErrorKind::InvalidData.into());
    }
    Ok((file, info.len() as usize))
}

fn locked_path(name: &str) -> io::Result<PathBuf> {
    if matches!(name, "" | "." | "..") || name.contains(['/', '\0']) {
        return Err(ErrorKind::InvalidInput.into());
    }
    Ok(Path::new(ROOT).join(name))
}

pub(super) fn locked_write(name: &str, bytes: &[u8]) -> io::Result<()> {
    let (mut file, length) = open_segment(&locked_path(name)?, true)?;
    if bytes.is_empty() || length != bytes.len() {
        return Err(ErrorKind::InvalidInput.into());
    }
    file.write_all(bytes)
}

pub(super) fn locked_read(name: &str) -> io::Result<(File, usize)> {
    open_segment(&locked_path(name)?, false)
}

fn hex(value: &str, length: usize) -> bool {
    value.len() == length
        && value
            .bytes()
            .all(|b| matches!(b, b'0'..=b'9' | b'a'..=b'f'))
}

fn open_scope(directory: &str, name: &str) -> io::Result<File> {
    let prefix = format!("{ROOT}/omni_shm_visible_{}_", uid());
    let digest = directory
        .strip_prefix(&prefix)
        .and_then(|s| s.strip_suffix("_locked_chunks"));
    if !digest.is_some_and(|s| hex(s, 24)) || !hex(name, 64) {
        return Err(ErrorKind::InvalidInput.into());
    }
    let dir = File::options()
        .read(true)
        .custom_flags((FLAGS | OFlags::DIRECTORY).bits() as i32)
        .open(directory)?;
    let info = dir.metadata()?;
    if info.uid() != uid() || info.mode() & 0o077 != 0 {
        return Err(ErrorKind::PermissionDenied.into());
    }
    Ok(dir)
}

pub(super) fn publish_atomic(directory: &str, name: &str, bytes: &[u8]) -> io::Result<()> {
    let dir = open_scope(directory, name)?;
    let mut file = File::options()
        .write(true)
        .mode(0o600)
        .custom_flags((OFlags::TMPFILE | OFlags::CLOEXEC).bits() as i32)
        .open(ROOT)?;
    file.write_all(bytes)?;
    let src = format!("/proc/self/fd/{}", file.as_raw_fd());
    linkat(CWD, src, &dir, name, AtFlags::SYMLINK_FOLLOW)?;
    Ok(())
}

pub(super) fn claim_atomic(directory: &str, name: &str) -> io::Result<(File, usize)> {
    let dir = open_scope(directory, name)?;
    let path = PathBuf::from(format!("/proc/self/fd/{}/{name}", dir.as_raw_fd()));
    let segment = open_segment(&path, false)?;
    fs::remove_file(path)?;
    Ok(segment)
}

#[cfg(test)]
mod tests {
    use std::io::Read;
    use std::os::unix::fs::DirBuilderExt;
    use std::time::{SystemTime, UNIX_EPOCH};

    use super::*;

    #[test]
    fn rejects_non_leaf_names_and_unscoped_directories() {
        for name in ["", ".", "..", "a/b", "/absolute", "a\0b"] {
            assert_eq!(
                locked_path(name).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        let root = format!(
            "{ROOT}/omni_shm_visible_{}_{}_locked_chunks",
            uid(),
            "0".repeat(24)
        );
        for name in ["0".repeat(63), "A".repeat(64), "../".repeat(22)] {
            assert_eq!(
                open_scope(&root, &name).unwrap_err().kind(),
                ErrorKind::InvalidInput
            );
        }
        assert_eq!(
            open_scope(ROOT, &"0".repeat(64)).unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
    }

    #[test]
    fn locked_io_requires_an_existing_segment_of_the_right_size() -> io::Result<()> {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let name = format!("omni-locked-test-{id}");
        let path = locked_path(&name)?;
        assert_eq!(
            locked_write(&name, b"abc").unwrap_err().kind(),
            ErrorKind::NotFound
        );
        let owner = File::options()
            .write(true)
            .create_new(true)
            .mode(0o600)
            .open(&path)?;
        owner.set_len(3)?;
        locked_write(&name, b"abc")?;
        assert_eq!(
            locked_write(&name, b"ab").unwrap_err().kind(),
            ErrorKind::InvalidInput
        );
        let (mut reader, len) = locked_read(&name)?;
        fs::remove_file(path)?;
        let mut bytes = vec![0; len];
        reader.read_exact(&mut bytes)?;
        assert_eq!(bytes, b"abc");
        Ok(())
    }

    fn new_scope() -> io::Result<(String, File)> {
        let id = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .unwrap()
            .as_nanos();
        let dir = format!("{ROOT}/omni_shm_visible_{}_{id:024x}_locked_chunks", uid());
        fs::DirBuilder::new().mode(0o700).create(&dir)?;
        let lease = File::open(&dir)?;
        lease.lock_shared()?;
        Ok((dir, lease))
    }

    #[test]
    fn atomic_claim_keeps_its_own_file_until_read() -> io::Result<()> {
        let (dir, _lease) = new_scope()?;
        let key = "a".repeat(64);
        publish_atomic(&dir, &key, b"first")?;
        let duplicate = publish_atomic(&dir, &key, b"second").unwrap_err();
        assert_eq!(duplicate.kind(), ErrorKind::AlreadyExists);
        let (mut first, len) = claim_atomic(&dir, &key)?;
        assert_eq!(
            claim_atomic(&dir, &key).unwrap_err().kind(),
            ErrorKind::NotFound
        );
        publish_atomic(&dir, &key, b"second")?;
        let (mut second, len2) = claim_atomic(&dir, &key)?;
        fs::remove_dir(dir)?;
        let mut a = vec![0; len];
        let mut b = vec![0; len2];
        first.read_exact(&mut a)?;
        second.read_exact(&mut b)?;
        assert_eq!(a, b"first");
        assert_eq!(b, b"second");
        Ok(())
    }

    #[test]
    fn short_read_after_unlink_raises_claimed_error() -> io::Result<()> {
        use super::super::{ClaimedError, read_claimed};
        use pyo3::Python;

        let (dir, _lease) = new_scope()?;
        let key = "b".repeat(64);
        publish_atomic(&dir, &key, b"ab")?;
        let writer = File::options()
            .write(true)
            .open(Path::new(&dir).join(&key))?;
        let claimed = claim_atomic(&dir, &key)?;
        fs::remove_dir(dir)?;
        writer.set_len(1)?;
        Python::initialize();
        Python::attach(|py| {
            let err = read_claimed(py, claimed).unwrap_err();
            assert!(err.is_instance_of::<ClaimedError>(py));
            assert!(err.cause(py).is_some());
        });
        Ok(())
    }
}
