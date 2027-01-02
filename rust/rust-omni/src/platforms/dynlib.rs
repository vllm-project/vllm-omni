// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::ffi::{CStr, c_int, c_void};
use std::ptr::NonNull;

use super::{DeviceError, DeviceResult};

fn dlerr() -> String {
    let e = unsafe { libc::dlerror() };
    if e.is_null() {
        "null address".into()
    } else {
        unsafe { CStr::from_ptr(e) }.to_string_lossy().into_owned()
    }
}

fn join(names: &[&CStr]) -> String {
    names
        .iter()
        .map(|c| c.to_string_lossy())
        .collect::<Vec<_>>()
        .join(", ")
}

pub(crate) struct Library {
    name: &'static CStr,
    handle: NonNull<c_void>,
}

// SAFETY: Linux glibc dlopen/dlsym/dlclose are thread-safe; handle is immutable after open.
unsafe impl Send for Library {}
unsafe impl Sync for Library {}

impl Library {
    pub(crate) fn open(candidates: &'static [&'static CStr]) -> DeviceResult<Self> {
        let dl = |n: &'static CStr, f| NonNull::new(unsafe { libc::dlopen(n.as_ptr(), f) });
        let close = |h: NonNull<c_void>| unsafe {
            libc::dlclose(h.as_ptr());
        };
        let (name, handle) = open_with(candidates, dl, close, dlerr)?;
        Ok(Self { name, handle })
    }

    pub(crate) fn symbol(&self, symbol: &'static CStr) -> DeviceResult<*mut c_void> {
        let ptr = unsafe {
            libc::dlerror();
            libc::dlsym(self.handle.as_ptr(), symbol.as_ptr())
        };
        if ptr.is_null() {
            return Err(DeviceError::Library {
                lib: self.name.to_string_lossy().into_owned(),
                symbol: Some(symbol.to_string_lossy().into_owned()),
                detail: dlerr(),
            });
        }
        Ok(ptr)
    }

    pub(crate) unsafe fn load_fn<T: Copy>(&self, symbol: &'static CStr) -> DeviceResult<T> {
        debug_assert_eq!(size_of::<T>(), size_of::<*mut c_void>());
        let ptr = self.symbol(symbol)?;
        Ok(unsafe { std::mem::transmute_copy::<*mut c_void, T>(&ptr) })
    }
}

impl Drop for Library {
    fn drop(&mut self) {
        unsafe {
            libc::dlclose(self.handle.as_ptr());
        }
    }
}

fn open_with(
    candidates: &'static [&'static CStr],
    mut dlopen: impl FnMut(&'static CStr, c_int) -> Option<NonNull<c_void>>,
    mut dlclose: impl FnMut(NonNull<c_void>),
    mut dlerror: impl FnMut() -> String,
) -> DeviceResult<(&'static CStr, NonNull<c_void>)> {
    let base = libc::RTLD_NOW | libc::RTLD_LOCAL;
    let mut loaded: Vec<(&'static CStr, NonNull<c_void>)> = Vec::new();
    for &name in candidates {
        if let Some(h) = dlopen(name, base | libc::RTLD_NOLOAD) {
            if loaded.iter().any(|&(_, prev)| prev == h) {
                dlclose(h);
            } else {
                loaded.push((name, h));
            }
        }
    }
    if loaded.len() == 1 {
        return Ok(loaded[0]);
    }
    if loaded.len() > 1 {
        let names: Vec<_> = loaded.iter().map(|(n, _)| *n).collect();
        loaded.into_iter().for_each(|(_, h)| dlclose(h));
        let detail = "ambiguous preloaded library versions".to_owned();
        return Err(DeviceError::Library {
            lib: join(&names),
            symbol: None,
            detail,
        });
    }
    for &name in candidates {
        if let Some(h) = dlopen(name, base) {
            return Ok((name, h));
        }
    }
    Err(DeviceError::Library {
        lib: join(candidates),
        symbol: None,
        detail: dlerror(),
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::cell::Cell;

    #[test]
    fn noload_dedup_ambiguity_and_missing_diagnostics() {
        const CS: &[&CStr] = &[c"libfoo.so.12", c"libfoo.so.11", c"libfoo.so"];
        let h12 = NonNull::new(0x1000 as *mut c_void).unwrap();
        let h11 = NonNull::new(0x2000 as *mut c_void).unwrap();
        let closes = Cell::new(0usize);
        let inc = |_| closes.set(closes.get() + 1);
        let f1 = |n, f| (f & libc::RTLD_NOLOAD != 0 && n != c"libfoo.so.11").then_some(h12);
        assert_eq!(
            open_with(CS, f1, inc, || "e".into()).unwrap(),
            (c"libfoo.so.12", h12)
        );
        assert_eq!(closes.get(), 1);
        closes.set(0);
        let f2 = |n: &CStr, _| {
            (n == c"libfoo.so.12")
                .then_some(h12)
                .or((n == c"libfoo.so.11").then_some(h11))
        };
        let err = open_with(CS, f2, inc, || "e".into()).unwrap_err();
        assert!(closes.get() == 2 && err.to_string().contains("ambiguous"));
        let f3 = |n, f| (f & libc::RTLD_NOLOAD == 0 && n == c"libfoo.so.11").then_some(h11);
        assert_eq!(
            open_with(CS, f3, |_| panic!("close"), || "e".into()).unwrap(),
            (c"libfoo.so.11", h11)
        );
        assert!(Library::open(&[c"libomni_missing_999.so"]).is_err());
        let libc = Library::open(&[c"libc.so.6", c"libc.so"]).unwrap();
        assert!(matches!(
            libc.symbol(c"omni_missing_999"),
            Err(DeviceError::Library {
                symbol: Some(_),
                ..
            })
        ));
    }
}
