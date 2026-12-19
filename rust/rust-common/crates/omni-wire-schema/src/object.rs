// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use serde::de::{self, value::MapAccessDeserializer, Deserializer};
use std::{fmt, marker::PhantomData};

pub(crate) trait Derived<'de>: Sized {
    fn derived<D: Deserializer<'de>>(d: D) -> Result<Self, D::Error>;
}

pub(crate) fn object<'de, D: Deserializer<'de>, T: Derived<'de>>(d: D) -> Result<T, D::Error> {
    struct V<T>(PhantomData<T>);
    impl<'de, T: Derived<'de>> de::Visitor<'de> for V<T> {
        type Value = T;
        fn expecting(&self, f: &mut fmt::Formatter) -> fmt::Result {
            f.write_str("a JSON object")
        }
        fn visit_map<A: de::MapAccess<'de>>(self, m: A) -> Result<T, A::Error> {
            T::derived(MapAccessDeserializer::new(m))
        }
    }
    d.deserialize_map(V(PhantomData))
}

macro_rules! object_only {
    ($($t:ty),+) => {$(
        impl<'de> $crate::object::Derived<'de> for $t {
            fn derived<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                <$t>::deserialize(d)
            }
        }
        impl<'de> serde::Deserialize<'de> for $t {
            fn deserialize<D: serde::Deserializer<'de>>(d: D) -> Result<Self, D::Error> {
                $crate::object::object(d)
            }
        }
        impl serde::Serialize for $t {
            fn serialize<S: serde::Serializer>(&self, s: S) -> Result<S::Ok, S::Error> {
                <$t>::serialize(self, s)
            }
        }
    )+};
}
pub(crate) use object_only;
