// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM-Omni project

use std::sync::Arc;
use std::time::{Duration, Instant};

use futures_util::StreamExt;
use zeromq::{Socket, SocketEvent, SocketOptions, SocketRecv, SubSocket};

use super::state::{FrameRejected, Freshness, Snapshot, SnapshotCache, DEFAULT_MAX_AGE};

#[derive(Debug, Clone)]
pub struct SubscriberConfig {
    pub max_age: Duration,
    pub connect_timeout: Duration,
}

impl Default for SubscriberConfig {
    fn default() -> Self {
        Self {
            max_age: DEFAULT_MAX_AGE,
            connect_timeout: Duration::from_secs(5),
        }
    }
}

#[derive(Debug)]
pub enum SubscriberError {
    Connect(zeromq::ZmqError),
    Subscribe(zeromq::ZmqError),
    MonitorClosed,
}

impl std::fmt::Display for SubscriberError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            SubscriberError::Connect(e) => write!(f, "connect failed: {e}"),
            SubscriberError::Subscribe(e) => write!(f, "subscribe failed: {e}"),
            SubscriberError::MonitorClosed => write!(f, "socket monitor closed"),
        }
    }
}

impl std::error::Error for SubscriberError {}

#[derive(Debug, Clone)]
pub enum ClientEvent {
    Connected,
    Disconnected,
    Snapshot(Arc<Snapshot>),
    Rejected(FrameRejected),
    TransportError(String),
}

pub struct CoordinatorSubscriber {
    socket: SubSocket,
    monitor: futures_util::stream::BoxStream<'static, SocketEvent>,
    cache: SnapshotCache,
    endpoint: String,
}

impl CoordinatorSubscriber {
    pub async fn connect(
        endpoint: &str,
        config: SubscriberConfig,
    ) -> Result<Self, SubscriberError> {
        let mut opts = SocketOptions::default();
        opts.connect_timeout(config.connect_timeout);
        let mut socket = SubSocket::with_options(opts);
        let monitor = socket.monitor().boxed();
        socket
            .connect(endpoint)
            .await
            .map_err(SubscriberError::Connect)?;
        socket
            .subscribe("")
            .await
            .map_err(SubscriberError::Subscribe)?;
        Ok(Self {
            socket,
            monitor,
            cache: SnapshotCache::new(config.max_age),
            endpoint: endpoint.to_string(),
        })
    }

    pub fn endpoint(&self) -> &str {
        &self.endpoint
    }

    pub fn cache(&self) -> &SnapshotCache {
        &self.cache
    }

    pub fn freshness(&self, now: Instant) -> Freshness<'_> {
        self.cache.freshness(now)
    }

    pub async fn next_event(&mut self) -> Result<ClientEvent, SubscriberError> {
        loop {
            tokio::select! {
                biased;
                ev = self.monitor.next() => match ev {
                    None => {
                        self.cache.on_disconnect();
                        return Err(SubscriberError::MonitorClosed);
                    }
                    Some(SocketEvent::Connected(..)) => return Ok(ClientEvent::Connected),
                    Some(SocketEvent::Disconnected(_)) => {
                        self.cache.on_disconnect();
                        return Ok(ClientEvent::Disconnected);
                    }
                    Some(_) => continue,
                },
                msg = self.socket.recv() => {
                    let now = Instant::now();
                    return Ok(match msg {
                        Ok(msg) => {
                            let frames = msg.into_vec();
                            match self.cache.on_message(&frames, now) {
                                Ok(snap) => ClientEvent::Snapshot(snap),
                                Err(rej) => ClientEvent::Rejected(rej),
                            }
                        }
                        Err(e) => {
                            self.cache.on_disconnect();
                            ClientEvent::TransportError(e.to_string())
                        }
                    });
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use zeromq::{PubSocket, SocketSend, ZmqMessage};

    const FRAME: &[u8] = br#"{"replicas": [], "timestamp": 1.0}"#;
    const STEP: Duration = Duration::from_millis(100);

    #[tokio::test(flavor = "current_thread")]
    async fn peer_loss_invalidates_cache_once() {
        let mut publisher = PubSocket::new();
        let endpoint = publisher
            .bind("tcp://127.0.0.1:0")
            .await
            .unwrap()
            .to_string();
        let mut sub = CoordinatorSubscriber::connect(&endpoint, SubscriberConfig::default())
            .await
            .unwrap();

        let deadline = Instant::now() + Duration::from_secs(10);
        loop {
            assert!(Instant::now() < deadline, "no snapshot received");
            publisher
                .send(ZmqMessage::from(FRAME.to_vec()))
                .await
                .unwrap();
            match tokio::time::timeout(STEP, sub.next_event()).await {
                Ok(Ok(ClientEvent::Snapshot(_))) => break,
                Ok(Ok(_)) | Err(_) => continue,
                Ok(Err(e)) => panic!("{e}"),
            }
        }
        assert_eq!(sub.freshness(Instant::now()).label(), "fresh");

        drop(publisher);
        let mut saw_loss = false;
        let drain_until = Instant::now() + Duration::from_secs(2);
        while Instant::now() < drain_until {
            match tokio::time::timeout(STEP, sub.next_event()).await {
                Ok(Ok(ClientEvent::Disconnected | ClientEvent::TransportError(_))) => {
                    saw_loss = true;
                }
                Ok(Ok(ev)) => panic!("unexpected event after peer loss: {ev:?}"),
                Ok(Err(e)) => panic!("{e}"),
                Err(_) if saw_loss => break,
                Err(_) => {}
            }
        }
        assert!(saw_loss, "peer loss not reported");
        let now = Instant::now();
        assert_eq!(sub.freshness(now).label(), "invalidated");
        assert!(sub.freshness(now).routable().is_none());
        assert!(sub.cache().is_invalidated());
        assert_eq!(sub.cache().invalidation_count(), 1);
    }
}
