use std::collections::VecDeque;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};

use dashmap::DashMap;
use tokio::sync::broadcast;

use crate::admin::types::RequestEvent;

const BROADCAST_CAPACITY: usize = 256;

/// Parse the event's RFC3339 timestamp once at record time for terminal events
/// counted by `recent_rollup()`. Non-terminal or unparseable events get
/// `i64::MIN` so rollup window comparisons skip them with a single int check.
fn event_timestamp_ms(event: &RequestEvent) -> i64 {
    match event {
        RequestEvent::Completed { ts, .. } | RequestEvent::Failed { ts, .. } => {
            chrono::DateTime::parse_from_rfc3339(ts)
                .map(|dt| dt.timestamp_millis())
                .unwrap_or(i64::MIN)
        }
        _ => i64::MIN,
    }
}

pub struct RequestTracker {
    history: Mutex<VecDeque<(i64, RequestEvent)>>,
    capacity: usize,
    tx: broadcast::Sender<RequestEvent>,
    in_flight: DashMap<String, Arc<AtomicUsize>>,
}

impl RequestTracker {
    pub fn new(capacity: usize) -> Self {
        let (tx, _) = broadcast::channel(BROADCAST_CAPACITY);
        Self {
            history: Mutex::new(VecDeque::with_capacity(capacity)),
            capacity,
            tx,
            in_flight: DashMap::new(),
        }
    }

    /// Push an event. Fan out to broadcast subscribers (send errors ignored —
    /// a dropped subscriber just means no one is currently listening), then
    /// append to the ring buffer, evicting the oldest entry if at capacity.
    pub async fn record(&self, event: RequestEvent) {
        if self.tx.receiver_count() > 0 {
            let _ = self.tx.send(event.clone());
        }
        if self.capacity == 0 {
            return;
        }
        let ts_ms = event_timestamp_ms(&event);
        let mut guard = self.history.lock().unwrap_or_else(|e| e.into_inner());
        if guard.len() == self.capacity {
            guard.pop_front();
        }
        guard.push_back((ts_ms, event));
    }

    /// Return the `n` most recent events in chronological order (oldest first).
    pub async fn tail(&self, n: usize) -> Vec<RequestEvent> {
        let guard = self.history.lock().unwrap_or_else(|e| e.into_inner());
        let skip = guard.len().saturating_sub(n);
        guard.iter().skip(skip).map(|(_, ev)| ev.clone()).collect()
    }

    /// Return every event currently in the ring buffer, oldest first.
    pub async fn snapshot_all(&self) -> Vec<RequestEvent> {
        let guard = self.history.lock().unwrap_or_else(|e| e.into_inner());
        guard.iter().map(|(_, ev)| ev.clone()).collect()
    }

    /// Subscribe to live events. Each subscriber gets its own receiver;
    /// slow consumers lag and receive RecvError::Lagged(n) on the next recv.
    pub fn subscribe(&self) -> broadcast::Receiver<RequestEvent> {
        self.tx.subscribe()
    }

    fn counter(&self, model_id: &str) -> Arc<AtomicUsize> {
        if let Some(c) = self.in_flight.get(model_id) {
            return c.value().clone();
        }
        self.in_flight
            .entry(model_id.to_string())
            .or_insert_with(|| Arc::new(AtomicUsize::new(0)))
            .clone()
    }

    pub fn in_flight_inc(&self, model_id: &str) {
        self.counter(model_id).fetch_add(1, Ordering::Relaxed);
    }

    pub fn in_flight_dec(&self, model_id: &str) {
        self.counter(model_id).fetch_sub(1, Ordering::Relaxed);
    }

    pub fn in_flight(&self, model_id: &str) -> u64 {
        self.in_flight
            .get(model_id)
            .map(|c| c.load(Ordering::Relaxed) as u64)
            .unwrap_or(0)
    }

    pub fn in_flight_total(&self) -> u64 {
        self.in_flight
            .iter()
            .map(|e| e.value().load(Ordering::Relaxed) as u64)
            .sum()
    }

    pub async fn recent_rollup(&self) -> crate::admin::types::RecentRollup {
        let cutoff_ms = (chrono::Utc::now() - chrono::Duration::seconds(60)).timestamp_millis();
        let mut req_count = 0u64;
        let mut err_count = 0u64;
        let mut ttfts: Vec<u64> = Vec::new();
        {
            let guard = self.history.lock().unwrap_or_else(|e| e.into_inner());
            for (ts_ms, ev) in guard.iter() {
                if *ts_ms < cutoff_ms {
                    continue;
                }
                match ev {
                    RequestEvent::Completed { ttft_ms, .. } => {
                        req_count += 1;
                        if let Some(t) = ttft_ms {
                            ttfts.push(*t);
                        }
                    }
                    RequestEvent::Failed { .. } => {
                        req_count += 1;
                        err_count += 1;
                    }
                    _ => {}
                }
            }
        }
        ttfts.sort_unstable();
        let percentile = |pct: f64| -> Option<u64> {
            if ttfts.is_empty() {
                None
            } else {
                let idx = ((ttfts.len() as f64 - 1.0) * pct).round() as usize;
                Some(ttfts[idx])
            }
        };
        crate::admin::types::RecentRollup {
            requests_last_60s: req_count,
            errors_last_60s: err_count,
            ttft_p50_ms: percentile(0.50),
            ttft_p95_ms: percentile(0.95),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::admin::types::RequestEvent;

    fn started(id: &str) -> RequestEvent {
        RequestEvent::Started {
            id: id.into(),
            ts: "2026-04-18T00:00:00Z".into(),
            route: None,
            backend: "m".into(),
        }
    }

    #[tokio::test]
    async fn tail_returns_most_recent_events() {
        let t = RequestTracker::new(100);
        t.record(started("a")).await;
        t.record(started("b")).await;
        t.record(started("c")).await;
        let out = t.tail(2).await;
        assert_eq!(out.len(), 2);
        match &out[0] {
            RequestEvent::Started { id, .. } => assert_eq!(id, "b"),
            _ => panic!(),
        }
        match &out[1] {
            RequestEvent::Started { id, .. } => assert_eq!(id, "c"),
            _ => panic!(),
        }
    }

    #[tokio::test]
    async fn ring_buffer_evicts_oldest_at_capacity() {
        let t = RequestTracker::new(2);
        t.record(started("a")).await;
        t.record(started("b")).await;
        t.record(started("c")).await;
        let out = t.tail(10).await;
        assert_eq!(out.len(), 2);
        match &out[0] {
            RequestEvent::Started { id, .. } => assert_eq!(id, "b"),
            _ => panic!(),
        }
        match &out[1] {
            RequestEvent::Started { id, .. } => assert_eq!(id, "c"),
            _ => panic!(),
        }
    }

    #[tokio::test]
    async fn broadcast_delivers_events_to_subscribers() {
        let t = RequestTracker::new(10);
        let mut rx = t.subscribe();
        t.record(started("x")).await;
        let got = tokio::time::timeout(std::time::Duration::from_millis(100), rx.recv())
            .await
            .expect("timed out")
            .expect("recv");
        match got {
            RequestEvent::Started { id, .. } => assert_eq!(id, "x"),
            _ => panic!(),
        }
    }

    #[test]
    fn in_flight_increments_and_decrements() {
        let t = RequestTracker::new(10);
        t.in_flight_inc("m");
        t.in_flight_inc("m");
        assert_eq!(t.in_flight("m"), 2);
        t.in_flight_dec("m");
        assert_eq!(t.in_flight("m"), 1);
        assert_eq!(t.in_flight_total(), 1);
    }

    #[test]
    fn in_flight_unknown_model_returns_zero() {
        let t = RequestTracker::new(10);
        assert_eq!(t.in_flight("never-seen"), 0);
    }

    #[tokio::test]
    async fn snapshot_all_returns_full_history() {
        let t = RequestTracker::new(5);
        t.record(started("a")).await;
        t.record(started("b")).await;
        let snap = t.snapshot_all().await;
        assert_eq!(snap.len(), 2);
    }

    #[tokio::test]
    async fn recent_rollup_counts_only_terminal_events_in_window() {
        let t = RequestTracker::new(10);
        // Recent Completed — counts
        t.record(crate::admin::types::RequestEvent::Completed {
            id: "a".into(),
            ts: chrono::Utc::now().to_rfc3339(),
            route: None,
            matched_rule: None,
            backend: "m".into(),
            fallback_count: 0,
            status: "ok".into(),
            ttft_ms: Some(100),
            duration_ms: 200,
            prompt_tokens: 0,
            completion_tokens: 0,
        })
        .await;
        // Recent Failed — counts as both request and error
        t.record(crate::admin::types::RequestEvent::Failed {
            id: "b".into(),
            ts: chrono::Utc::now().to_rfc3339(),
            backend: "m".into(),
            reason: "x".into(),
            duration_ms: 50,
        })
        .await;
        // Started — does NOT count toward requests_last_60s (only terminal events count)
        t.record(crate::admin::types::RequestEvent::Started {
            id: "c".into(),
            ts: chrono::Utc::now().to_rfc3339(),
            route: None,
            backend: "m".into(),
        })
        .await;
        let r = t.recent_rollup().await;
        assert_eq!(r.requests_last_60s, 2);
        assert_eq!(r.errors_last_60s, 1);
        assert_eq!(r.ttft_p50_ms, Some(100));
    }

    #[tokio::test]
    async fn recent_rollup_excludes_stale_invalid_and_canceled_events() {
        let t = RequestTracker::new(20);
        let stale_ts = (chrono::Utc::now() - chrono::Duration::seconds(120)).to_rfc3339();
        let fresh_ts = chrono::Utc::now().to_rfc3339();

        // Stale Completed (>60s) — must NOT count or skew ttft percentiles.
        t.record(RequestEvent::Completed {
            id: "old".into(),
            ts: stale_ts.clone(),
            route: None,
            matched_rule: None,
            backend: "m".into(),
            fallback_count: 0,
            status: "ok".into(),
            ttft_ms: Some(9999),
            duration_ms: 10_000,
            prompt_tokens: 0,
            completion_tokens: 0,
        })
        .await;
        // Stale Failed (>60s) — must NOT count.
        t.record(RequestEvent::Failed {
            id: "old_err".into(),
            ts: stale_ts,
            backend: "m".into(),
            reason: "timeout".into(),
            duration_ms: 1000,
        })
        .await;
        // Unparseable timestamp — must NOT count or skew ttft percentiles.
        t.record(RequestEvent::Completed {
            id: "bad_ts".into(),
            ts: "not-a-timestamp".into(),
            route: None,
            matched_rule: None,
            backend: "m".into(),
            fallback_count: 0,
            status: "ok".into(),
            ttft_ms: Some(8888),
            duration_ms: 10,
            prompt_tokens: 0,
            completion_tokens: 0,
        })
        .await;
        // Canceled within window — non-terminal for rollup.
        t.record(RequestEvent::Canceled {
            id: "cancel".into(),
            ts: fresh_ts.clone(),
            backend: "m".into(),
            duration_ms: 20,
        })
        .await;
        // Fresh Completed events with known TTFTs.
        for (id, ttft) in [("c1", 10u64), ("c2", 20), ("c3", 30), ("c4", 40)] {
            t.record(RequestEvent::Completed {
                id: id.into(),
                ts: fresh_ts.clone(),
                route: None,
                matched_rule: None,
                backend: "m".into(),
                fallback_count: 0,
                status: "ok".into(),
                ttft_ms: Some(ttft),
                duration_ms: 100,
                prompt_tokens: 0,
                completion_tokens: 0,
            })
            .await;
        }
        // Fresh Completed without ttft_ms — counts toward requests only.
        t.record(RequestEvent::Completed {
            id: "c5".into(),
            ts: fresh_ts,
            route: None,
            matched_rule: None,
            backend: "m".into(),
            fallback_count: 0,
            status: "ok".into(),
            ttft_ms: None,
            duration_ms: 50,
            prompt_tokens: 0,
            completion_tokens: 0,
        })
        .await;

        let r = t.recent_rollup().await;
        assert_eq!(r.requests_last_60s, 5);
        assert_eq!(r.errors_last_60s, 0);
        // ttfts = [10, 20, 30, 40]: p50 idx = round(3 * 0.5) = 2 -> 30, p95 idx = round(3 * 0.95) = 3 -> 40.
        assert_eq!(r.ttft_p50_ms, Some(30));
        assert_eq!(r.ttft_p95_ms, Some(40));
    }

    #[tokio::test]
    async fn zero_capacity_tracker_does_not_store_or_panic() {
        let t = RequestTracker::new(0);
        let mut rx = t.subscribe();
        t.record(started("z")).await;
        assert!(t.snapshot_all().await.is_empty());
        assert!(t.tail(5).await.is_empty());
        let got = rx.try_recv().expect("broadcast should still deliver");
        assert!(matches!(got, RequestEvent::Started { id, .. } if id == "z"));
    }
}
