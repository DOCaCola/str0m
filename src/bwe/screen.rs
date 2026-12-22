//! Bandwidth estimation tuned for screen content.
//!
//! A shared screen alternates between still periods, where the sender emits little more than
//! keepalives, and bursts of motion that need the whole link. An estimator that only grows with
//! the acknowledged rate, and that cuts on every rise in delay, loses its estimate during the still
//! periods and then starts each burst at a fraction of the link. This controller keeps its estimate
//! across idle periods and ignores delay noise while the sender is nearly idle. It grows without
//! sending probe packets, bounded by a multiple of the acknowledged rate that never lowers the
//! estimate. After a shallow queue overflows, a separate limit holds the target near the delivered
//! rate and rises as low-loss feedback arrives under load. A still screen gives no such feedback,
//! so after 5 s below the estimate the limit leaves room for the 2 Mbps that a still screen may
//! grow to. After a cut to less than two thirds of the estimate, the estimate climbs back to 85
//! percent of the rate delivered before the cut within seconds, as long as the sender fills it and
//! delivery keeps up on a calm path. libwebrtc sends a probe at 85 percent of the earlier estimate
//! after such a drop. Here the frames themselves carry the test, and the delivered rate keeps an
//! estimate that outgrew the path while the screen sent little from setting the goal.
//!
//! Its signals are:
//!
//! - the sent rate, in 20 ms buckets, and the acknowledged rate, by arrival at the receiver in
//!   10 ms buckets without stalls of the receiving link, both smoothed over 350 ms, plus a raw
//!   acknowledged rate over 120 ms,
//! - a trendline of the delay variation between groups of packets sent within 5 ms and received
//!   within 35 ms, which signals overuse after 85 ms of a rising trend,
//! - the queue delay, the one-way delay of the newest acknowledged packet above the minimum of two
//!   10 s windows, which follows route changes,
//! - the minimum round trip of two 5 s windows, from receiver reports and ICE,
//! - the loss over windows of at least 20 packets.

use std::collections::VecDeque;
use std::time::{Duration, Instant};

use crate::rtp_::{Bitrate, DataSize, TwccSendRecord, TwccSeq};

/// Lowest estimate in bits per second.
const MIN_BPS: f64 = 300_000.0;
/// Highest estimate before the application sets a desired bitrate.
const UNLIMITED_BPS: f64 = 10_000_000_000.0;

const SENT_BUCKET: Duration = Duration::from_millis(20);
/// Acknowledged packets count by their arrival at the receiver. A pause in feedback then leaves
/// the rate alone, and packets that arrive in a burst after a stall count at the rate they came.
const ARRIVAL_BUCKET: Duration = Duration::from_millis(10);
/// Wi-Fi pauses for up to about a beacon interval of 102 ms in normal operation, and those pauses
/// belong to the rate it delivers. A longer pause between arrivals counts only as long as the
/// sender paused between those packets. While the sender kept sending, the pause is a stall of the
/// link, as on a scan or a roam, which delivers nothing for its duration and says nothing about the
/// rate the link delivers at.
const ARRIVAL_GAP: Duration = Duration::from_millis(120);
const RATE_WINDOW: Duration = Duration::from_millis(350);
const FAST_RATE_WINDOW: Duration = Duration::from_millis(120);
/// Without samples in the window, a rate spans back to the newest sample up to this old.
const RATE_FALLBACK_AGE: Duration = Duration::from_secs(1);
const MIN_RATE_SPAN: Duration = Duration::from_millis(40);
const RATE_SAMPLES: usize = 64;

const GROUP_SEND_SPAN: Duration = Duration::from_millis(5);
const GROUP_ARRIVAL_SPAN_MS: f64 = 35.0;
const TREND_WINDOW: usize = 20;
const TREND_SMOOTHING: f64 = 0.9;
const TREND_GAIN: f64 = 4.0;
const INITIAL_THRESHOLD_MS: f64 = 12.5;
const THRESHOLD_UP_GAIN: f64 = 0.0087;
const THRESHOLD_DOWN_GAIN: f64 = 0.00018;
const MIN_THRESHOLD_MS: f64 = 6.0;
const MAX_THRESHOLD_MS: f64 = 600.0;
const MAX_THRESHOLD_STEP_MS: f64 = 100.0;
const OVERUSE_TIME_MS: f64 = 85.0;

const ONE_WAY_DELAY_WINDOW: Duration = Duration::from_secs(10);
/// One-way delays within this distance of each other count as unchanged.
const ONE_WAY_DELAY_STEP_MS: f64 = 3.0;
/// A queue signal counts while the one-way delay changed within this time.
const QUEUE_SIGNAL_AGE: Duration = Duration::from_millis(500);
/// A raised one-way delay that holds this long is a longer route, not a queue.
const ROUTE_CHANGE_HOLD: Duration = Duration::from_millis(600);

const ROUND_TRIP_WINDOW: Duration = Duration::from_secs(5);

/// A receiving link that carried nothing for this long may have put its radio to sleep. Wi-Fi
/// power save then holds the next packets at the access point until the radio wakes for a
/// beacon, every 100 to 300 ms.
const LINK_IDLE_MS: f64 = 20.0;

/// A link that wakes from sleep delivers the packets held for it at its full rate, so they
/// arrive within this time of the first. A backlog that drains for longer was a queue, as
/// behind an outage.
const WAKE_BURST_MS: f64 = 20.0;

/// A loss cut below this queue delay shows a bottleneck queue too short for the pacer's bursts.
const SHALLOW_QUEUE_MS: f64 = 100.0;
/// The smallest burst limit such loss cuts leave, two full packets.
const MIN_BURST_BYTES: f64 = 2400.0;
/// Time under load to probe from 90 to 110 percent of the delivered rate.
const SHALLOW_RECOVERY: Duration = Duration::from_secs(2);
/// After the sender left the estimate unused for this long, a delivered rate counts as at least
/// [`STILL_SCREEN_BPS`].
const DELIVERED_RATE_AGE: Duration = Duration::from_secs(5);
/// The rate up to which the estimate may grow while a still screen sends next to nothing.
const STILL_SCREEN_BPS: f64 = 2_000_000.0;

/// A longer queue delay comes from a stall of the link.
const STALL_QUEUE_MS: f64 = 200.0;
/// A cut below this fraction of the estimate before it is a deep cut.
const DEEP_CUT: f64 = 0.66;
/// After a deep cut the estimate may climb back to this fraction of the rate delivered before it.
const DEEP_CUT_RETURN: f64 = 0.85;
/// The fast climb back stays open this long after the latest deep cut.
const DEEP_CUT_WINDOW: Duration = Duration::from_secs(5);
/// Growth per second of the climb back. Feedback every 50 ms then raises it by 7 percent a step.
const DEEP_CUT_GROWTH: f64 = 4.0;

/// Span over which a queue must drain once the sender slowed down, if the sender built it.
const FOREIGN_QUEUE_WINDOW: Duration = Duration::from_secs(1);
/// A foreign queue never falls below this delay within a window.
const FOREIGN_QUEUE_MS: f64 = 25.0;
/// How long the highest delivered rate counts, at least. It outlasts a stay at the lowest
/// estimate, where the sender cannot back off any further.
const PEAK_RATE_AGE: Duration = Duration::from_secs(15);
/// The queue counts as gone after this many windows in a row that saw it nearly empty.
const FOREIGN_QUEUE_CLEAR_WINDOWS: u32 = 3;

/// Estimator state that decides how the delay target moves.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RateState {
    Increase,
    Hold,
    Decrease,
}

/// A short bottleneck queue can overflow before the delay detector reacts.
/// Probe for more room only while traffic is using the current estimate.
#[derive(Clone, Copy)]
struct ShallowQueue {
    burst_bytes: f64,
    /// Delivery measured at the loss cut while the sender used its estimate, zero when the cut
    /// gave no sample of the path's capacity.
    delivered_bps: f64,
    /// The latest time the sender used the estimate.
    loaded_at: Instant,
    clean: Duration,
}

impl ShallowQueue {
    /// Leave room for repairs. Restore ten percentage points per second
    /// while feedback confirms that the extra traffic got through.
    fn growth_limit(self) -> f64 {
        self.delivered_bps * (0.90 + 0.10 * self.clean.as_secs_f64())
    }

    /// Allow a single burst to drain on a slow link. The pacer sends at
    /// most 40 ms of data in one burst.
    fn clean_delay_ms(self, target_bps: f64) -> f64 {
        (self.burst_bytes * 8000.0 / target_bps).clamp(15.0, 40.0)
    }
}

/// A cut of the estimate to less than two thirds of it.
#[derive(Clone, Copy)]
struct DeepCut {
    at: Instant,
    /// The acknowledged rate when the cut came. It leaves out stalls of the receiving link.
    delivered_bps: f64,
}

/// Bandwidth estimator for screen content, driven by transport-wide feedback.
pub(crate) struct ScreenContentEstimator {
    min_bps: f64,
    max_bps: f64,
    /// Target from delay signals.
    delay_target: f64,
    /// Target from loss, at the maximum while loss stays low.
    loss_target: f64,
    /// The estimate, the lower of both targets, possibly lowered further to drain a queue.
    target: f64,

    sent: SentRate,
    /// Acknowledged bytes by their arrival at the receiver.
    acked_samples: RateWindow,
    /// The latest arrival of an acknowledged packet.
    newest_arrival: Option<Instant>,
    /// Acknowledged rate smoothed over 350 ms, zero until measured.
    acked_bps: f64,
    /// Raw acknowledged rate over 120 ms, zero until measured.
    fast_acked_bps: f64,
    /// The first arrival after the receiving link was last idle, when a sleeping radio woke.
    wake_arrival: Option<Instant>,
    /// The lowest queue delay of the packets held for the radio's wake-up. A link that wakes
    /// from sleep delays the packets that reached it while it slept by the time left until it
    /// woke, which builds no queue. Their queue delays count from this wait, so a queue still
    /// counts as it grows among them.
    wake_delay_ms: f64,

    groups: PacketGroups,
    trendline: Trendline,
    queue: Option<QueueDelay>,
    foreign_queue: ForeignQueue,
    round_trip: Option<RoundTrip>,

    rate_state: RateState,
    /// Set by a cut and cleared after a calm period. It slows growth and tightens its cap.
    had_overuse: bool,
    shallow_queue: Option<ShallowQueue>,
    /// The latest deep cut within the last 5 s.
    deep_cut: Option<DeepCut>,
    was_idle: bool,
    idle_exit: Option<Instant>,
    /// Growth may double per second until then, after true idle on a clean path.
    fast_ramp_until: Option<Instant>,
    last_overuse: Option<Instant>,
    last_decrease: Option<Instant>,
    last_loss_decrease: Option<Instant>,
    last_rate_update: Option<Instant>,
    /// Send time of the newest packet acknowledged in the latest feedback that had one.
    newest_acked_send: Option<Instant>,

    loss_window: LossWindow,
    loss_rate: f64,
    /// Highest sequence number in any feedback so far. Feedback repeats missing packets until they
    /// arrive, and each counts as lost only the first time.
    highest_reported: Option<TwccSeq>,
}

impl ScreenContentEstimator {
    pub fn new(initial: Bitrate, desired: Bitrate) -> Self {
        let max_bps = max_bps(desired);
        let start = initial.as_f64().clamp(MIN_BPS, max_bps);
        Self {
            min_bps: MIN_BPS,
            max_bps,
            delay_target: start,
            loss_target: max_bps,
            target: start,
            sent: SentRate::default(),
            acked_samples: RateWindow::default(),
            newest_arrival: None,
            acked_bps: 0.0,
            fast_acked_bps: 0.0,
            wake_arrival: None,
            wake_delay_ms: 0.0,
            groups: PacketGroups::default(),
            trendline: Trendline::new(),
            queue: None,
            foreign_queue: ForeignQueue::default(),
            round_trip: None,
            rate_state: RateState::Increase,
            had_overuse: false,
            shallow_queue: None,
            deep_cut: None,
            was_idle: false,
            idle_exit: None,
            fast_ramp_until: None,
            last_overuse: None,
            last_decrease: None,
            last_loss_decrease: None,
            last_rate_update: None,
            newest_acked_send: None,
            loss_window: LossWindow::default(),
            loss_rate: 0.0,
            highest_reported: None,
        }
    }

    pub fn last_estimate(&self) -> Bitrate {
        self.target.into()
    }

    /// Whether the latest delay or loss signal cut the estimate and growth has not resumed.
    pub fn is_overusing(&self) -> bool {
        self.rate_state == RateState::Decrease
    }

    /// The pacing rate and the largest burst for the current state.
    ///
    /// Pacing runs well above the estimate on a clean path, so a scene change leaves the pacer
    /// within a few milliseconds, and closer to it after and during a cut. Bursts stay small on
    /// long paths, where a burst sits in a shallow router queue for the whole round trip. A path
    /// that lost packets without a deep queue paces near its delivered rate and limits bursts
    /// until busy, low-delay feedback shows that the path has more room.
    pub fn pacing(&self) -> (Bitrate, DataSize) {
        let target = self.target;
        let close_pacing = self.is_overusing() || self.shallow_queue.is_some();
        let (factor, floor) = if close_pacing {
            (1.25, 1_000_000.0)
        } else if self.had_overuse {
            (1.75, 1_500_000.0)
        } else {
            (2.5, 2_500_000.0)
        };
        let mut rate = (target * factor).max(floor);
        if let Some(queue) = self.shallow_queue {
            // Keep draining frames at the delivered rate with room for timer jitter.
            // A later capacity drop can invalidate that sample, so keep the usual
            // post-cut ceiling.
            rate = rate.max((1.08 * queue.delivered_bps).min(1.75 * target));
        }
        let bytes_per_second = rate / 8.0;
        let long_path = self
            .round_trip
            .as_ref()
            .is_some_and(|round_trip| round_trip.latest_ms >= 15.0);

        let burst = if close_pacing {
            let floor = (target / 8.0 * 0.060).clamp(8192.0, 24_576.0);
            (bytes_per_second * 0.015).max(floor)
        } else {
            let floor = match (self.had_overuse, long_path) {
                (false, false) => 262_144.0,
                (false, true) => 8192.0,
                (true, _) => (target / 8.0 * 0.060).clamp(12_288.0, 65_536.0),
            };
            let burst = (bytes_per_second * 0.040).max(floor);
            if long_path {
                burst.min(12_288.0)
            } else {
                burst
            }
        };
        // A burst below 5 ms of the pacing rate would leave the pacer short of its rate whenever
        // its timer wakes late.
        let limit = self.shallow_queue.map_or(f64::MAX, |queue| {
            queue.burst_bytes.max(bytes_per_second * 0.005)
        });
        let burst = burst.min(limit);
        (rate.into(), DataSize::bytes(burst as i64))
    }

    /// The desired bitrate is the highest estimate.
    pub fn set_desired_bitrate(&mut self, desired: Bitrate) {
        self.max_bps = max_bps(desired);
        self.delay_target = self.clamp(self.delay_target);
        self.loss_target = self.clamp(self.loss_target);
        self.target = self.clamp(self.delay_target.min(self.loss_target));
    }

    pub fn on_packet_sent(&mut self, size: usize, now: Instant) {
        self.sent.on_packet_sent(size as u64, now);
    }

    /// A round trip from a receiver report or an ICE check.
    ///
    /// Before any feedback, a short round trip raises the start: 10 Mbps below 20 ms and 12 Mbps
    /// below 15 ms, or 18 Mbps when the desired bitrate allows 30 Mbps.
    pub fn on_round_trip(&mut self, rtt: Duration, now: Instant) {
        let rtt_ms = rtt.as_secs_f64() * 1000.0;
        if rtt_ms <= 0.0 {
            return;
        }
        match &mut self.round_trip {
            Some(round_trip) => round_trip.update(rtt_ms, now),
            None => self.round_trip = Some(RoundTrip::new(rtt_ms, now)),
        }

        let before_feedback = self.trendline.deltas == 0 && !self.had_overuse;
        if !before_feedback || rtt_ms >= 20.0 {
            return;
        }
        let start = if rtt_ms >= 15.0 {
            10_000_000.0
        } else if self.max_bps >= 30_000_000.0 {
            18_000_000.0
        } else {
            12_000_000.0
        };
        let start = self.clamp(start);
        if start > self.delay_target {
            self.delay_target = start;
            self.target = self.clamp(self.delay_target.min(self.loss_target));
        }
    }

    /// Feed the records of one transport-wide feedback report.
    pub fn update<'t>(&mut self, records: impl Iterator<Item = &'t TwccSendRecord>, now: Instant) {
        let mut acked_bytes = 0;
        let mut received = 0;
        let mut lost = 0;
        let mut late = 0;
        let mut newest_one_way_delay = None;
        let mut newest_acked_send: Option<Instant> = None;
        let previous_highest = self.highest_reported;

        for record in records {
            let seq = record.seq();
            self.highest_reported = self.highest_reported.max(Some(seq));
            let Some(arrival) = record.remote_recv_time() else {
                if previous_highest.is_none_or(|highest| seq > highest) {
                    lost += 1;
                }
                continue;
            };
            let send = record.local_send_time();
            let size = record.size() as u64;
            acked_bytes += size;
            self.acked_samples.add(arrival, send, size, ARRIVAL_BUCKET);
            let one_way_delay_ms = signed_ms(arrival, send) - self.wake_delay(send, arrival);
            let arrival = arrival - Duration::from_secs_f64(self.wake_delay_ms / 1000.0);
            self.newest_arrival = self.newest_arrival.max(record.remote_recv_time());
            received += 1;
            if previous_highest.is_some_and(|highest| seq <= highest) {
                late += 1;
            }
            newest_one_way_delay = Some(one_way_delay_ms);
            newest_acked_send = newest_acked_send.max(Some(send));
            if let Some((group_arrival, delay_delta_ms)) = self.groups.add(send, arrival) {
                self.trendline.update(group_arrival, delay_delta_ms);
            }
        }

        if let Some(one_way_delay_ms) = newest_one_way_delay {
            match &mut self.queue {
                Some(queue) => queue.update(one_way_delay_ms, now),
                None => self.queue = Some(QueueDelay::new(one_way_delay_ms, now)),
            }
        }
        if newest_acked_send.is_some() {
            self.newest_acked_send = newest_acked_send;
        }
        if let (true, Some(newest_arrival)) = (acked_bytes > 0, self.newest_arrival) {
            let gap = Some(ARRIVAL_GAP);
            if let Some(rate) = self.acked_samples.rate(newest_arrival, RATE_WINDOW, gap) {
                self.acked_bps = smooth(self.acked_bps, rate);
            }
            if let Some(rate) = self
                .acked_samples
                .rate(newest_arrival, FAST_RATE_WINDOW, gap)
            {
                self.fast_acked_bps = rate;
            }
        }

        if lost > 0 || late > 0 {
            trace!(
                received,
                lost, late, "screen content feedback with missing packets"
            );
        }
        if self.queue.is_some() && self.acked_bps > 0.0 {
            let queue_ms = self.queue_ms();
            self.foreign_queue
                .update(queue_ms, self.sent.bps, self.acked_bps, self.loss_rate, now);
        }
        self.update_delay_target(now);
        self.update_loss_target(received, lost, now);
        self.update_target(now);
    }

    /// The delay a receiving link that woke from sleep added to a packet, in ms. A packet that
    /// reached the link after it carried nothing for [`LINK_IDLE_MS`] woke it, and its whole
    /// queue delay is the wait. Packets that reached the link before it woke and arrive within
    /// [`WAKE_BURST_MS`] of the first lower the wait to their own queue delay. The whole queue
    /// delay of any other packet counts, as for a backlog behind an outage.
    fn wake_delay(&mut self, send: Instant, arrival: Instant) -> f64 {
        let Some(queue) = &self.queue else {
            return 0.0;
        };
        let queue_delay_ms = (signed_ms(arrival, send) - queue.base_ms()).max(0.0);
        let link_idle = self
            .newest_arrival
            .is_none_or(|newest| signed_ms(arrival, newest) - queue_delay_ms >= LINK_IDLE_MS);
        if link_idle {
            self.wake_arrival = Some(arrival);
            self.wake_delay_ms = queue_delay_ms;
        }
        let held = self.wake_arrival.is_some_and(|wake| {
            let since_wake_ms = signed_ms(arrival, wake);
            since_wake_ms < queue_delay_ms && since_wake_ms < WAKE_BURST_MS
        });
        self.wake_delay_ms = if held {
            self.wake_delay_ms.min(queue_delay_ms)
        } else {
            0.0
        };
        self.wake_delay_ms
    }

    fn update_delay_target(&mut self, now: Instant) {
        let last_update = *self.last_rate_update.get_or_insert(now);
        let dt = now
            .saturating_duration_since(last_update)
            .as_secs_f64()
            .min(1.0);
        let wan = self.wan_factor();
        let queue_ms = self.queue_ms();

        let idle = self.is_idle();
        if idle {
            self.was_idle = true;
            self.fast_ramp_until = None;
        } else if self.was_idle && self.sent.bps >= 0.4 * self.delay_target {
            self.was_idle = false;
            self.idle_exit = Some(now);
            if !self.had_overuse && self.loss_rate == 0.0 && queue_ms < 20.0 && wan < 0.35 {
                self.fast_ramp_until = Some(now + Duration::from_secs(1));
            }
        }
        let recent_idle = self
            .idle_exit
            .is_some_and(|exit| now - exit < Duration::from_millis(250))
            && queue_ms <= 135.0;
        let queue_signal = self
            .queue
            .as_ref()
            .is_some_and(|queue| queue.is_changing(now));
        let semi_idle = self.is_semi_idle(now);
        let rate_gap = queue_signal && !recent_idle && self.has_severe_rate_gap();

        // Backing off from a queue that other traffic keeps full shortens nothing and only gives
        // up bandwidth, so growth goes on until loss, a rate gap or an even longer queue.
        if self.foreign_queue.explains(queue_ms) && !rate_gap {
            self.trendline.usage = Usage::Normal;
            self.grow(now, dt, wan);
            return;
        }

        let queue_overuse = !idle && queue_signal && ((!semi_idle && queue_ms > 95.0) || rate_gap);
        if self.trendline.usage == Usage::Overuse || queue_overuse {
            // Each overuse counts once.
            self.trendline.usage = Usage::Normal;
            self.on_overuse(now, idle, semi_idle, recent_idle, rate_gap, queue_signal);
        } else if self.trendline.usage == Usage::Underuse
            || (!idle && queue_signal && queue_ms > 75.0)
        {
            self.rate_state = RateState::Hold;
            self.last_rate_update = Some(now);
        } else {
            self.grow(now, dt, wan);
        }
    }

    fn on_overuse(
        &mut self,
        now: Instant,
        idle: bool,
        semi_idle: bool,
        recent_idle: bool,
        rate_gap: bool,
        queue_signal: bool,
    ) {
        // Delay noise while the sender is nearly idle says nothing about capacity.
        if idle {
            self.last_rate_update = Some(now);
            return;
        }
        let isolated = self
            .last_overuse
            .is_none_or(|last| now - last >= Duration::from_secs(1));
        self.last_overuse = Some(now);
        if isolated && semi_idle {
            self.last_rate_update = Some(now);
            return;
        }

        self.rate_state = RateState::Decrease;
        self.had_overuse = true;
        self.fast_ramp_until = None;

        let queue_ms = self.queue_ms();
        let high_queue = !semi_idle && queue_signal && queue_ms > 75.0;
        let mut reference = if self.acked_bps > 0.0 {
            self.acked_bps
        } else {
            self.delay_target
        };
        let fast = self.fast_acked_bps;
        if rate_gap && fast > 0.0 && fast < reference {
            reference = fast;
        } else if high_queue && fast > 0.0 && fast < reference {
            reference = fast.max(0.6 * reference);
        }

        let since_decrease = self
            .last_decrease
            .map_or(Duration::from_secs(1), |last| now - last);
        let feedback_after_cut = match (self.newest_acked_send, self.last_decrease) {
            (Some(send), Some(cut)) => send >= cut,
            _ => true,
        };
        let urgent = rate_gap
            && since_decrease >= Duration::from_millis(120)
            && 0.8 * reference < 0.7 * self.delay_target;
        let may_cut = (since_decrease >= Duration::from_millis(220) && feedback_after_cut)
            || since_decrease >= Duration::from_millis(450)
            || urgent;
        if !may_cut {
            return;
        }

        let sent = self.sent.bps;
        let acked = self.acked_bps;
        let sustained_overuse = since_decrease < Duration::from_secs(1);
        let app_limited = !rate_gap
            && !high_queue
            && sent > 0.0
            && sent < 0.75 * self.delay_target
            && (acked <= 0.0 || acked >= 0.5 * sent)
            && ((!sustained_overuse && (queue_ms <= 75.0 || semi_idle) && self.loss_rate < 0.06)
                || (queue_ms <= 75.0 && self.loss_rate < 0.05 && acked >= 0.7 * sent));
        let candidate = if app_limited {
            0.8 * self.delay_target
        } else {
            let step_floor = 0.75 * self.delay_target;
            let mut candidate = 0.8 * reference;
            let little_delivered = sent > 0.0 && acked < 0.35 * sent;
            if !rate_gap
                && queue_ms <= 95.0
                && self.loss_rate < 0.05
                && (recent_idle || little_delivered)
            {
                candidate = candidate.max(step_floor);
            }
            if self.target < self.delay_target && !rate_gap {
                candidate = candidate.max(step_floor);
            }
            candidate.min(0.8 * self.delay_target)
        };
        self.delay_target = self.clamp(candidate);
        self.last_decrease = Some(now);
        self.last_rate_update = Some(now);
        debug!(
            target_kbps = (self.delay_target / 1000.0) as u64,
            sent_kbps = (sent / 1000.0) as u64,
            acked_kbps = (acked / 1000.0) as u64,
            queue_ms,
            loss_rate = self.loss_rate,
            app_limited,
            rate_gap,
            "screen content estimate cut for delay"
        );
    }

    fn grow(&mut self, now: Instant, dt: f64, wan: f64) {
        let queue_ms = self.queue_ms();
        let calm = queue_ms < 25.0 && self.loss_rate < 0.05;
        let hold = if calm {
            Duration::from_millis(250)
        } else {
            Duration::from_millis(400)
        };
        let since_decrease = self.last_decrease.map(|last| now - last);
        if self.rate_state == RateState::Decrease
            && since_decrease.is_some_and(|since| since < hold)
        {
            self.last_rate_update = Some(now);
            return;
        }
        self.rate_state = RateState::Increase;

        let reset_after = if queue_ms < 15.0 && self.loss_rate < 0.02 {
            Duration::from_millis(1500)
        } else {
            Duration::from_secs(4)
        };
        if self.had_overuse
            && since_decrease.is_some_and(|since| since > reset_after)
            && self.loss_rate < 0.05
        {
            self.had_overuse = false;
        }

        if dt < 0.02 {
            return;
        }
        let near_cut_window = if calm {
            Duration::from_millis(350)
        } else {
            Duration::from_millis(750)
        };
        let near_cut =
            self.had_overuse && since_decrease.is_some_and(|since| since < near_cut_window);
        // A deep cut measured the rate the path delivers. Within 85 percent of it the estimate
        // grows additively until the window ends, as libwebrtc does near its link capacity.
        self.deep_cut = self.deep_cut.filter(|cut| now - cut.at <= DEEP_CUT_WINDOW);
        let deep_cut_goal = self.deep_cut.map(|cut| DEEP_CUT_RETURN * cut.delivered_bps);
        let near_capacity = deep_cut_goal.is_some_and(|goal| self.delay_target >= goal);
        let mut next = if near_cut || near_capacity {
            self.delay_target + 60_000.0 * dt
        } else {
            let mut growth_per_second = if !self.had_overuse {
                if self.delay_target >= 10_000_000.0 {
                    1.5 - 0.15 * wan
                } else {
                    1.5
                }
            } else if queue_ms < 15.0 && self.loss_rate < 0.05 && self.delay_target < 3_000_000.0 {
                2.0
            } else if queue_ms < 20.0 && self.loss_rate < 0.05 {
                1.65
            } else {
                1.45
            };
            let fast_ramp = self.fast_ramp_until.is_some_and(|until| until > now);
            if !self.had_overuse
                && fast_ramp
                && self.loss_rate == 0.0
                && queue_ms < 20.0
                && self.delay_target < 16_000_000.0
            {
                growth_per_second = 2.0;
            }
            self.delay_target * growth_per_second.powf(dt) + 120_000.0 * dt
        };

        // Below that, each step of the climb back needs feedback that delivery kept up with
        // frames at the previous step.
        let sent = self.sent.bps;
        if let (false, false, Some(goal)) = (near_cut, near_capacity, deep_cut_goal) {
            if queue_ms < 20.0
                && self.loss_rate < 0.02
                && sent >= 0.6 * self.delay_target
                && self.acked_bps >= 0.9 * sent
            {
                next = next.max((self.delay_target * DEEP_CUT_GROWTH.powf(dt)).min(goal));
            }
        }

        // The cuts before other traffic was recognized gave up bandwidth for nothing.
        if self.foreign_queue.explains(queue_ms) && self.loss_rate < 0.02 {
            let goal = 0.5 * self.foreign_queue.peak_bps();
            next = next.max((self.delay_target * DEEP_CUT_GROWTH.powf(dt)).min(goal));
        }

        let acked = self.acked_bps;
        if acked > 0.0 {
            let low_rate_cap = (4.0 * acked + STILL_SCREEN_BPS).min(12_000_000.0);
            let clean_cap = ((4.0 - 2.25 * wan) * acked + STILL_SCREEN_BPS - 1_000_000.0 * wan)
                .max(low_rate_cap);
            let cap = if !self.had_overuse && self.loss_rate < 0.05 {
                clean_cap
            } else if self.loss_rate < 0.06 {
                (2.25 * acked + 1_000_000.0).min(clean_cap)
            } else {
                1.5 * acked + 500_000.0
            };
            // The cap stops growth and never lowers the estimate.
            if next > cap {
                next = cap.max(self.delay_target);
            }
        }
        // The sender spends the estimate on new frames. Holding their rate
        // below delivery lets queued frames and repairs drain after a loss.
        if let Some(queue) = &mut self.shallow_queue {
            if queue.delivered_bps > 0.0 {
                // Only traffic that uses the estimate can show more room, and a still screen
                // sends too little for that. Loss at a low estimate would then hold it there
                // until the next motion, which would start at that rate.
                if now - queue.loaded_at > DELIVERED_RATE_AGE {
                    queue.delivered_bps = queue.delivered_bps.max(STILL_SCREEN_BPS);
                }
                next = next.min(queue.growth_limit());
            }
        }
        self.delay_target = self.clamp(next);
        self.last_rate_update = Some(now);
    }

    fn update_loss_target(&mut self, received: u32, lost: u32, now: Instant) {
        let Some((received, lost, elapsed)) = self.loss_window.add(received, lost, now) else {
            return;
        };
        let total = received + lost;
        if total == 0 {
            return;
        }
        let loss_rate = lost as f64 / total as f64;
        let sparse = total < 15 || lost < 3;
        if !sparse || loss_rate < 0.02 {
            self.loss_rate = loss_rate;
        }

        let queue_ms = self.queue_ms();
        if let Some(queue) = &mut self.shallow_queue {
            let loaded = total >= 20 && self.acked_bps >= 0.9 * self.target;
            // Isolated misses need not mean that a burst overflowed the queue.
            // If delivery keeps up and delay stays low, pause a probe until
            // the next low-loss window instead of starting it over.
            let falling_behind = self.acked_bps < 0.9 * self.sent.bps;
            if loaded {
                queue.loaded_at = now;
            }
            let loss_overuse = loss_rate > 0.08 || (loss_rate >= 0.02 && falling_behind);
            if loss_overuse || queue_ms >= queue.clean_delay_ms(self.target) {
                queue.clean = Duration::ZERO;
            } else if loaded && loss_rate < 0.02 {
                // Don't count a long pause between two reports as time under load.
                let active = elapsed.min(Duration::from_millis(250));
                queue.clean = (queue.clean + active).min(SHALLOW_RECOVERY);
                if queue.clean == SHALLOW_RECOVERY && self.acked_bps > 1.05 * queue.delivered_bps {
                    self.shallow_queue = None;
                }
            }
        }

        if loss_rate > 0.10 && !sparse && !self.is_idle() {
            let since_decrease = self
                .last_decrease
                .map_or(Duration::from_secs(1), |last| now - last);
            let loss_cut_spaced = self
                .last_loss_decrease
                .is_none_or(|last| now - last >= Duration::from_millis(350));
            if loss_cut_spaced && since_decrease >= Duration::from_millis(250) {
                let factor = (1.0 - 0.5 * loss_rate).max(0.72);
                // The acknowledged rate is the capacity when a deep queue built up or the sender
                // filled the estimate. A shallow queue drops before the delay grows.
                let filled = self.sent.bps >= 0.9 * self.target;
                let base = if (queue_ms > SHALLOW_QUEUE_MS || filled)
                    && self.acked_bps > 0.0
                    && self.acked_bps < self.target
                {
                    self.acked_bps
                } else {
                    self.target
                };
                self.loss_target = self.clamp(base * factor);
                self.delay_target = self.delay_target.min(self.loss_target);
                self.had_overuse = true;
                if queue_ms < SHALLOW_QUEUE_MS {
                    let burst = self.pacing().1.as_bytes_f64();
                    // A burst just after idle can overflow a short queue before the
                    // smoothed rate has a full window of traffic. The short window
                    // can already show how much of that burst got through.
                    let resumed = self.idle_exit.is_some_and(|exit| now - exit < RATE_WINDOW);
                    // Delivery shows the capacity only while the sender used the estimate. A
                    // sender below it delivers what the screen needs, which says nothing about
                    // the path. Such a cut limits bursts and leaves growth to the loss and
                    // delay targets.
                    let delivered_bps = if resumed {
                        self.acked_bps.max(self.fast_acked_bps)
                    } else if filled {
                        self.acked_bps
                    } else {
                        0.0
                    };
                    self.shallow_queue = Some(ShallowQueue {
                        burst_bytes: (burst / 2.0).max(MIN_BURST_BYTES),
                        delivered_bps,
                        loaded_at: now,
                        clean: Duration::ZERO,
                    });
                }
                self.rate_state = RateState::Decrease;
                self.last_decrease = Some(now);
                self.last_loss_decrease = Some(now);
                debug!(
                    target_kbps = (self.loss_target / 1000.0) as u64,
                    sent_kbps = (self.sent.bps / 1000.0) as u64,
                    acked_kbps = (self.acked_bps / 1000.0) as u64,
                    loss_rate,
                    queue_ms,
                    burst_limit = self.shallow_queue.map(|queue| queue.burst_bytes),
                    delivered_kbps = self
                        .shallow_queue
                        .map(|queue| (queue.delivered_bps / 1000.0) as u64),
                    "screen content estimate cut for loss"
                );
            }
        } else if loss_rate < 0.02 {
            self.loss_target = self.max_bps;
        } else if loss_rate <= 0.08 && self.loss_target < self.max_bps && queue_ms < 85.0 {
            self.loss_target = self.clamp(self.loss_target * 1.35 + 500_000.0);
        }
    }

    /// Combines both targets and drains a deep queue for as long as it lasts.
    fn update_target(&mut self, now: Instant) {
        let mut combined = self.delay_target.min(self.loss_target);
        let queue_signal = self
            .queue
            .as_ref()
            .is_some_and(|queue| queue.is_changing(now));
        let queue_ms = self.queue_ms();
        let deep_queue = queue_ms > 130.0 || self.has_severe_rate_gap();
        if !self.is_idle()
            && !self.is_semi_idle(now)
            && self.had_overuse
            && queue_signal
            && deep_queue
            && !self.foreign_queue.explains(queue_ms)
        {
            let factor = if queue_ms > 150.0 { 0.35 } else { 0.55 };
            let mut reference = if self.acked_bps > 0.0 {
                self.acked_bps
            } else {
                combined
            };
            let fast = self.fast_acked_bps;
            if fast > 0.0
                && fast < reference
                && self.sent.bps >= 2_500_000.0
                && fast < 0.38 * self.sent.bps
            {
                reference = fast;
            }
            let drain = self
                .clamp(reference * factor)
                .max(self.clamp(0.55 * self.delay_target));
            combined = combined.min(drain);
        }
        let before = self.target;
        self.target = self.clamp(combined);
        if self.target < DEEP_CUT * before && self.acked_bps > 0.0 {
            // A cut that follows a deep cut keeps the rate delivered before both.
            let delivered_bps = self
                .deep_cut
                .filter(|cut| now - cut.at <= DEEP_CUT_WINDOW)
                .map_or(self.acked_bps, |cut| cut.delivered_bps.max(self.acked_bps));
            self.deep_cut = Some(DeepCut {
                at: now,
                delivered_bps,
            });
            debug!(
                before_kbps = (before / 1000.0) as u64,
                target_kbps = (self.target / 1000.0) as u64,
                delivered_kbps = (delivered_bps / 1000.0) as u64,
                "screen content estimate deep cut"
            );
        }
    }

    /// Sending something, but less than 0.5 Mbps and less than half of both targets.
    fn is_idle(&self) -> bool {
        let sent = self.sent.bps;
        sent > 0.0 && sent < 500_000.0 && sent < 0.5 * self.delay_target && sent < 0.5 * self.target
    }

    /// Sending less than 2.5 Mbps and a fifth of the delay target, with at least half of it
    /// acknowledged, under 2 % loss and without a queue that lasted a second.
    fn is_semi_idle(&self, now: Instant) -> bool {
        let sent = self.sent.bps;
        let lasting_queue = self
            .queue
            .as_ref()
            .is_some_and(|queue| queue.is_lasting(now));
        sent > 0.0
            && sent < 2_500_000.0
            && sent < 0.2 * self.delay_target
            && self.acked_bps >= 0.5 * sent
            && self.loss_rate < 0.02
            && !lasting_queue
    }

    /// A queue builds while far less arrives than is sent.
    fn has_severe_rate_gap(&self) -> bool {
        let sent = self.sent.bps;
        self.queue_ms() > 75.0
            && self.fast_acked_bps > 0.0
            && sent >= 2_500_000.0
            && self.fast_acked_bps < 0.55 * sent
            && (self.acked_bps <= 0.0 || self.acked_bps < 0.72 * sent)
    }

    /// 0 for a minimum round trip of 20 ms or less, 1 from 80 ms, linear between.
    fn wan_factor(&self) -> f64 {
        let Some(round_trip) = &self.round_trip else {
            return 0.0;
        };
        ((round_trip.minimum_ms() - 20.0) / 60.0).clamp(0.0, 1.0)
    }

    fn queue_ms(&self) -> f64 {
        self.queue.as_ref().map_or(0.0, |queue| queue.delay_ms)
    }

    fn clamp(&self, bps: f64) -> f64 {
        bps.clamp(self.min_bps, self.max_bps)
    }
}

fn max_bps(desired: Bitrate) -> f64 {
    if desired.is_zero() {
        UNLIMITED_BPS
    } else {
        desired.as_f64().max(MIN_BPS)
    }
}

/// Milliseconds from `earlier` to `later`, negative when `later` comes first.
fn signed_ms(later: Instant, earlier: Instant) -> f64 {
    if later >= earlier {
        (later - earlier).as_secs_f64() * 1000.0
    } else {
        -(earlier - later).as_secs_f64() * 1000.0
    }
}

/// Moves a smoothed rate toward a new sample, faster when the rate falls.
fn smooth(smoothed: f64, sample: f64) -> f64 {
    if smoothed <= 0.0 {
        return sample;
    }
    let alpha = if sample < smoothed { 0.55 } else { 0.35 };
    (1.0 - alpha) * smoothed + alpha * sample
}

/// Byte counts in buckets by time, for rates over a trailing window.
#[derive(Default)]
struct RateWindow {
    samples: VecDeque<RateSample>,
    bucket_start: Option<Instant>,
}

#[derive(Clone, Copy)]
struct RateSample {
    /// The time of the packet that started the bucket.
    first: Instant,
    /// The latest time of the bucket's packets.
    at: Instant,
    /// The latest send time of the bucket's packets.
    sent: Instant,
    bytes: u64,
}

impl RateWindow {
    /// Adds the bytes of a packet at `at`, sent at `sent`, to the newest bucket while `at` lies
    /// within `bucket` after its start, and otherwise starts a new bucket. Returns whether a new
    /// bucket started.
    fn add(&mut self, at: Instant, sent: Instant, bytes: u64, bucket: Duration) -> bool {
        let in_bucket = self
            .bucket_start
            .is_some_and(|start| at >= start && at - start < bucket);
        if let (true, Some(last)) = (in_bucket, self.samples.back_mut()) {
            last.at = last.at.max(at);
            last.sent = last.sent.max(sent);
            last.bytes += bytes;
            return false;
        }
        if self.samples.len() == RATE_SAMPLES {
            self.samples.pop_front();
        }
        self.samples.push_back(RateSample {
            first: at,
            at,
            sent,
            bytes,
        });
        self.bucket_start = Some(at);
        true
    }

    /// The bytes after the oldest sample within `window` before `now`, over the time since that
    /// sample. Without such a sample, the span starts at the newest sample up to 1 s old. With
    /// `longest_gap`, a longer pause between samples counts only as long as the sender paused
    /// between them, and the longest silence between the buckets at most as long as the sender
    /// paused or the second longest silence.
    fn rate(&self, now: Instant, window: Duration, longest_gap: Option<Duration>) -> Option<f64> {
        let earlier = || self.samples.iter().filter(|sample| sample.at < now);
        let start = earlier()
            .filter(|sample| now - sample.at <= window)
            .min_by_key(|sample| sample.at)
            .or_else(|| {
                earlier()
                    .filter(|sample| now - sample.at <= RATE_FALLBACK_AGE)
                    .max_by_key(|sample| sample.at)
            })?;
        let in_span = || {
            self.samples
                .iter()
                .filter(move |sample| sample.at > start.at && sample.at <= now)
        };
        let span = match longest_gap {
            None => now - start.at,
            Some(longest_gap) => {
                // A silence in arrivals while the sender kept sending is a hold of the path,
                // which says nothing about its rate. As in libwebrtc's throughput estimator, the
                // longest silence is measured against the second longest, so a single hold of a
                // Wi-Fi link drops out while evenly spaced arrivals on a slow link stay. A queue
                // that drains at the rate of the path leaves almost no silence, so its rate
                // stays as measured. A sample out of order adds no time.
                let mut previous = *start;
                let mut span = Duration::ZERO;
                let mut longest_silence = Duration::ZERO;
                let mut longest_pause = Duration::ZERO;
                let mut longest_counted = Duration::ZERO;
                let mut longest_sender_pause = Duration::ZERO;
                let mut second_longest_silence = Duration::ZERO;
                for sample in in_span() {
                    let pause = sample.at.saturating_duration_since(previous.at);
                    let silence = sample.first.saturating_duration_since(previous.at);
                    let sender_pause = sample.sent.saturating_duration_since(previous.sent);
                    let counted = if pause > longest_gap {
                        pause.min(sender_pause)
                    } else {
                        pause
                    };
                    span += counted;
                    if silence > longest_silence {
                        second_longest_silence = longest_silence;
                        longest_silence = silence;
                        longest_pause = pause;
                        longest_counted = counted;
                        longest_sender_pause = sender_pause;
                    } else {
                        second_longest_silence = second_longest_silence.max(silence);
                    }
                    if sample.at > previous.at {
                        previous = *sample;
                    }
                }
                let allowed_silence =
                    longest_silence.min(longest_sender_pause.max(second_longest_silence));
                let longest_limit = longest_pause - longest_silence + allowed_silence;
                span - longest_counted + longest_counted.min(longest_limit)
            }
        };
        if span < MIN_RATE_SPAN {
            return None;
        }
        let bytes: u64 = in_span().map(|sample| sample.bytes).sum();
        (bytes > 0).then(|| bytes as f64 * 8.0 / span.as_secs_f64())
    }
}

/// The sent rate, from packets collected in 20 ms buckets.
#[derive(Default)]
struct SentRate {
    samples: RateWindow,
    /// Smoothed over 350 ms, zero until measured.
    bps: f64,
}

impl SentRate {
    fn on_packet_sent(&mut self, bytes: u64, now: Instant) {
        if !self.samples.add(now, now, bytes, SENT_BUCKET) {
            return;
        }
        if let Some(rate) = self.samples.rate(now, RATE_WINDOW, None) {
            self.bps = smooth(self.bps, rate);
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct PacketGroup {
    first_send: Instant,
    last_send: Instant,
    first_arrival: Instant,
    last_arrival: Instant,
}

impl PacketGroup {
    fn new(send: Instant, arrival: Instant) -> Self {
        Self {
            first_send: send,
            last_send: send,
            first_arrival: arrival,
            last_arrival: arrival,
        }
    }
}

/// Groups packets sent within 5 ms and received within 35 ms of the group's first packet.
#[derive(Default)]
struct PacketGroups {
    current: Option<PacketGroup>,
    previous: Option<PacketGroup>,
}

impl PacketGroups {
    /// Adds an acknowledged packet. When it starts a new group, returns the completed group's
    /// arrival and the change in delay against the group before it.
    fn add(&mut self, send: Instant, arrival: Instant) -> Option<(Instant, f64)> {
        let Some(current) = &mut self.current else {
            self.current = Some(PacketGroup::new(send, arrival));
            return None;
        };
        // A packet sent before the group started is reordered.
        if send < current.first_send {
            return None;
        }
        let in_group = send - current.first_send <= GROUP_SEND_SPAN
            && signed_ms(arrival, current.first_arrival) <= GROUP_ARRIVAL_SPAN_MS;
        if in_group {
            if send >= current.last_send {
                current.last_send = send;
                current.last_arrival = arrival;
            }
            return None;
        }

        let completed = *current;
        let delay_delta = self.previous.and_then(|previous| {
            let send_delta = signed_ms(completed.last_send, previous.last_send);
            let arrival_delta = signed_ms(completed.last_arrival, previous.last_arrival);
            let plausible = (0.0..1000.0).contains(&send_delta)
                && (send_delta > 0.0 || arrival_delta > 5.0)
                && arrival_delta > -1000.0
                && arrival_delta < 2000.0;
            plausible.then_some((completed.last_arrival, arrival_delta - send_delta))
        });
        self.previous = Some(completed);
        self.current = Some(PacketGroup::new(send, arrival));
        delay_delta
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum Usage {
    Normal,
    Overuse,
    Underuse,
}

/// Fits a line to the accumulated, smoothed delay of the last 20 groups and compares its slope
/// against an adaptive threshold.
struct Trendline {
    first_arrival: Option<Instant>,
    last_arrival: Option<Instant>,
    /// Delay changes seen, at most 1000.
    deltas: u32,
    accumulated_ms: f64,
    smoothed_ms: f64,
    /// Arrival since the first group and smoothed delay, both in milliseconds.
    history: VecDeque<(f64, f64)>,
    threshold_ms: f64,
    /// Time the trend has been above the threshold, none while it is not.
    overuse_ms: Option<f64>,
    overuse_count: u32,
    previous_trend: f64,
    usage: Usage,
}

impl Trendline {
    fn new() -> Self {
        Self {
            first_arrival: None,
            last_arrival: None,
            deltas: 0,
            accumulated_ms: 0.0,
            smoothed_ms: 0.0,
            history: VecDeque::with_capacity(TREND_WINDOW),
            threshold_ms: INITIAL_THRESHOLD_MS,
            overuse_ms: None,
            overuse_count: 0,
            previous_trend: 0.0,
            usage: Usage::Normal,
        }
    }

    fn update(&mut self, arrival: Instant, delay_delta_ms: f64) {
        let first_arrival = *self.first_arrival.get_or_insert(arrival);
        let last_arrival = self.last_arrival.replace(arrival).unwrap_or(arrival);
        let dt_ms = signed_ms(arrival, last_arrival).clamp(0.0, 500.0);

        self.deltas = (self.deltas + 1).min(1000);
        self.accumulated_ms += delay_delta_ms;
        self.smoothed_ms =
            TREND_SMOOTHING * self.smoothed_ms + (1.0 - TREND_SMOOTHING) * self.accumulated_ms;
        if self.history.len() == TREND_WINDOW {
            self.history.pop_front();
        }
        self.history
            .push_back((signed_ms(arrival, first_arrival), self.smoothed_ms));

        let slope = if self.history.len() >= 5 {
            self.slope()
        } else {
            0.0
        };
        let trend = f64::from(self.deltas.min(60)) * slope * TREND_GAIN;

        if trend > self.threshold_ms {
            let overuse_ms = match self.overuse_ms {
                None => dt_ms * 0.5,
                Some(overuse_ms) => overuse_ms + dt_ms,
            };
            self.overuse_ms = Some(overuse_ms);
            self.overuse_count += 1;
            if overuse_ms > OVERUSE_TIME_MS
                && self.overuse_count > 1
                && trend >= self.previous_trend
            {
                self.overuse_ms = Some(0.0);
                self.overuse_count = 0;
                self.usage = Usage::Overuse;
            }
        } else {
            self.overuse_ms = None;
            self.overuse_count = 0;
            self.usage = if trend < -self.threshold_ms {
                Usage::Underuse
            } else {
                Usage::Normal
            };
        }

        let magnitude = trend.abs();
        if magnitude <= self.threshold_ms + 15.0 {
            let step_ms = dt_ms.min(MAX_THRESHOLD_STEP_MS);
            if magnitude < self.threshold_ms {
                self.threshold_ms -= THRESHOLD_DOWN_GAIN * self.threshold_ms * step_ms;
            } else {
                self.threshold_ms += THRESHOLD_UP_GAIN * (magnitude - self.threshold_ms) * step_ms;
            }
            self.threshold_ms = self.threshold_ms.clamp(MIN_THRESHOLD_MS, MAX_THRESHOLD_MS);
        }
        self.previous_trend = trend;
    }

    fn slope(&self) -> f64 {
        let count = self.history.len() as f64;
        let x_mean = self.history.iter().map(|&(x, _)| x).sum::<f64>() / count;
        let y_mean = self.history.iter().map(|&(_, y)| y).sum::<f64>() / count;
        let (numerator, denominator) =
            self.history
                .iter()
                .fold((0.0, 0.0), |(numerator, denominator), &(x, y)| {
                    let dx = x - x_mean;
                    (numerator + dx * (y - y_mean), denominator + dx * dx)
                });
        if denominator <= 1e-9 {
            0.0
        } else {
            numerator / denominator
        }
    }
}

/// Queue delay from one-way delays, which include an unknown clock offset that cancels out.
struct QueueDelay {
    window_min_ms: f64,
    previous_window_min_ms: f64,
    window_start: Instant,
    /// The one-way delay when it last moved by 3 ms or more.
    anchor_ms: f64,
    last_change: Instant,
    /// Since when the queue delay has been above 95 ms, until it falls to 75 ms.
    high_since: Option<Instant>,
    delay_ms: f64,
}

impl QueueDelay {
    fn new(one_way_delay_ms: f64, now: Instant) -> Self {
        Self {
            window_min_ms: one_way_delay_ms,
            previous_window_min_ms: one_way_delay_ms,
            window_start: now,
            anchor_ms: one_way_delay_ms,
            last_change: now,
            high_since: None,
            delay_ms: 0.0,
        }
    }

    fn update(&mut self, one_way_delay_ms: f64, now: Instant) {
        if now - self.window_start >= ONE_WAY_DELAY_WINDOW {
            self.previous_window_min_ms = self.window_min_ms;
            self.window_min_ms = one_way_delay_ms;
            self.window_start = now;
        } else {
            self.window_min_ms = self.window_min_ms.min(one_way_delay_ms);
        }
        let base_ms = self.base_ms();
        let mut delay_ms = (one_way_delay_ms - base_ms).max(0.0);

        if (one_way_delay_ms - self.anchor_ms).abs() >= ONE_WAY_DELAY_STEP_MS {
            self.anchor_ms = one_way_delay_ms;
            self.last_change = now;
        } else if delay_ms > 50.0 && now - self.last_change >= ROUTE_CHANGE_HOLD {
            // A raised delay that stopped moving is a longer route.
            self.window_min_ms = one_way_delay_ms;
            self.previous_window_min_ms = one_way_delay_ms;
            self.anchor_ms = one_way_delay_ms;
            self.window_start = now;
            self.high_since = None;
            delay_ms = 0.0;
        }

        if delay_ms > 95.0 {
            self.high_since.get_or_insert(now);
        } else if delay_ms <= 75.0 {
            self.high_since = None;
        }
        self.delay_ms = delay_ms;
    }

    /// The lowest one-way delay of the current and the previous window.
    fn base_ms(&self) -> f64 {
        self.window_min_ms.min(self.previous_window_min_ms)
    }

    /// Whether the one-way delay moved recently, which makes the queue delay a live signal.
    fn is_changing(&self, now: Instant) -> bool {
        now - self.last_change < QUEUE_SIGNAL_AGE
    }

    /// A live queue delay that has stayed above 95 ms for a second.
    fn is_lasting(&self, now: Instant) -> bool {
        self.is_changing(now)
            && self
                .high_since
                .is_some_and(|since| now - since >= Duration::from_secs(1))
    }
}

/// Tells a queue that other traffic keeps full from one the sender built itself. A queue the
/// sender built drains once it sends less than the path delivered before. One that stays while
/// everything sent still arrives belongs to other traffic, such as a download on the same link.
#[derive(Default)]
struct ForeignQueue {
    window: Option<QueueWindow>,
    /// The highest acknowledged rate since the queue built up, of the current and the previous `PEAK_RATE_AGE`.
    peak_acked_bps: f64,
    previous_peak_acked_bps: f64,
    peak_start: Option<Instant>,
    /// The highest queue delay of the window that recognized the queue, none without one.
    recognized_ms: Option<f64>,
    clear_windows: u32,
}

struct QueueWindow {
    start: Instant,
    lowest_ms: [f64; 2],
    highest_ms: f64,
    sent_sum: f64,
    acked_sum: f64,
    peak_acked_bps: f64,
    samples: u32,
    lossy: bool,
}

impl ForeignQueue {
    fn update(&mut self, queue_ms: f64, sent: f64, acked: f64, loss_rate: f64, now: Instant) {
        let window = self.window.get_or_insert(QueueWindow {
            start: now,
            lowest_ms: [f64::MAX; 2],
            highest_ms: 0.0,
            sent_sum: 0.0,
            acked_sum: 0.0,
            peak_acked_bps: 0.0,
            samples: 0,
            lossy: false,
        });
        let elapsed = now - window.start;
        let half = usize::from(elapsed >= FOREIGN_QUEUE_WINDOW / 2);
        window.lowest_ms[half] = window.lowest_ms[half].min(queue_ms);
        window.highest_ms = window.highest_ms.max(queue_ms);
        window.sent_sum += sent;
        window.acked_sum += acked;
        window.peak_acked_bps = window.peak_acked_bps.max(acked);
        window.samples += 1;
        window.lossy |= loss_rate >= 0.05;
        if elapsed < FOREIGN_QUEUE_WINDOW {
            return;
        }
        let Some(window) = self.window.take() else {
            return;
        };

        let [first_ms, second_ms] = window.lowest_ms;
        let lowest_ms = first_ms.min(second_ms);
        self.update_peak(lowest_ms, window.peak_acked_bps, now);
        let sent = window.sent_sum / f64::from(window.samples);
        let backed_off = sent <= 0.85 * self.peak_bps();
        let keeps_up = window.acked_sum >= 0.8 * window.sent_sum && !window.lossy;
        // At 85 percent of the path's rate, a queue of the sender shrinks by 150 ms a second.
        let stays = lowest_ms >= FOREIGN_QUEUE_MS
            && first_ms.max(second_ms) < STALL_QUEUE_MS
            && second_ms >= 0.6 * first_ms;
        if backed_off && keeps_up && stays {
            if self.recognized_ms.is_none() {
                debug!(
                    lowest_ms,
                    highest_ms = window.highest_ms,
                    sent_kbps = (sent / 1000.0) as u64,
                    peak_kbps = (self.peak_bps() / 1000.0) as u64,
                    "screen content estimate ignores a queue of other traffic"
                );
            }
            self.recognized_ms = Some(window.highest_ms.min(STALL_QUEUE_MS));
            self.clear_windows = 0;
        } else if lowest_ms < 10.0 {
            self.clear_windows += 1;
            if self.clear_windows >= FOREIGN_QUEUE_CLEAR_WINDOWS && self.recognized_ms.is_some() {
                debug!("screen content estimate follows the queue again");
                self.recognized_ms = None;
            }
        } else {
            self.clear_windows = 0;
        }
    }

    /// Rates delivered before the queue say nothing about the path with it, so the peak starts
    /// over whenever the queue was nearly empty.
    fn update_peak(&mut self, lowest_ms: f64, acked_bps: f64, now: Instant) {
        if lowest_ms < FOREIGN_QUEUE_MS {
            self.peak_acked_bps = 0.0;
            self.previous_peak_acked_bps = 0.0;
            self.peak_start = Some(now);
            return;
        }
        let peak_start = *self.peak_start.get_or_insert(now);
        if now - peak_start >= PEAK_RATE_AGE {
            self.previous_peak_acked_bps = std::mem::take(&mut self.peak_acked_bps);
            self.peak_start = Some(now);
        }
        self.peak_acked_bps = self.peak_acked_bps.max(acked_bps);
    }

    fn peak_bps(&self) -> f64 {
        self.peak_acked_bps.max(self.previous_peak_acked_bps)
    }

    /// Whether other traffic accounts for a queue delay. A queue well above the one recognized
    /// is the sender's own on top of it.
    fn explains(&self, queue_ms: f64) -> bool {
        self.recognized_ms
            .is_some_and(|recognized_ms| queue_ms < (1.5 * recognized_ms).max(recognized_ms + 50.0))
    }
}

/// The minimum round trip of the current and the previous 5 s window. A window that ends after
/// 10 s without samples drops the older minimum, so a path change shows within one window.
struct RoundTrip {
    latest_ms: f64,
    window_min_ms: f64,
    previous_window_min_ms: f64,
    window_start: Instant,
}

impl RoundTrip {
    fn new(rtt_ms: f64, now: Instant) -> Self {
        Self {
            latest_ms: rtt_ms,
            window_min_ms: rtt_ms,
            previous_window_min_ms: rtt_ms,
            window_start: now,
        }
    }

    fn update(&mut self, rtt_ms: f64, now: Instant) {
        self.latest_ms = rtt_ms;
        let elapsed = now.saturating_duration_since(self.window_start);
        if elapsed >= ROUND_TRIP_WINDOW {
            self.previous_window_min_ms = if elapsed >= 2 * ROUND_TRIP_WINDOW {
                rtt_ms
            } else {
                self.window_min_ms
            };
            self.window_min_ms = rtt_ms;
            self.window_start = now;
        } else {
            self.window_min_ms = self.window_min_ms.min(rtt_ms);
        }
    }

    fn minimum_ms(&self) -> f64 {
        self.window_min_ms.min(self.previous_window_min_ms)
    }
}

/// Counts received and lost packets until a window has enough of them: 100 packets, 20 packets
/// over 250 ms or with 10 lost, or 500 ms.
#[derive(Default)]
struct LossWindow {
    start: Option<Instant>,
    received: u32,
    lost: u32,
}

impl LossWindow {
    /// Returns received and lost counts and the duration of a completed window.
    fn add(&mut self, received: u32, lost: u32, now: Instant) -> Option<(u32, u32, Duration)> {
        let start = *self.start.get_or_insert(now);
        self.received += received;
        self.lost += lost;
        let total = self.received + self.lost;
        let elapsed = now - start;
        let complete = total >= 100
            || (total >= 20 && elapsed >= Duration::from_millis(250))
            || (total >= 20 && self.lost >= 10)
            || elapsed >= Duration::from_millis(500);
        if !complete {
            return None;
        }
        let counts = (self.received, self.lost, elapsed);
        *self = Self {
            start: Some(now),
            received: 0,
            lost: 0,
        };
        Some(counts)
    }
}

#[cfg(test)]
mod test {
    use std::collections::HashMap;

    use super::*;
    use crate::rtp_::TwccPacketId;

    fn ms(value: f64) -> Duration {
        Duration::from_secs_f64(value / 1000.0)
    }

    /// Sends packets into the estimator and reports them back in feedback.
    struct Sim {
        bwe: ScreenContentEstimator,
        start: Instant,
        next_seq: u64,
        sent: HashMap<u64, (Instant, usize)>,
    }

    impl Sim {
        fn new(initial_mbps: f64, desired_mbps: f64) -> Self {
            Self {
                bwe: ScreenContentEstimator::new(
                    Bitrate::from(initial_mbps * 1e6),
                    Bitrate::from(desired_mbps * 1e6),
                ),
                start: Instant::now(),
                next_seq: 0,
                sent: HashMap::new(),
            }
        }

        fn at(&self, time_ms: f64) -> Instant {
            self.start + ms(time_ms)
        }

        fn send(&mut self, time_ms: f64, size: usize) -> u64 {
            let seq = self.next_seq;
            self.next_seq += 1;
            let send = self.at(time_ms);
            self.bwe.on_packet_sent(size, send);
            self.sent.insert(seq, (send, size));
            seq
        }

        /// Feedback at `now_ms` for packets with their arrival, none for a lost packet.
        fn feedback(&mut self, now_ms: f64, packets: &[(u64, Option<f64>)]) {
            let now = self.at(now_ms);
            let records: Vec<_> = packets
                .iter()
                .map(|&(seq, arrival_ms)| {
                    let (send, size) = self.sent[&seq];
                    let arrival = arrival_ms.map(|arrival_ms| self.at(arrival_ms));
                    TwccSendRecord::test_new(TwccPacketId::new(seq), send, size, now, arrival)
                })
                .collect();
            self.bwe.update(records.iter(), now);
        }

        fn target_mbps(&self) -> f64 {
            self.bwe.target / 1e6
        }

        /// Clean 20 Mbps, 40 packets of 1250 bytes every 20 ms, for 5.2 s.
        fn ramp_to_desired(&mut self, time_ms: &mut f64, one_way_ms: f64) {
            for _ in 0..260 {
                let packets: Vec<_> = (0..40)
                    .map(|i| {
                        let send_ms = *time_ms + f64::from(i) * 0.5;
                        (self.send(send_ms, 1250), Some(send_ms + one_way_ms))
                    })
                    .collect();
                *time_ms += 20.0;
                self.feedback(*time_ms, &packets);
            }
        }
    }

    #[test]
    fn acknowledged_rate_from_sparse_feedback() {
        let mut sim = Sim::new(4.0, 25.0);
        let mut time_ms = 1000.0;
        for _ in 0..8 {
            let packets: Vec<_> = (0..50)
                .map(|_| {
                    let seq = sim.send(time_ms, 1250);
                    let arrival_ms = time_ms + 10.0;
                    time_ms += 5.0;
                    (seq, Some(arrival_ms))
                })
                .collect();
            sim.feedback(time_ms, &packets);
        }
        let acked_mbps = sim.bwe.acked_bps / 1e6;
        assert!((1.7..=2.3).contains(&acked_mbps), "acked {acked_mbps} Mbps");
    }

    #[test]
    fn overuse_cuts_and_recovery_grows() {
        let mut sim = Sim::new(4.0, 20.0);
        let start_mbps = sim.target_mbps();
        let mut time_ms = 1000.0;
        let mut delay_ms = 20.0;
        let mut round = |sim: &mut Sim, count: u32, arrival_spacing_ms: f64, gap_ms: f64| {
            let packets: Vec<_> = (0..count)
                .map(|_| {
                    let seq = sim.send(time_ms, 1200);
                    let arrival_ms = time_ms + delay_ms;
                    time_ms += 1.0;
                    delay_ms += arrival_spacing_ms - 1.0;
                    (seq, Some(arrival_ms))
                })
                .collect();
            time_ms += gap_ms;
            sim.feedback(time_ms, &packets);
        };

        for _ in 0..20 {
            round(&mut sim, 10, 1.0, 20.0);
        }
        let clean_mbps = sim.target_mbps();
        assert!(clean_mbps > start_mbps);

        // A 1.5 Mbps bottleneck: each packet queues 3 ms longer than the one before.
        for _ in 0..35 {
            round(&mut sim, 4, 4.0, 25.0);
        }
        let congested_mbps = sim.target_mbps();
        assert!(
            congested_mbps < clean_mbps * 0.7,
            "{congested_mbps} of {clean_mbps}"
        );
        assert!(congested_mbps < 2.2, "{congested_mbps}");

        for _ in 0..60 {
            round(&mut sim, 6, 1.0, 30.0);
        }
        assert!(sim.target_mbps() > congested_mbps * 1.4);
    }

    #[test]
    fn delay_jitter_on_an_idle_screen_keeps_the_estimate() {
        let mut sim = Sim::new(4.0, 20.0);
        let mut time_ms = 1000.0;
        for _ in 0..60 {
            let packets: Vec<_> = (0..12)
                .map(|i| {
                    let send_ms = time_ms + f64::from(i) * 0.8;
                    (sim.send(send_ms, 1200), Some(send_ms + 20.0))
                })
                .collect();
            time_ms += 50.0;
            sim.feedback(time_ms, &packets);
        }
        let peak_mbps = sim.target_mbps();
        assert!(peak_mbps >= 10.0, "{peak_mbps}");

        // A keepalive at about 96 kbps whose delay grows by 20 ms per packet, as when the
        // receiver's scheduling stalls.
        let mut delay_ms = 20.0;
        for _ in 0..25 {
            let seq = sim.send(time_ms, 1200);
            let arrival_ms = time_ms + delay_ms;
            delay_ms += 20.0;
            time_ms += 100.0;
            sim.feedback(time_ms, &[(seq, Some(arrival_ms))]);
        }
        assert!(sim.bwe.acked_bps < 500_000.0);
        assert!(sim.target_mbps() >= peak_mbps);
        assert!(!sim.bwe.had_overuse);
    }

    #[test]
    fn bunched_arrivals_on_a_semi_idle_screen_keep_the_estimate() {
        let mut sim = Sim::new(4.0, 25.0);
        let mut time_ms = 1000.0;
        let one_way_ms = 15.0;
        sim.ramp_to_desired(&mut time_ms, one_way_ms);
        assert_eq!(sim.target_mbps(), 25.0);

        // 1.2 Mbps, 6 packets every 50 ms. At times the receiver stalls for 200 to 350 ms and
        // then stamps everything sent meanwhile on wake-up. The link was idle between frames, so
        // the stall is a wake-up delay and builds no queue.
        let stalls = HashMap::from([
            (20, 200),
            (60, 280),
            (100, 350),
            (140, 250),
            (180, 320),
            (220, 350),
        ]);
        let mut lowest_mbps = sim.target_mbps();
        let mut highest_queue_ms: f64 = 0.0;
        let mut round = 0;
        while round < 250 {
            if let Some(&stall_ms) = stalls.get(&round) {
                let slots = stall_ms / 50;
                let stall_start_ms = time_ms;
                let sent: Vec<Vec<u64>> = (0..slots)
                    .map(|_| {
                        let seqs = (0..6)
                            .map(|i| sim.send(time_ms + f64::from(i), 1250))
                            .collect();
                        time_ms += 50.0;
                        seqs
                    })
                    .collect();
                let wake_ms = stall_start_ms + f64::from(stall_ms) + one_way_ms;
                for (slot, seqs) in sent.iter().enumerate() {
                    let slot_ms = wake_ms + slot as f64 * 2.0;
                    let packets: Vec<_> = seqs
                        .iter()
                        .enumerate()
                        .map(|(i, &seq)| (seq, Some(slot_ms + i as f64 * 0.25)))
                        .collect();
                    sim.feedback(time_ms + slot as f64 * 2.0, &packets);
                    highest_queue_ms = highest_queue_ms.max(sim.bwe.queue_ms());
                    lowest_mbps = lowest_mbps.min(sim.target_mbps());
                }
                round += slots;
                continue;
            }

            let packets: Vec<_> = (0..6)
                .map(|i| {
                    let send_ms = time_ms + f64::from(i);
                    (sim.send(send_ms, 1250), Some(send_ms + one_way_ms))
                })
                .collect();
            time_ms += 50.0;
            sim.feedback(time_ms, &packets);
            highest_queue_ms = highest_queue_ms.max(sim.bwe.queue_ms());
            lowest_mbps = lowest_mbps.min(sim.target_mbps());
            round += 1;
        }

        let sent_mbps = sim.bwe.sent.bps / 1e6;
        assert!((0.8..=1.8).contains(&sent_mbps), "sent {sent_mbps}");
        assert!(highest_queue_ms < 10.0, "queue {highest_queue_ms}");
        assert!(lowest_mbps >= 15.0, "lowest {lowest_mbps}");
        assert!(sim.target_mbps() >= 15.0);
    }

    #[test]
    fn a_slow_bottleneck_below_a_semi_idle_rate_backs_off() {
        backs_off_from_a_slow_bottleneck();
    }

    #[test]
    fn a_download_that_keeps_the_queue_full_leaves_bandwidth_to_the_stream() {
        let mut sim = Sim::new(4.0, 50.0);
        let mut time_ms = 1000.0;
        sim.ramp_to_desired(&mut time_ms, 5.0);

        // The download holds the queue between 70 and 110 ms for 30 s, whatever the stream
        // sends, and the stream uses its estimate up to 6 Mbps.
        let start_ms = time_ms;
        while time_ms < start_ms + 30_000.0 {
            let bps = (sim.bwe.target * 0.9).min(6_000_000.0);
            let count = (bps * 0.05 / 8.0 / 1200.0).ceil() as u32;
            let packets: Vec<_> = (0..count)
                .map(|i| {
                    let send_ms = time_ms + f64::from(i) * 50.0 / f64::from(count);
                    let phase = (send_ms - start_ms) / 700.0 * std::f64::consts::TAU;
                    let queue_ms = 90.0 + 20.0 * phase.sin();
                    (sim.send(send_ms, 1200), Some(send_ms + 5.0 + queue_ms))
                })
                .collect();
            time_ms += 50.0;
            sim.feedback(time_ms + 100.0, &packets);
        }
        assert!(sim.target_mbps() >= 4.0, "{}", sim.target_mbps());
    }

    #[test]
    fn a_queue_of_the_sender_is_not_foreign() {
        let sim = backs_off_from_a_slow_bottleneck();
        assert!(sim.bwe.foreign_queue.recognized_ms.is_none());
    }

    fn backs_off_from_a_slow_bottleneck() -> Sim {
        let mut sim = Sim::new(4.0, 25.0);
        let mut time_ms = 1000.0;
        let one_way_ms = 15.0;
        sim.ramp_to_desired(&mut time_ms, one_way_ms);

        // 2.04 Mbps into a lossless 2 Mbps queue for 15 s, so the queue grows 20 ms per second.
        let mut link_free_ms = time_ms;
        for _ in 0..375 {
            let packets: Vec<_> = (0..10)
                .map(|i| {
                    let send_ms = time_ms + f64::from(i) * 4.0;
                    let seq = sim.send(send_ms, 1020);
                    link_free_ms = link_free_ms.max(send_ms) + 4.08;
                    (seq, link_free_ms + one_way_ms)
                })
                .collect();
            time_ms += 40.0;
            let feedback_ms = packets.last().unwrap().1;
            let packets: Vec<_> = packets.iter().map(|&(seq, at)| (seq, Some(at))).collect();
            sim.feedback(feedback_ms, &packets);
        }
        assert!(sim.bwe.had_overuse);
        assert!(sim.target_mbps() <= 4.0, "{}", sim.target_mbps());
        sim
    }

    #[test]
    fn severe_congestion_cuts_by_the_delivered_rate() {
        let mut sim = Sim::new(4.0, 20.0);
        let mut time_ms = 1000.0;
        let mut arrival_ms = 1020.0;
        let mut next_delivered = 0;
        // 4.8 Mbps sent while the link delivers 300 kbps without loss.
        for _ in 0..18 {
            for _ in 0..32 {
                sim.send(time_ms, 1200);
                time_ms += 2.0;
            }
            let packets: Vec<_> = (0..2)
                .map(|_| {
                    let packet = (next_delivered, Some(arrival_ms));
                    next_delivered += 1;
                    arrival_ms += 32.0;
                    packet
                })
                .collect();
            sim.feedback(time_ms, &packets);
        }
        assert!(sim.bwe.sent.bps >= 4_000_000.0);
        assert!(sim.bwe.acked_bps > 0.0 && sim.bwe.acked_bps <= 400_000.0);
        assert!(sim.target_mbps() <= 0.5, "{}", sim.target_mbps());
        assert!(sim.bwe.had_overuse);
    }

    #[test]
    fn a_stall_of_the_receiving_link_cuts_by_the_rate_after_it() {
        // 15 Mbps of screen content on a 100 Mbps LAN with a 50 Mbps estimate. The receiver's
        // Wi-Fi then holds every packet for 900 ms, drops two of five and delivers the rest in a
        // burst. Feedback pauses with the stall, and the first report after it holds a single
        // packet.
        let lowest_mbps = lowest_target_through_a_receiver_stall(900.0, true);
        assert!(
            (6.0..20.0).contains(&lowest_mbps),
            "lowest {lowest_mbps} Mbps"
        );
    }

    #[test]
    fn a_short_hold_of_the_receiving_link_cuts_by_the_delivered_rate() {
        // The receiver's Wi-Fi holds every packet for 100 ms without loss, just below the
        // arrival gap the rate windows leave out. The queue rises above 75 ms, and the first
        // report after the hold holds a single packet. The path still delivers the 15 Mbps sent.
        let lowest_mbps = lowest_target_through_a_receiver_stall(100.0, false);
        assert!(lowest_mbps >= 10.0, "lowest {lowest_mbps} Mbps");
    }

    /// Sends 15 Mbps of screen content on a 100 Mbps LAN with a 50 Mbps estimate while the
    /// receiver's Wi-Fi holds every packet for `stall_ms` from 4 s and then delivers them in a
    /// burst, with two of five lost when `lossy`. Feedback pauses with the stall, and the first
    /// report after it holds a single packet. Returns the lowest target from the stall on.
    fn lowest_target_through_a_receiver_stall(stall_ms: f64, lossy: bool) -> f64 {
        let mut sim = Sim::new(50.0, 50.0);
        let (stall_start_ms, stall_end_ms) = (4000.0, 4000.0 + stall_ms);
        let packet_ms = 1200.0 * 8.0 / 100e6 * 1000.0;
        let mut link_free_ms = 0.0;
        let mut stalled = 0;
        let mut arrivals: Vec<Option<f64>> = Vec::new();
        let mut next_report = 0;
        let mut last_feedback_ms = 0.0;
        let mut lowest_mbps = f64::MAX;
        let mut reported_resume = false;
        let mut frame = 0;
        loop {
            let now_ms = 1000.0 + f64::from(frame) * 1000.0 / 60.0;
            if now_ms >= 7000.0 {
                break;
            }
            frame += 1;
            for i in 0..26 {
                let send_ms = now_ms + f64::from(i) * 0.1;
                let seq = sim.send(send_ms, 1200);
                assert_eq!(seq as usize, arrivals.len());
                let in_stall = (stall_start_ms..stall_end_ms).contains(&send_ms);
                if in_stall {
                    stalled += 1;
                    if lossy && stalled % 5 < 2 {
                        arrivals.push(None);
                        continue;
                    }
                }
                let ready_ms = if in_stall { stall_end_ms } else { send_ms };
                link_free_ms = f64::max(link_free_ms, ready_ms) + packet_ms;
                arrivals.push(Some(link_free_ms + 1.0));
            }

            let resumed = (next_report..arrivals.len())
                .find(|&seq| arrivals[seq].is_some_and(|at| at >= stall_end_ms && at <= now_ms));
            if let (false, Some(first)) = (reported_resume, resumed) {
                let packets: Vec<_> = (next_report..=first)
                    .map(|seq| (seq as u64, arrivals[seq].filter(|&at| at <= now_ms)))
                    .collect();
                sim.feedback(arrivals[first].unwrap() + 0.5, &packets);
                next_report = first + 1;
                reported_resume = true;
            }
            let newest_arrived = (next_report..arrivals.len())
                .rev()
                .find(|&seq| arrivals[seq].is_some_and(|at| at <= now_ms));
            if let (true, Some(newest)) = (now_ms - last_feedback_ms >= 50.0, newest_arrived) {
                let packets: Vec<_> = (next_report..=newest)
                    .map(|seq| (seq as u64, arrivals[seq].filter(|&at| at <= now_ms)))
                    .collect();
                sim.feedback(now_ms + 1.0, &packets);
                next_report = newest + 1;
                last_feedback_ms = now_ms;
            }
            if now_ms >= stall_start_ms {
                lowest_mbps = lowest_mbps.min(sim.target_mbps());
            }
        }
        lowest_mbps
    }

    #[test]
    fn wifi_power_save_on_a_quiet_screen_keeps_the_estimate() {
        // A quiet screen sends frames of 5 to 100 KB at random intervals of 30 to 300 ms, about
        // 1.5 Mbps, with a 50 Mbps estimate on a 100 Mbps LAN. The receiver's Wi-Fi sleeps after
        // 40 ms without traffic, and the access point then holds packets until the next beacon
        // every 204.8 ms. Nothing is lost, and the path delivers everything sent.
        let mut sim = Sim::new(50.0, 50.0);
        let mut time_ms = 1000.0;
        sim.ramp_to_desired(&mut time_ms, 1.0);
        let packet_ms = 1200.0 * 8.0 / 100e6 * 1000.0;
        let mut random: u64 = 7;
        let mut next_random = |range: f64| {
            random = random
                .wrapping_mul(6364136223846793005)
                .wrapping_add(1442695040888963407);
            (random >> 33) as f64 / f64::from(1u32 << 31) * range
        };
        let mut pending: Vec<(u64, f64)> = Vec::new();
        let mut link_free_ms = time_ms;
        let mut last_arrival_ms = time_ms;
        let mut next_frame_ms = time_ms;
        let mut next_feedback_ms = time_ms + 50.0;
        let mut lowest_mbps = f64::MAX;
        let end_ms = time_ms + 30_000.0;
        while time_ms < end_ms {
            if time_ms >= next_frame_ms {
                let packets = (5.0 + next_random(95.0)) as usize;
                for i in 0..packets {
                    let send_ms = time_ms + f64::from(i as u32) * 0.05;
                    let seq = sim.send(send_ms, 1200);
                    let ready_ms = send_ms + 1.0;
                    let asleep = ready_ms - last_arrival_ms > 40.0;
                    let wake_ms = if asleep {
                        (ready_ms / 204.8).ceil() * 204.8
                    } else {
                        ready_ms
                    };
                    link_free_ms = link_free_ms.max(wake_ms) + packet_ms;
                    last_arrival_ms = link_free_ms;
                    pending.push((seq, link_free_ms));
                }
                next_frame_ms = time_ms + 30.0 + next_random(270.0);
            }
            if time_ms >= next_feedback_ms {
                let (arrived, waiting): (Vec<_>, Vec<_>) =
                    pending.iter().partition(|&&(_, at)| at <= time_ms);
                pending = waiting;
                if !arrived.is_empty() {
                    let packets: Vec<_> =
                        arrived.iter().map(|&(seq, at)| (seq, Some(at))).collect();
                    sim.feedback(time_ms + 1.0, &packets);
                }
                next_feedback_ms = time_ms + 50.0;
                lowest_mbps = lowest_mbps.min(sim.target_mbps());
            }
            time_ms += 1.0;
        }
        assert!(lowest_mbps >= 20.0, "lowest {lowest_mbps} Mbps");
    }

    #[test]
    fn a_backlog_behind_a_waking_link_is_a_queue() {
        // After 500 ms without packets the screen sends 10 Mbps, one packet a millisecond, on a
        // 10 Mbps link with 10 ms one way. The link carries nothing for the first 300 ms of it
        // and then one packet a millisecond, so a backlog of 300 ms stays. Only the packets that
        // reached the link before it carried the first one may count as held for a wake-up.
        let mut sim = Sim::new(4.0, 25.0);
        let mut time_ms = 1000.0;
        sim.ramp_to_desired(&mut time_ms, 10.0);
        time_ms += 500.0;
        let resume_ms = time_ms;
        let mut link_free_ms = resume_ms + 300.0;
        let mut highest_queue_ms: f64 = 0.0;
        for _ in 0..20 {
            let packets: Vec<_> = (0..50)
                .map(|i| {
                    let send_ms = time_ms + f64::from(i);
                    link_free_ms = link_free_ms.max(send_ms + 10.0) + 1.0;
                    (sim.send(send_ms, 1250), Some(link_free_ms))
                })
                .collect();
            time_ms += 50.0;
            // Feedback reports what arrived, which ends 300 ms behind the sender.
            sim.feedback(time_ms + 310.0, &packets);
            highest_queue_ms = highest_queue_ms.max(sim.bwe.queue_ms());
        }
        assert!(highest_queue_ms >= 250.0, "queue {highest_queue_ms}");
    }

    #[test]
    fn a_deep_cut_climbs_back_while_delivery_keeps_up() {
        // 20 Mbps delivered on a path with 10 ms one way, then a cut from 30 to 4 Mbps. Frames
        // fill the estimate, and the path delivers them.
        let mut sim = Sim::new(20.0, 50.0);
        let mut time_ms = 1000.0;
        sim.ramp_to_desired(&mut time_ms, 10.0);
        sim.bwe.delay_target = 4e6;
        sim.bwe.target = 30e6;
        sim.bwe.had_overuse = true;
        sim.bwe.rate_state = RateState::Decrease;
        sim.bwe.last_decrease = Some(sim.at(time_ms));
        sim.bwe.update_target(sim.at(time_ms));
        assert_eq!(sim.bwe.deep_cut.unwrap().delivered_bps, sim.bwe.acked_bps);

        let cut_ms = time_ms;
        let mut climbed_ms = None;
        let mut highest_mbps: f64 = 0.0;
        while time_ms < cut_ms + 4000.0 {
            let packets = (sim.bwe.target / 8.0 * 0.020 / 1250.0) as u32;
            let sent: Vec<_> = (0..packets)
                .map(|i| {
                    let send_ms = time_ms + f64::from(i) * 0.4;
                    (sim.send(send_ms, 1250), Some(send_ms + 10.0))
                })
                .collect();
            time_ms += 20.0;
            sim.feedback(time_ms, &sent);
            if sim.target_mbps() >= 16.5 && climbed_ms.is_none() {
                climbed_ms = Some(time_ms - cut_ms);
            }
            highest_mbps = highest_mbps.max(sim.target_mbps());
        }
        // Growth at 2 and then 1.65 times per second would need about 3 s.
        let climbed_ms = climbed_ms.unwrap();
        assert!(climbed_ms <= 1500.0, "{climbed_ms} ms");
        // Close to the delivered rate the estimate grows additively.
        assert!(highest_mbps <= 17.5, "{highest_mbps} Mbps");
    }

    #[test]
    fn a_slowly_growing_queue_is_no_route_change() {
        // The link stays busy, packets sent every 10 ms leave it every 10.4 ms, and the queue
        // grows by 200 ms over 5 s.
        let mut sim = Sim::new(4.0, 20.0);
        let mut time_ms = 1000.0;
        let mut arrival_ms = 1020.0;
        for _ in 0..=500 {
            let seq = sim.send(time_ms, 1200);
            sim.feedback(time_ms, &[(seq, Some(arrival_ms))]);
            time_ms += 10.0;
            arrival_ms += 10.4;
        }
        assert!(sim.bwe.queue_ms() >= 180.0, "{}", sim.bwe.queue_ms());
    }

    #[test]
    fn a_longer_route_resets_the_delay_baseline() {
        let mut sim = Sim::new(4.0, 20.0);
        let mut time_ms = 1000.0;
        for round in 0..19 {
            let jitter_ms = if round % 2 == 1 { 1.0 } else { -1.0 };
            let one_way_ms = if round == 0 { 20.0 } else { 100.0 + jitter_ms };
            let seq = sim.send(time_ms, 1200);
            sim.feedback(time_ms, &[(seq, Some(time_ms + one_way_ms))]);
            time_ms += 50.0;
        }
        assert!(sim.bwe.queue_ms() <= 5.0, "{}", sim.bwe.queue_ms());
    }

    #[test]
    fn a_short_round_trip_before_feedback_raises_the_start() {
        let mut sim = Sim::new(4.0, 25.0);
        let now = sim.start;
        sim.bwe.on_round_trip(ms(45.0), now);
        sim.bwe.on_round_trip(ms(20.0), now);
        assert_eq!(sim.target_mbps(), 4.0);
        sim.bwe.on_round_trip(ms(15.0), now);
        assert_eq!(sim.target_mbps(), 10.0);
        sim.bwe.on_round_trip(ms(2.5), now);
        assert_eq!(sim.target_mbps(), 12.0);

        let mut sim = Sim::new(4.0, 60.0);
        sim.bwe.on_round_trip(ms(2.5), now);
        assert_eq!(sim.target_mbps(), 18.0);

        let mut sim = Sim::new(4.0, 8.0);
        sim.bwe.on_round_trip(ms(1.2), now);
        assert_eq!(sim.target_mbps(), 8.0);

        let mut sim = Sim::new(4.0, 25.0);
        let mut time_ms = 1000.0;
        for _ in 0..3 {
            let packets: Vec<_> = (0..10)
                .map(|i| {
                    let send_ms = time_ms + f64::from(i);
                    (sim.send(send_ms, 1200), Some(send_ms + 1.0))
                })
                .collect();
            time_ms += 20.0;
            sim.feedback(time_ms, &packets);
        }
        let before = sim.target_mbps();
        sim.bwe.on_round_trip(ms(1.0), sim.at(time_ms));
        assert_eq!(sim.target_mbps(), before);
    }

    #[test]
    fn the_minimum_round_trip_follows_a_path_change() {
        let mut sim = Sim::new(4.0, 60.0);
        sim.bwe.on_round_trip(ms(5.0), sim.at(0.0));
        assert_eq!(sim.target_mbps(), 18.0);
        let mut second_ms = 1000.0;
        for _ in 0..14 {
            sim.bwe.on_round_trip(ms(120.0), sim.at(second_ms));
            for burst in 0..20 {
                let send_ms = second_ms + f64::from(burst) * 50.0;
                let packets: Vec<_> = (0..8)
                    .map(|i| {
                        let seq = sim.send(send_ms + f64::from(i) * 0.4, 1200);
                        (seq, Some(send_ms + 60.0 + f64::from(i) * 0.5))
                    })
                    .collect();
                sim.feedback(send_ms + 120.0, &packets);
            }
            second_ms += 1000.0;
        }
        let round_trip = sim.bwe.round_trip.as_ref().unwrap();
        assert!(round_trip.minimum_ms() >= 100.0);
        assert!(sim.target_mbps() <= 24.0);
    }

    #[test]
    fn pacing_follows_the_estimator_state() {
        let mut bwe = ScreenContentEstimator::new(Bitrate::mbps(4), Bitrate::mbps(50));
        // 2.5 times the estimate, with LAN bursts of up to 256 KiB.
        assert_eq!(bwe.pacing(), (Bitrate::mbps(10), DataSize::bytes(262_144)));

        // From a 15 ms round trip, bursts stay at 12 KiB.
        bwe.on_round_trip(ms(20.0), Instant::now());
        assert_eq!(bwe.pacing(), (Bitrate::mbps(10), DataSize::bytes(12_288)));

        // After a cut, 1.75 times the estimate.
        bwe.had_overuse = true;
        assert_eq!(bwe.pacing(), (Bitrate::mbps(7), DataSize::bytes(12_288)));

        // During a cut, 1.25 times the estimate and bursts of 60 ms of it, at most 24 KiB.
        bwe.rate_state = RateState::Decrease;
        assert_eq!(bwe.pacing(), (Bitrate::mbps(5), DataSize::bytes(24_576)));

        // A learned burst limit holds after the cut, with the pacing of a cut.
        bwe.rate_state = RateState::Increase;
        bwe.shallow_queue = Some(ShallowQueue {
            burst_bytes: 4000.0,
            delivered_bps: 4e6,
            loaded_at: Instant::now(),
            clean: Duration::ZERO,
        });
        assert_eq!(bwe.pacing(), (Bitrate::mbps(5), DataSize::bytes(4000)));

        // It leaves at least 5 ms of the pacing rate.
        bwe.shallow_queue.as_mut().unwrap().burst_bytes = 2400.0;
        assert_eq!(bwe.pacing(), (Bitrate::mbps(5), DataSize::bytes(3125)));
    }

    #[test]
    fn a_shallow_loss_cut_keeps_the_pacer_draining() {
        let mut sim = Sim::new(8.0, 20.0);
        // 30 missing packets in the second report. Over both reports, 8.2 Mbps arrive.
        for batch in 0..2 {
            let at = 1000.0 + f64::from(batch) * 50.0;
            let packets: Vec<_> = (0..50)
                .map(|i| {
                    let send = at + f64::from(i);
                    let arrived = batch == 0 || i % 5 >= 3;
                    (sim.send(send, 1250), arrived.then_some(send + 5.0))
                })
                .collect();
            sim.feedback(at + 55.0, &packets);
        }
        let queue = sim.bwe.shallow_queue.unwrap();
        assert_eq!(queue.delivered_bps, sim.bwe.acked_bps);
        assert!((8.1e6..8.2e6).contains(&queue.delivered_bps));
        assert_eq!(
            sim.bwe.pacing().0,
            Bitrate::from(1.08 * queue.delivered_bps)
        );

        // If another cut has lowered the estimate, the old sample must not
        // overrun the new capacity.
        sim.bwe.target = 2e6;
        assert_eq!(sim.bwe.pacing().0, Bitrate::kbps(3500));
    }

    #[test]
    fn loss_before_the_first_rate_sample_still_limits_bursts() {
        let mut sim = Sim::new(4.0, 20.0);
        let packets: Vec<_> = (0..100)
            .map(|i| (sim.send(0.0, 1200), (i % 5 != 0).then_some(10.0)))
            .collect();
        sim.feedback(20.0, &packets);
        let queue = sim.bwe.shallow_queue.unwrap();
        assert_eq!(queue.delivered_bps, 0.0);
        assert!(sim.bwe.pacing().1.as_bytes_f64() <= queue.burst_bytes);
        let after_cut = sim.target_mbps();
        let seq = sim.send(500.0, 1200);
        sim.feedback(520.0, &[(seq, Some(510.0))]);
        assert!(sim.target_mbps() >= after_cut);
    }

    #[test]
    fn a_burst_on_a_slow_path_can_drain_during_recovery() {
        let mut sim = Sim::new(1.5, 20.0);
        sim.bwe.shallow_queue = Some(ShallowQueue {
            burst_bytes: 6144.0,
            delivered_bps: 1.5e6,
            loaded_at: sim.at(1000.0),
            clean: Duration::ZERO,
        });
        let mut now_ms = 1000.0;
        let mut report = |sim: &mut Sim, delay_ms| {
            let packets: Vec<_> = (0..40)
                .map(|i| {
                    let send = now_ms + f64::from(i) * 6.25;
                    (sim.send(send, 1200), Some(send + delay_ms))
                })
                .collect();
            sim.feedback(now_ms + 300.0, &packets);
            now_ms += 250.0;
        };
        report(&mut sim, 5.0);
        // 6 KiB at 1.5 Mbps takes 33 ms. The queue is within that burst.
        report(&mut sim, 30.0);
        assert_eq!(sim.bwe.shallow_queue.unwrap().clean, ms(250.0));
        report(&mut sim, 50.0);
        assert_eq!(sim.bwe.shallow_queue.unwrap().clean, Duration::ZERO);
    }

    #[test]
    fn loss_just_after_idle_uses_the_rate_of_the_burst() {
        let mut sim = Sim::new(3.0, 20.0);
        for i in 0..8 {
            let at = 250.0 * f64::from(i);
            let seq = sim.send(at, 500);
            sim.feedback(at + 10.0, &[(seq, Some(at + 5.0))]);
        }
        assert!(sim.bwe.was_idle);

        // A 4 Mbps burst fills the short window but the smoothed rate still
        // includes the idle screen when loss is reported.
        for batch in 0..4 {
            let at = 1810.0 + f64::from(batch) * 50.0;
            let packets: Vec<_> = (0..25)
                .map(|i| {
                    let send = at + f64::from(i) * 2.0;
                    let arrived = batch != 3 || i >= 11;
                    (sim.send(send, 1000), arrived.then_some(send + 5.0))
                })
                .collect();
            sim.feedback(at + 55.0, &packets);
        }
        let queue = sim.bwe.shallow_queue.unwrap();
        assert!(sim.bwe.fast_acked_bps > sim.bwe.acked_bps);
        assert_eq!(queue.delivered_bps, sim.bwe.fast_acked_bps);
    }

    #[test]
    fn moderate_loss_pauses_a_probe_while_delivery_keeps_up() {
        let mut sim = Sim::new(4.0, 20.0);
        sim.bwe.shallow_queue = Some(ShallowQueue {
            burst_bytes: 4000.0,
            delivered_bps: 4e6,
            loaded_at: sim.at(1000.0),
            clean: ms(500.0),
        });
        sim.bwe.acked_bps = 4e6;
        sim.bwe.sent.bps = 4.2e6;
        sim.bwe.update_loss_target(97, 3, sim.at(0.0));
        assert_eq!(sim.bwe.shallow_queue.unwrap().clean, ms(500.0));
        sim.bwe.update_loss_target(100, 0, sim.at(150.0));
        assert_eq!(sim.bwe.shallow_queue.unwrap().clean, ms(650.0));
        sim.bwe.sent.bps = 5e6;
        sim.bwe.update_loss_target(97, 3, sim.at(300.0));
        assert_eq!(sim.bwe.shallow_queue.unwrap().clean, Duration::ZERO);
    }

    #[test]
    fn loss_while_the_sender_stays_below_the_estimate_keeps_the_estimate() {
        let mut sim = Sim::new(20.0, 50.0);
        let mut now_ms = 0.0;
        // A screen that sends 2 Mbps, a tenth of the estimate, over a fast path.
        let mut report = |sim: &mut Sim, lost_every: Option<u32>| {
            let packets: Vec<_> = (0..50)
                .map(|i| {
                    let send = now_ms + f64::from(i) * 5.0;
                    let arrived = lost_every.is_none_or(|every| i % every != 0);
                    (sim.send(send, 1250), arrived.then_some(send + 3.0))
                })
                .collect();
            now_ms += 250.0;
            sim.feedback(now_ms + 5.0, &packets);
        };
        for _ in 0..8 {
            report(&mut sim, None);
        }
        let before_loss = sim.target_mbps();

        // A quarter of a report lost without a queue, as on a radio link.
        report(&mut sim, Some(4));
        let queue = sim.bwe.shallow_queue.unwrap();
        assert_eq!(queue.delivered_bps, 0.0);
        // The cut follows the loss rate from the estimate, not from the 2 Mbps the screen sent.
        assert!(sim.target_mbps() >= 0.85 * before_loss);

        // Clean feedback from the same small screen keeps the burst limit and leaves the
        // estimate where the cut put it.
        for _ in 0..10 {
            report(&mut sim, None);
        }
        assert!(sim.bwe.shallow_queue.is_some());
        assert!(sim.target_mbps() >= 0.85 * before_loss);
    }

    #[test]
    fn a_quiet_screen_recovers_from_loss_at_the_floor() {
        let mut sim = Sim::new(4.0, 50.0);
        let mut now_ms = 1000.0;
        // Motion that fills the estimate while a VPN tunnel stalls and drops half of it.
        for _ in 0..40 {
            let packets = (sim.bwe.target * 0.25 / 8.0 / 1250.0).ceil().max(20.0);
            let packets: Vec<_> = (0..packets as u32)
                .map(|i| {
                    let send = now_ms + f64::from(i) * 250.0 / packets;
                    let arrived = i % 2 == 0;
                    (sim.send(send, 1250), arrived.then_some(send + 20.0))
                })
                .collect();
            now_ms += 250.0;
            sim.feedback(now_ms + 20.0, &packets);
        }
        assert!(sim.target_mbps() <= 0.5, "{}", sim.target_mbps());
        assert!(sim.bwe.shallow_queue.unwrap().delivered_bps > 0.0);

        // The path is clean again, and the still screen sends 100 kbps.
        for _ in 0..100 {
            let seq = sim.send(now_ms, 1250);
            sim.feedback(now_ms + 40.0, &[(seq, Some(now_ms + 20.0))]);
            now_ms += 100.0;
        }
        assert!(sim.target_mbps() >= 1.7, "{}", sim.target_mbps());
        // The next motion still starts with small bursts.
        assert!(sim.bwe.shallow_queue.is_some());

        // Motion that gets through ends the hold.
        sim.ramp_to_desired(&mut now_ms, 20.0);
        assert!(sim.bwe.shallow_queue.is_none());
        assert!(sim.target_mbps() >= 5.0, "{}", sim.target_mbps());
    }

    #[test]
    fn a_shallow_queue_recovers_only_when_more_traffic_gets_through() {
        let mut sim = Sim::new(4.0, 20.0);
        sim.bwe.shallow_queue = Some(ShallowQueue {
            burst_bytes: 4000.0,
            delivered_bps: 4e6,
            loaded_at: sim.at(1000.0),
            clean: Duration::ZERO,
        });
        let mut now_ms = 1000.0;
        // Sparse updates on an idle screen cannot establish more capacity within 5 s.
        for _ in 0..6 {
            let seq = sim.send(now_ms, 1200);
            sim.feedback(now_ms + 10.0, &[(seq, Some(now_ms + 5.0))]);
            now_ms += 500.0;
        }
        let queue = sim.bwe.shallow_queue.unwrap();
        assert_eq!(queue.growth_limit(), 3.6e6);
        assert_eq!(sim.bwe.pacing().1, DataSize::bytes(4000));

        // Sending at the previously delivered rate allows a small probe.
        // It doesn't justify a return to full bursts.
        for _ in 0..16 {
            let packets: Vec<_> = (0..100)
                .map(|i| {
                    let send = now_ms + f64::from(i) * 2.5;
                    (sim.send(send, 1250), Some(send + 5.0))
                })
                .collect();
            now_ms += 250.0;
            sim.feedback(now_ms + 5.0, &packets);
        }
        assert!((4.3..=4.4).contains(&sim.target_mbps()));
        assert!(sim.bwe.shallow_queue.is_some());

        // Traffic on the faster path restores normal growth and pacing.
        sim.ramp_to_desired(&mut now_ms, 5.0);
        assert!(sim.bwe.shallow_queue.is_none());
        assert_eq!(sim.target_mbps(), 20.0);
        assert_eq!(sim.bwe.pacing().0, Bitrate::mbps(50));
    }

    /// Sequence numbers with their arrival, none for a lost packet.
    type Report = Vec<(u64, Option<f64>)>;

    struct LinkResult {
        first_phase_end_mbps: f64,
        second_phase_end_mbps: f64,
        second_phase_lost: u32,
        burst_limit: Option<f64>,
    }

    /// Video at 60 frames per second through a queue of `capacity_mbps` that drops packets
    /// waiting longer than `queue_limit_ms`, with feedback every 50 ms.
    fn run_link(
        rtt_ms: f64,
        capacity_mbps: f64,
        queue_limit_ms: f64,
        desired_mbps: f64,
        phases: [(f64, f64); 2],
    ) -> LinkResult {
        let mut sim = Sim::new(4.0, desired_mbps);
        sim.bwe.on_round_trip(ms(rtt_ms), sim.at(0.0));
        let frame_ms = 1000.0 / 60.0;
        let one_way_ms = rtt_ms / 2.0;
        let first_phase_frames = (phases[0].0 * 60.0) as u32;
        let frames = first_phase_frames + (phases[1].0 * 60.0) as u32;

        let mut now_ms = 1000.0;
        let mut queue_free_ms = now_ms;
        let mut credit_bytes = 0.0;
        let mut arrivals: HashMap<u64, Option<f64>> = HashMap::new();
        let mut next_report = 0;
        let mut last_feedback_ms = now_ms;
        let mut in_flight: VecDeque<(f64, Report)> = VecDeque::new();
        let mut result = LinkResult {
            first_phase_end_mbps: 0.0,
            second_phase_end_mbps: 0.0,
            second_phase_lost: 0,
            burst_limit: None,
        };

        for frame in 0..frames {
            now_ms += frame_ms;
            while in_flight.front().is_some_and(|(at, _)| *at <= now_ms) {
                let (at, packets) = in_flight.pop_front().unwrap();
                sim.feedback(at, &packets);
            }

            let second_phase = frame >= first_phase_frames;
            let demand_bps = if second_phase {
                phases[1].1
            } else {
                phases[0].1
            } * 1e6;
            credit_bytes += demand_bps.min(sim.bwe.target) * frame_ms / 1000.0 / 8.0;
            let mut frame_bytes = credit_bytes.floor() as usize;
            credit_bytes -= frame_bytes as f64;
            let packets = frame_bytes.div_ceil(1200);
            for k in 0..packets {
                let size = frame_bytes.min(1200);
                frame_bytes -= size;
                let send_ms = now_ms + k as f64 * 4.0 / packets as f64;
                let seq = sim.send(send_ms, size);
                queue_free_ms = queue_free_ms.max(send_ms);
                let serialize_ms = (size as f64 * 8.0 / (capacity_mbps * 1e6) * 1000.0).max(0.001);
                if queue_free_ms - send_ms + serialize_ms > queue_limit_ms {
                    arrivals.insert(seq, None);
                    if second_phase {
                        result.second_phase_lost += 1;
                    }
                    continue;
                }
                queue_free_ms += serialize_ms;
                arrivals.insert(seq, Some(queue_free_ms + one_way_ms));
            }

            if frame + 1 == first_phase_frames {
                result.first_phase_end_mbps = sim.target_mbps();
            }

            let arrived_by_now = |seq: &u64| arrivals[seq].is_some_and(|at| at <= now_ms);
            let newest_arrived = (next_report..sim.next_seq).rev().find(arrived_by_now);
            if let (true, Some(newest)) = (now_ms - last_feedback_ms >= 50.0, newest_arrived) {
                let packets = (next_report..=newest)
                    .map(|seq| (seq, arrivals[&seq].filter(|&at| at <= now_ms)))
                    .collect();
                in_flight.push_back((now_ms + one_way_ms, packets));
                next_report = newest + 1;
                last_feedback_ms = now_ms;
            }
        }
        result.second_phase_end_mbps = sim.target_mbps();
        result.burst_limit = sim.bwe.shallow_queue.map(|queue| queue.burst_bytes);
        result
    }

    #[test]
    fn a_shallow_queue_limits_bursts_and_the_estimate() {
        // 10 ms round trip, 8 Mbps with 16 ms of buffer, and video that fills any estimate.
        let result = run_link(10.0, 8.0, 16.0, 50.0, [(5.0, 50.0), (10.0, 50.0)]);
        assert!(
            result.second_phase_end_mbps <= 9.0,
            "{}",
            result.second_phase_end_mbps
        );
        assert!(result.burst_limit.is_some());

        // A deep buffer of 300 ms leaves the bursts alone.
        let result = run_link(10.0, 8.0, 300.0, 50.0, [(5.0, 50.0), (10.0, 50.0)]);
        assert_eq!(result.burst_limit, None);
    }

    #[test]
    fn a_long_path_survives_a_burst_after_an_app_limited_phase() {
        // 107 ms round trip, 22 Mbps, 150 ms of buffer: 10 s at 12 Mbps, then 60 Mbps for 5 s.
        let result = run_link(107.0, 22.0, 150.0, 60.0, [(10.0, 12.0), (5.0, 60.0)]);
        assert!(
            result.first_phase_end_mbps <= 27.0,
            "{}",
            result.first_phase_end_mbps
        );

        // Whether the delay trend fires one report before or after the queue overflows decides
        // the loss of a single path, so the loss counts over round trips from 95 to 119 ms and
        // capacities from 18 to 25 Mbps, at most 32 packets per path on average.
        let mut lost = 0;
        for rtt_ms in [95.0, 101.0, 107.0, 113.0, 119.0] {
            for capacity_mbps in [18.0, 20.0, 21.0, 22.0, 23.0, 25.0] {
                let phases = [(10.0, 12.0), (5.0, 60.0)];
                lost += run_link(rtt_ms, capacity_mbps, 150.0, 60.0, phases).second_phase_lost;
            }
        }
        assert!(lost <= 30 * 32, "{lost}");

        // The same path with 50 Mbps grows when the video needs it.
        let result = run_link(107.0, 50.0, 150.0, 60.0, [(5.0, 12.0), (5.0, 45.0)]);
        assert!(
            result.second_phase_end_mbps >= 35.0,
            "{}",
            result.second_phase_end_mbps
        );
    }

    #[test]
    fn a_lan_ramps_fast() {
        let result = run_link(5.0, 100.0, 150.0, 60.0, [(4.0, 12.0), (3.0, 60.0)]);
        assert!(
            result.first_phase_end_mbps >= 45.0,
            "{}",
            result.first_phase_end_mbps
        );
        assert!(
            result.second_phase_end_mbps >= 50.0,
            "{}",
            result.second_phase_end_mbps
        );
    }
}
