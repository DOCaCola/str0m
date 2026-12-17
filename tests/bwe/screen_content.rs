//! The estimator tuned for screen content through a whole session.

use std::time::Duration;

use netem::{Bitrate, DataSize, NetemConfig};
use str0m::RtcError;

use crate::common::{BweTestContext, Step, connect_with_screen_content_bwe};
use crate::common::{init_crypto_default, init_log};

#[test]
fn screen_content_estimate_survives_a_still_screen() -> Result<(), RtcError> {
    init_log();
    init_crypto_default();

    let plan = vec![
        Step::Conditions {
            description: "Wi-Fi-like LAN path",
            config: NetemConfig::new()
                .latency(Duration::from_millis(3))
                .jitter(Duration::from_millis(5))
                .link(Bitrate::mbps(50), DataSize::kbytes(300))
                .seed(42),
        },
        // The harness sends one packet per step, which limits it to about 1.8 Mbps.
        Step::Media {
            description: "Motion at 1.8 Mbps",
            desired_bitrate: Bitrate::mbps(20),
            media_send_rate: Bitrate::kbps(1800),
        },
        Step::Run {
            description: "Grow toward the desired bitrate",
            duration: Duration::from_secs(5),
        },
        Step::Check {
            description: "Grown to four times the acknowledged rate plus 2 Mbps",
            at_least: Bitrate::mbps(9),
        },
        Step::Media {
            description: "A still screen at 300 kbps",
            desired_bitrate: Bitrate::mbps(20),
            media_send_rate: Bitrate::kbps(300),
        },
        Step::Run {
            description: "Stay still",
            duration: Duration::from_secs(15),
        },
        Step::Check {
            description: "The estimate held",
            at_least: Bitrate::mbps(9),
        },
    ];

    let (mut l, mut r) = connect_with_screen_content_bwe(Bitrate::mbps(4), Bitrate::mbps(20));
    let mut ctx = BweTestContext::new(&mut l, &mut r);
    ctx.run_plan(&mut l, &mut r, &plan)?;

    Ok(())
}
