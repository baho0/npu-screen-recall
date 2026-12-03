use std::time::Duration;

use futures_util::StreamExt;
use recall_core::config::{PowerConfig, WatcherConfig};
use tokio::sync::watch;
use tracing::{debug, info, warn};
use wayland_client::protocol::{wl_registry, wl_seat};
use wayland_client::{Connection as WlConnection, Dispatch, QueueHandle};
use wayland_protocols::ext::idle_notify::v1::client::{
    ext_idle_notification_v1, ext_idle_notifier_v1,
};
use zbus::Connection;

/// Live system power, screen lock, and user idle state.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PowerIdleState {
    pub on_battery: bool,
    pub battery_percent: u8,
    pub screen_locked: bool,
    pub user_idle: bool,
}

impl Default for PowerIdleState {
    fn default() -> Self {
        Self {
            on_battery: false,
            battery_percent: 100,
            screen_locked: false,
            user_idle: false,
        }
    }
}

impl PowerIdleState {
    pub fn should_pause(&self, power_cfg: &PowerConfig) -> bool {
        if self.screen_locked || self.user_idle {
            return true;
        }
        if self.on_battery {
            if power_cfg.pause_on_battery {
                return true;
            }
            if self.battery_percent < power_cfg.min_battery_percent {
                return true;
            }
        }
        false
    }

    pub fn effective_debounce(&self, watcher_cfg: &WatcherConfig, power_cfg: &PowerConfig) -> Duration {
        let base = watcher_cfg.debounce_ms as f64;
        let ms = if self.on_battery && power_cfg.battery_debounce_multiplier > 1.0 {
            (base * power_cfg.battery_debounce_multiplier).round() as u64
        } else {
            watcher_cfg.debounce_ms
        };
        Duration::from_millis(ms.max(100))
    }
}

/// Spawns event-driven monitors for:
/// - UPower (battery status & percentage on System D-Bus)
/// - Freedesktop/KDE ScreenSaver (`ActiveChanged` on Session D-Bus)
/// - systemd-logind (`Lock`/`Unlock` on System D-Bus)
/// - Wayland `ext-idle-notify-v1` (zero-polling compositor idle events)
pub fn spawn_power_idle_monitor(idle_timeout_secs: u64) -> watch::Receiver<PowerIdleState> {
    let (tx, rx) = watch::channel(PowerIdleState::default());

    // 1. UPower battery monitor (System Bus)
    {
        let tx = tx.clone();
        tokio::spawn(async move {
            if let Err(e) = monitor_upower(tx).await {
                warn!(error = %e, "UPower D-Bus monitor unavailable (assuming AC power)");
            }
        });
    }

    // 2. ScreenSaver lock monitor (Session Bus — KDE Plasma, GNOME, swaylock portals)
    {
        let tx = tx.clone();
        tokio::spawn(async move {
            if let Err(e) = monitor_screensaver(tx).await {
                debug!(error = %e, "Session ScreenSaver D-Bus monitor unavailable");
            }
        });
    }

    // 3. systemd-logind session lock monitor (System Bus)
    {
        let tx = tx.clone();
        tokio::spawn(async move {
            if let Err(e) = monitor_logind_lock(tx).await {
                debug!(error = %e, "login1 D-Bus lock monitor unavailable");
            }
        });
    }

    // 4. Wayland ext-idle-notify-v1 (supported by KWin 6, Hyprland, Sway)
    if idle_timeout_secs > 0 {
        let tx = tx.clone();
        std::thread::Builder::new()
            .name("wayland-idle-notify".into())
            .spawn(move || {
                if let Err(e) = run_wayland_idle_loop(idle_timeout_secs * 1000, tx) {
                    warn!(error = %e, "Wayland ext-idle-notify-v1 unavailable");
                }
            })
            .ok();
    }

    rx
}

async fn monitor_upower(tx: watch::Sender<PowerIdleState>) -> anyhow::Result<()> {
    let conn = Connection::system().await?;

    let upower = zbus::Proxy::new(
        &conn,
        "org.freedesktop.UPower",
        "/org/freedesktop/UPower",
        "org.freedesktop.UPower",
    )
    .await?;

    let display_dev = zbus::Proxy::new(
        &conn,
        "org.freedesktop.UPower",
        "/org/freedesktop/UPower/devices/DisplayDevice",
        "org.freedesktop.UPower.Device",
    )
    .await?;

    if let Ok(on_bat) = upower.get_property::<bool>("OnBattery").await {
        tx.send_modify(|s| s.on_battery = on_bat);
    }
    if let Ok(pct) = display_dev.get_property::<f64>("Percentage").await {
        tx.send_modify(|s| s.battery_percent = pct.round().clamp(0.0, 100.0) as u8);
    }

    info!(
        on_battery = tx.borrow().on_battery,
        battery_percent = tx.borrow().battery_percent,
        "UPower D-Bus monitor attached"
    );

    let mut on_bat_stream = upower.receive_property_changed::<bool>("OnBattery").await;
    let mut pct_stream = display_dev
        .receive_property_changed::<f64>("Percentage")
        .await;

    loop {
        tokio::select! {
            Some(change) = on_bat_stream.next() => {
                if let Ok(val) = change.get().await {
                    debug!(on_battery = val, "UPower OnBattery changed");
                    tx.send_modify(|s| s.on_battery = val);
                }
            }
            Some(change) = pct_stream.next() => {
                if let Ok(val) = change.get().await {
                    let pct = val.round().clamp(0.0, 100.0) as u8;
                    debug!(battery_percent = pct, "UPower battery percentage changed");
                    tx.send_modify(|s| s.battery_percent = pct);
                }
            }
            else => break,
        }
    }

    Ok(())
}

async fn monitor_screensaver(tx: watch::Sender<PowerIdleState>) -> anyhow::Result<()> {
    let conn = Connection::session().await?;
    let proxy = zbus::Proxy::new(
        &conn,
        "org.freedesktop.ScreenSaver",
        "/ScreenSaver",
        "org.freedesktop.ScreenSaver",
    )
    .await?;

    if let Ok(active) = proxy.call::<_, _, bool>("GetActive", &()).await {
        tx.send_modify(|s| s.screen_locked = active);
    }

    let mut stream = proxy.receive_signal("ActiveChanged").await?;
    info!("Session ScreenSaver lock monitor attached");

    while let Some(msg) = stream.next().await {
        if let Ok(locked) = msg.body().deserialize::<bool>() {
            info!(screen_locked = locked, "ScreenSaver lock state changed");
            tx.send_modify(|s| s.screen_locked = locked);
        }
    }

    Ok(())
}

async fn monitor_logind_lock(tx: watch::Sender<PowerIdleState>) -> anyhow::Result<()> {
    let conn = Connection::system().await?;
    let session_id = std::env::var("XDG_SESSION_ID").unwrap_or_else(|_| "auto".to_string());

    let manager = zbus::Proxy::new(
        &conn,
        "org.freedesktop.login1",
        "/org/freedesktop/login1",
        "org.freedesktop.login1.Manager",
    )
    .await?;

    let session_path: zbus::zvariant::OwnedObjectPath =
        manager.call("GetSession", &(session_id.as_str(),)).await?;

    let session = zbus::Proxy::new(
        &conn,
        "org.freedesktop.login1",
        session_path,
        "org.freedesktop.login1.Session",
    )
    .await?;

    if let Ok(locked) = session.get_property::<bool>("LockedHint").await {
        tx.send_modify(|s| s.screen_locked = locked);
    }

    let mut locked_hint_stream = session
        .receive_property_changed::<bool>("LockedHint")
        .await;
    let mut lock_sig = session.receive_signal("Lock").await?;
    let mut unlock_sig = session.receive_signal("Unlock").await?;

    info!("systemd-logind session lock monitor attached");

    loop {
        tokio::select! {
            Some(change) = locked_hint_stream.next() => {
                if let Ok(locked) = change.get().await {
                    debug!(screen_locked = locked, "login1 LockedHint changed");
                    tx.send_modify(|s| s.screen_locked = locked);
                }
            }
            Some(_) = lock_sig.next() => {
                info!("login1 Lock signal received");
                tx.send_modify(|s| s.screen_locked = true);
            }
            Some(_) = unlock_sig.next() => {
                info!("login1 Unlock signal received");
                tx.send_modify(|s| s.screen_locked = false);
            }
            else => break,
        }
    }

    Ok(())
}

struct IdleWlState {
    notifier: Option<ext_idle_notifier_v1::ExtIdleNotifierV1>,
    seat: Option<wl_seat::WlSeat>,
    tx: watch::Sender<PowerIdleState>,
}

impl Dispatch<wl_registry::WlRegistry, ()> for IdleWlState {
    fn event(
        state: &mut Self,
        registry: &wl_registry::WlRegistry,
        event: wl_registry::Event,
        _: &(),
        _: &WlConnection,
        qh: &QueueHandle<Self>,
    ) {
        if let wl_registry::Event::Global {
            name,
            interface,
            version,
        } = event
        {
            match interface.as_str() {
                "ext_idle_notifier_v1" => {
                    let notifier = registry.bind::<ext_idle_notifier_v1::ExtIdleNotifierV1, _, _>(
                        name,
                        version.min(1),
                        qh,
                        (),
                    );
                    state.notifier = Some(notifier);
                }
                "wl_seat" if state.seat.is_none() => {
                    let seat = registry.bind::<wl_seat::WlSeat, _, _>(name, version.min(1), qh, ());
                    state.seat = Some(seat);
                }
                _ => {}
            }
        }
    }
}

impl Dispatch<wl_seat::WlSeat, ()> for IdleWlState {
    fn event(
        _: &mut Self,
        _: &wl_seat::WlSeat,
        _: wl_seat::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ext_idle_notifier_v1::ExtIdleNotifierV1, ()> for IdleWlState {
    fn event(
        _: &mut Self,
        _: &ext_idle_notifier_v1::ExtIdleNotifierV1,
        _: ext_idle_notifier_v1::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
    }
}

impl Dispatch<ext_idle_notification_v1::ExtIdleNotificationV1, ()> for IdleWlState {
    fn event(
        state: &mut Self,
        _: &ext_idle_notification_v1::ExtIdleNotificationV1,
        event: ext_idle_notification_v1::Event,
        _: &(),
        _: &WlConnection,
        _: &QueueHandle<Self>,
    ) {
        match event {
            ext_idle_notification_v1::Event::Idled => {
                debug!("Wayland user idle triggered");
                state.tx.send_modify(|s| s.user_idle = true);
            }
            ext_idle_notification_v1::Event::Resumed => {
                debug!("Wayland user activity resumed");
                state.tx.send_modify(|s| s.user_idle = false);
            }
            _ => {}
        }
    }
}

fn run_wayland_idle_loop(timeout_ms: u64, tx: watch::Sender<PowerIdleState>) -> anyhow::Result<()> {
    let conn = WlConnection::connect_to_env()?;
    let display = conn.display();
    let mut queue = conn.new_event_queue();
    let qh = queue.handle();

    let mut state = IdleWlState {
        notifier: None,
        seat: None,
        tx,
    };

    display.get_registry(&qh, ());
    queue.roundtrip(&mut state)?;

    let (Some(notifier), Some(seat)) = (state.notifier.as_ref(), state.seat.as_ref()) else {
        anyhow::bail!("Compositor did not advertise ext_idle_notifier_v1 or wl_seat");
    };

    let timeout_u32 = timeout_ms.min(u32::MAX as u64) as u32;
    let _notification = notifier.get_idle_notification(timeout_u32, seat, &qh, ());
    info!(timeout_ms = timeout_u32, "Wayland ext-idle-notify-v1 listener attached");

    loop {
        queue.blocking_dispatch(&mut state)?;
    }
}
