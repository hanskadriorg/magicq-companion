"""Map analysis results onto the outgoing DMX frame."""

from __future__ import annotations

from .config import ChannelMap, DetectionConfig, coerce_channel_mode
from .features import Features
from .state_machine import Section, SectionTracker

# Make-before-break overlap (seconds) in "or" mode so MagicQ cue fade-ins
# never dip to black while the previous section playback releases.
_OR_OVERLAP_SECONDS = 0.45
_OR_MIN_FX_SIZE = 36


def drop_hit_level(t_in_state: float, hold: float, fade: float) -> float:
    """255 for `hold` seconds, then a linear fade to 0 over `fade` seconds."""
    if t_in_state < 0:
        return 0.0
    hold_s = max(0.0, float(hold))
    fade_s = max(0.0, float(fade))
    if t_in_state < hold_s:
        return 255.0
    if fade_s <= 0:
        return 0.0
    u = (t_in_state - hold_s) / fade_s
    if u >= 1.0:
        return 0.0
    return 255.0 * (1.0 - u)


def build_frame(
    dmx: bytearray,
    channels: ChannelMap,
    features: Features,
    tracker: SectionTracker,
    detection: DetectionConfig | None = None,
    *,
    channel_mode: str = "additive",
    audio_live: bool = True,
) -> None:
    """Write current values into the 512-byte DMX frame (in place)."""
    mode = coerce_channel_mode(channel_mode)

    def set_ch(address: int, value: float) -> None:
        if value != value:  # NaN from silent / missing audio
            value = 0.0
        dmx[address - 1] = max(0, min(255, int(round(value))))

    section_addrs = (
        (Section.GROOVE, channels.groove),
        (Section.BREAKDOWN, channels.breakdown),
        (Section.BUILDUP, channels.buildup),
        (Section.DROP, channels.drop),
    )

    # In "or" (always-on / no-darkness) mode when audio is silent, hold the calm
    # Breakdown look at 255 so the venue never drops to darkness between tracks.
    if mode == "or" and not audio_live:
        for section, address in section_addrs:
            set_ch(address, 255 if section is Section.BREAKDOWN else 0)
        set_ch(channels.build_progress, 0)
        set_ch(channels.beat_pulse, 0)
        set_ch(channels.drop_hit, 0)
        set_ch(channels.four_four, 0)
        set_ch(channels.bpm_rate, 32)
        idle_size = max(_OR_MIN_FX_SIZE, min(96, int(round(features.fx_size))))
        set_ch(channels.fx_size, idle_size)
        return

    active_sections: set[Section] = {tracker.state}
    if mode == "or":
        prev = getattr(tracker, "prev_state", None)
        # Make-before-break overlap prevents fade-in dips across section switches.
        if prev is not None and tracker.t_in_state < _OR_OVERLAP_SECONDS:
            active_sections.add(prev)
        # Keep the prior base look up at the start of BUILDUP while the ramp is
        # still low so ramp-mastered build playbacks never start in darkness.
        if tracker.state is Section.BUILDUP and tracker.build_progress < 0.30:
            active_sections.add(prev if prev is not None else Section.GROOVE)

    for section, address in section_addrs:
        set_ch(address, 255 if section in active_sections else 0)

    ramp_val = tracker.build_progress * 255.0
    if mode == "or" and tracker.state is Section.BUILDUP:
        ramp_val = max(48.0, ramp_val)
    set_ch(channels.build_progress, ramp_val)

    # Square BPM clock — no intermediate levels (MagicQ dislikes fades here).
    set_ch(channels.beat_pulse, features.beat_pulse)

    # Square 4/4 lock: 255 for the whole time a kick grid is held.
    set_ch(channels.four_four, features.four_four_gate)

    if tracker.state is Section.DROP:
        try:
            hold = float(getattr(detection, "drop_hit_seconds", 0.15))
        except (TypeError, ValueError, AttributeError):
            hold = 0.15
        try:
            fade = float(getattr(detection, "drop_hit_fade_seconds", 0.0))
        except (TypeError, ValueError, AttributeError):
            fade = 0.0
        set_ch(channels.drop_hit, drop_hit_level(tracker.t_in_state, hold, fade))
    else:
        set_ch(channels.drop_hit, 0)

    set_ch(channels.bpm_rate, features.bpm_rate)
    fx_sz = features.fx_size
    if mode == "or":
        fx_sz = max(float(_OR_MIN_FX_SIZE), fx_sz)
    set_ch(channels.fx_size, fx_sz)
