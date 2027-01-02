"""What counts as right. Fixed before the first run (see README.md)."""

from __future__ import annotations

PASS = 0.80  # share of right answers with ctamap; and no wrong direction that was called certain
CERTAIN = ("certain", "likely", "guess")


def score(case, said) -> dict:
    """``said``: {"launch", "phase", "cause", "direction", "certainty"}. Right: launch, cause and direction."""
    got = {
        "launch": said.get("launch") == case["launch"],
        "phase": (said.get("phase") or None) in case["phases"],
        "cause": said.get("cause") in case["causes"],
        "direction": said.get("direction") in case["directions"],
    }
    return {
        **got,
        "right": got["launch"] and got["cause"] and got["direction"],
        "certain_and_wrong": not (got["launch"] and got["direction"]) and said.get("certainty") == "certain",
    }


# the direction that each cause of ``ctamap diagnose`` stands for
DIRECTION = {
    "wgmma_serialized": "overlap_wgmma",
    "registers_spilled": "fewer_live_values",
    "work_behind_a_wait": "do_it_before_the_wait",
    "started_late": "do_it_before_the_wait",
    "exposed_by_the_last_change": "do_it_before_the_wait",
    "shared_sms": "move_the_other_launch",
    "slow_producer": "faster_producer",
    "slow_handoff": "faster_signal",
    "slow_peer": "look_at_the_other_gpu",
    "hardware_limit": "nothing_to_gain_here",
    "uneven_blocks": "share_work_evenly",
    "cannot_tell": "look_inside_first",
    None: None,
}


def tool_says(d) -> dict:
    """The first item of ``ctamap.diagnose/1`` as an answer: the tool on its own, without a reader."""
    x = d["items"][0]
    return {
        "launch": x["where"]["launch"],
        "phase": x["where"]["phase"],
        "cause": x["cause_id"],
        "direction": DIRECTION.get(x["cause_id"]),
        "certainty": {"shown": "certain", "likely": "likely"}.get(x["sure"], "guess"),
    }
