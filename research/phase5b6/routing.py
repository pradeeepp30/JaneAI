"""Sequential research router. The provider reveals exactly one requested score at a time."""
from dataclasses import dataclass
import math
import numpy as np
from scipy.special import expit
from research.phase5b5.calibration import apply_profile

HEADS = ("trufor", "fused_sofake", "fused_opensdi", "sota_top")
POLICIES = ("production_local", "single", "single_fused", "always_two", "four",
            "margin", "dual", "format", "disagreement", "budget")
TASKS = {"origin": {"origin_classifier"}, "facial_integrity": {"face_classifier"},
         "image_integrity": set(HEADS), "spatial": {"trufor", "catnet", "fused_sofake"},
         "provenance": {"credential_verifier"}}


@dataclass(frozen=True)
class Input:
    key: str
    task: str
    fmt: str
    size: tuple
    arm: str
    available: frozenset
    jpeg_coefficients: bool = False
    face: bool = False


@dataclass(frozen=True)
class Settings:
    margin: float = .15
    disagreement: float = .35
    budget_s: float = 1.

    def __post_init__(self):
        if not 0 <= self.margin <= .5 or not 0 <= self.disagreement <= 1 or not math.isfinite(self.budget_s) or self.budget_s < 0:
            raise ValueError("invalid routing settings")


def eligibility(case, head):
    if head not in TASKS.get(case.task, set()):
        return "task mismatch"
    if head not in case.available:
        return "required detector unavailable"
    if case.task == "facial_integrity" and not case.face:
        return "valid face required"
    if case.task == "image_integrity" and case.arm != f"{max(case.size)}_{case.fmt.lower()}":
        return "geometry or encoding differs from registered arm"
    if head == "catnet" and (case.fmt != "JPEG" or not case.jpeg_coefficients):
        return "original JPEG coefficients required"
    if min(case.size) < 64:
        return "outside research geometry"
    return None


def task_evidence(case, reveal, cancelled=lambda: False):
    """Report a task-specific observation when no validated decision cutoff exists."""
    heads = {"origin":"origin_classifier", "facial_integrity":"face_classifier",
             "provenance":"credential_verifier"}
    head = heads.get(case.task)
    blocked = eligibility(case,head)
    trace = dict(schema=1, task=case.task, key=case.key, actions=[], final="unsupported")
    if blocked or cancelled():
        return dict(trace, reason=blocked or "cancelled")
    trace["actions"].append(head)
    try:
        value = reveal(head)
        if value is None:
            raise ValueError("missing task evidence")
        if case.task == "provenance":
            if not isinstance(value, dict) or not value.get("verification_status"):
                raise ValueError("credential verification status missing")
        elif not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("invalid native score")
        return dict(trace, evidence=value, final="inconclusive",
                    reason="credential observation only" if case.task=="provenance" else "no registered task cutoff")
    except (ValueError, TypeError, RuntimeError, OSError) as exc:
        return dict(trace, final="inconclusive", reason=str(exc))


def route(case, policy, reveal, assess, costs, cancelled=lambda: False, settings=Settings()):
    """Dispatch using observations made so far. An exception preserves completed evidence."""
    if policy not in POLICIES:
        raise ValueError("unregistered policy")
    trace = dict(schema=1, policy=policy, task=case.task, key=case.key, arm=case.arm,
                 size=case.size, format=case.fmt, actions=[], states=[], estimated_s=0.,
                 final="inconclusive", reason=None, score=None)
    evidence = {}

    def finish(reason, final="inconclusive", score=None):
        trace.update(reason=reason, final=final, score=score,
                     skipped={h: eligibility(case,h) or reason for h in HEADS
                              if not any(a["head"] == h for a in trace["actions"])})
        return trace

    def run(head, why):
        if cancelled():
            raise InterruptedError("cancelled")
        blocked = eligibility(case, head)
        if blocked:
            raise ValueError(blocked)
        price = costs[head]
        if not math.isfinite(price) or price < 0:
            raise ValueError("invalid cost estimate")
        if policy == "budget" and trace["estimated_s"] + price > settings.budget_s:
            raise ValueError("forward budget exhausted before " + head)
        event = dict(head=head, reason=why, prior=list(evidence), estimated_s=price, status="attempted")
        trace["actions"].append(event)
        trace["estimated_s"] += price
        value = reveal(head)
        if value is None or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("missing or invalid score for " + head)
        evidence[head] = float(value)
        event.update(raw=float(value), status="completed", semantics="native detector review score")

    def state(signal, domain="pooled"):
        result = assess(signal, domain, dict(evidence))
        trace["states"].append(result)
        if result["status"] != "exploratory":
            raise ValueError("incompatible decision profile")
        return result

    if case.task != "image_integrity":
        return finish("no matched image-integrity profile for requested task", "unsupported")
    first = HEADS[1] if policy == "single_fused" else HEADS[0]
    if eligibility(case, first):
        return finish(eligibility(case, first), "unsupported")
    try:
        run(first, "initial task-compatible detector")
        if policy in {"four", "production_local"}:
            for head in HEADS[1:]:
                run(head, "fixed four-specialist policy")
            last = state("production" if policy == "production_local" else "margin")
        else:
            last = state(first, case.fmt if policy == "format" else "pooled")
            early = last["decision"] != "abstain"
            if policy == "margin":
                early = early and abs(last["forecast"] - .5) > settings.margin
            if policy not in {"single", "single_fused"} and (policy == "always_two" or not early):
                run(HEADS[1], "fixed pair" if policy == "always_two" else "initial exit condition unmet")
                last = state("two_plus_jpeg")
                if policy == "disagreement" and last["decision"] == "abstain" and abs(evidence[first]-evidence[HEADS[1]]) > settings.disagreement:
                    for head in HEADS[2:]:
                        run(head, f"inconclusive pair with observed score distance above {settings.disagreement}")
                    last = state("margin")
        final = last["decision"]
        return finish("dual thresholds unresolved" if final == "abstain" else "registered exit rule met",
                      "inconclusive" if final == "abstain" else final, last["forecast"])
    except (ValueError, KeyError, OSError, RuntimeError, MemoryError) as exc:
        return finish(f"{type(exc).__name__}: {exc}")


def forecast(profile, expected, case, scores, expected_id):
    signal = expected["signal"]
    if signal == "two_plus_jpeg":
        a, b = scores["trufor"], scores["fused_sofake"]
        j = float(case.fmt == "JPEG")
        base = profile["base"]
        z = (np.array([a,b,j,j*a,j*b])-base["mean"]) / base["scale"]
        value = float(expit(z @ base["coef"] + base["intercept"]))
    else:
        value = scores[signal]
    result = apply_profile(profile,expected,value,actual_format=case.fmt,arm=case.arm,expected_id=expected_id)
    return dict(**result, profile=expected_id, signal=signal, cutoffs=profile["cutoffs"])
