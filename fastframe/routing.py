"""Explicit business routing. Evidence is never an instruction to discard a frame."""


def route_findings(findings, required, *, ambiguous=()):
    """Use named findings relevant to this source; ambiguous names require review.

    Returns accept/flag/review. The caller can decide whether to run a small
    model, VLM, or human review. No external model call occurs here.
    """
    required = tuple(dict.fromkeys(required))
    if not required:
        raise ValueError("at least one required finding")
    observed = {f["name"]: f["status"] for f in findings}
    ambiguous = set(ambiguous)
    flags, review = [], []
    for name in required:
        state = observed.get(name, "unknown")
        if name in ambiguous and state != "pass":
            review.append(name)
        elif state == "fail":
            flags.append(name)
        elif state != "pass":
            review.append(name)
    return {"action": "flag" if flags else ("review" if review else "accept"),
            "flags": flags, "review": review}
