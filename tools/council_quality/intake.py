"""Bind local Council first replies to one project edition. No send or provider client."""
from pathlib import Path
import secrets

from quality.binding import ERRORS, brief, opened, review, validate as validate_plan
from quality.files import digest, load, now, plain, read, sha, valid_id, write_json, write_new
from quality.gate import SEATS, canonical, text
from quality.observer import expected as receipt_expected

from adapters import TARGETS, validate, POLICY, EDITS, automatic_case
from ledger import Registry, insert, primary, same, identity
from runtime import need

CONTROL = {"feedback": "F13-normal", "receipt": "RCPT-RETRY",
           "decision": "GATE-clean", "time": "TRACE-stable"}
PROJECT = "QLIB-Council"


def definitions(folder, adapter):
    """Approved test data are separate from the e-mail/chat response. No eval or commands."""
    p = folder / "cases.json"
    if not p.exists() and not p.is_symlink():
        return {}
    vals = load(p)
    need(type(vals) is list and len(vals) <= 64, "INVALID_NEW_CASES")
    output = {}
    for case in vals:
        validate(case)
        need(case["adapter"] == adapter, "ADAPTER_MISMATCH")
        if adapter == "receipt":
            need(same(case["expected"], receipt_expected(case["input"])), "ORACLE_DISAGREEMENT")
        need(case["id"] not in output, "DUPLICATE_DEFINITION")
        output[case["id"]] = case
    return output


def begin(reg, suite, adapter, version, question=None, *, simulated=False):
    need(reg.work is not None and adapter in CONTROL and valid_id(version), "INVALID_REVIEW")
    need(not any((run, seat) not in reg.replies for run in reg.opens for seat in SEATS),
         "PREVIOUS_FIRST_ROUND_OPEN")
    parent = reg.work / "rounds"
    parent.mkdir(exist_ok=True)
    plain(parent)
    tests = [{k: c[k] for k in ("id", "input", "expected")} for c in reg.cases.values()
             if c["adapter"] == adapter]
    prompt = ("Inspect only the authorized material below. Identify concrete failure inputs. "
              "For each concern return a unique case_id in case_ids. Explain the observed "
              "risk and expected behavior. Do not turn this into an approval. "
              "If no material was provided, HOLD.\n")
    if adapter == "feedback":
        prompt += ("For a suspected single policy-field defect, use F13-auto-<name>-<edit> as "
                   "a new ID. Names map to fields " +
                   canonical({k: v[0] for k, v in POLICY.items()}).decode("utf8") +
                   ". Edits are " + ", ".join(EDITS) + ". Unsafe means the prohibited value. "
                   "Use a different ID and describe the exact input for other new findings.\n")
    if question is not None:
        need(question.name == "question.md" and question.parent.resolve() == reg.work.resolve(),
             "LOCAL_QUESTION_REQUIRED")
        prompt += read(question).decode("utf-8-sig")
    else:
        prompt += "Use the pinned synthetic test matrix below. Limit your findings to this evidence.\n"
        prompt += canonical(tests).decode("utf-8")
    plan = dict(project=PROJECT, mode="simulated" if simulated else "local", version=version,
                targets=TARGETS[adapter], reviewers=list(SEATS), question=prompt, tests=tests)
    validate_plan(plan)
    pins = suite.pins[adapter]
    frozen = dict(schema=1, nonce=secrets.token_hex(16), created=now(), plan=plan,
                  plan_sha256=digest(plan), targets=pins, bank_tip=reg.head()["tip"])
    seal = digest(frozen)
    folder = parent / seal
    folder.mkdir()
    (folder / "reviews").mkdir()
    write_json(folder / "frozen.json", frozen)
    write_new(folder / "brief.md", brief(frozen))
    action = dict(kind="open", run=seal, adapter=adapter, target=primary(pins, adapter),
                  contract=digest(pins), version=version)
    reg.apply(action)
    reg.commit([action])
    return folder


def envelope(folder, seat, expected):
    card = review(folder, seat, expected)
    need(card["state"] == "RECEIVED", "ANSWER_" + card["state"])
    need(card["seal"] == folder.name and text(card["reason"]) and
         card["verdict"] in ("CLEAR", "CONCERN", "HOLD"), "STALE_OR_BAD_ANSWER")
    files = ["host.json"] if card["origin"] == "HOST_NOTE" else [
        "meta.json", "r1-brief.md", "r1-answer.md", "r1-events.jsonl"]
    hashes = {k: sha(read(folder / "reviews" / seat / k)) for k in files}
    return dict(kind="review", run=folder.name, seat=seat, verdict=card["verdict"],
                ids=card.get("case_ids", []), receipt=digest(hashes))


def collect(reg, suite, sync, issues, changes, *, simulated=False):
    """Read the exact first answers. Never count missing evidence as assent."""
    cases = reg.cases.copy()
    current = {}
    if not reg.work:
        return cases, current
    parent = reg.work / "rounds"
    try:
        if parent.exists() or reg.opens:
            plain(parent)
            need({p.name for p in parent.iterdir()} == set(reg.opens), "UNTRACKED_OR_LOST_ROUND")
    except ERRORS:
        issues.append("UNTRACKED_OR_LOST_ROUND")
    for seal, opening in reg.opens.items():
        adapter, folder = opening["adapter"], parent / seal
        try:
            plain(parent)
            contract = opened(folder)
            p = contract["plan"]
            expected = brief(contract)
            need(p["project"] == PROJECT and p["version"] == opening["version"]
                 and p["mode"] == ("simulated" if simulated else "local")
                 and digest(p) == contract["plan_sha256"] and contract["bank_tip"] in reg.chain
                 and digest(contract["targets"]) == opening["contract"]
                 and read(folder / "brief.md") == expected, "CHANGED_REVIEW_MATERIAL")
            plain(folder / "reviews")
            need({x.name for x in (folder / "reviews").iterdir()} <= set(SEATS), "EXTRA_REVIEWER")
            extra = definitions(folder, adapter)
        except ERRORS:
            issues.append(seal + ":INVALID_REVIEW_MATERIAL")
            continue
        for seat in SEATS:
            try:
                reply = envelope(folder, seat, expected)
                old = reg.replies.get((seal, seat))
                if old:
                    need(same(old, reply), "REPLY_CHANGED")
                elif sync:
                    reg.apply(reply)
                    changes.append(reply)
                else:
                    issues.append(seal + ":" + seat + ":SYNC_REQUIRED")
            except ERRORS as exc:
                code = str(exc) if type(exc) is ValueError and str(exc).isupper() else "INVALID"
                issues.append(seal + ":" + seat + ":" + code)
        declared = {cid for (run, _), reply in reg.replies.items() if run == seal
                    for cid in reply["ids"]}
        for cid in sorted(set(extra) - declared):
            issues.append(seal + ":" + cid + ":UNLINKED_CASE")
        # A portable red is sufficient for replay, but never replaces missing local evidence.
        for (run, cid), record in reg.red.items():
            if run == seal:
                source = extra if record["source"] == "case_file" else reg.cases
                if record["source"] == "recipe":
                    source = {cid: automatic_case(adapter, cid)}
                if cid not in source or digest(source[cid]) != record["definition"] or (
                        cid in extra and digest(extra[cid]) != record["definition"]):
                    issues.append(seal + ":" + cid + ":REPRODUCTION_CHANGED")
        ids = {k for r, k in reg.pending if r == seal}
        if digest(suite.pins[adapter]) != opening["contract"]:
            if ids:
                issues.append(seal + ":STALE_DISCOVERY")
            continue
        for key in sorted(ids):
            try:
                c = extra.get(key, cases.get(key))
                source = "case_file" if key in extra else "registry"
                if c is None:
                    c, source = automatic_case(adapter, key), "recipe"
                need(c is not None and c["adapter"] == adapter, "FIXTURE_REQUIRED")
                insert(cases, c)
                current[seal, key] = source
            except ERRORS:
                issues.append(seal + ":" + key + ":FIXTURE_REQUIRED_OR_CHANGED")
    return cases, current


def settle(reg, suite, rows, cases, current, changes, issues):
    """Register immediately on a real red + passing normal. A fix needs a different target."""
    for seal, key in sorted(current):
        c = cases[key]
        normal = CONTROL[c["adapter"]]
        if rows[key]["status"] != "FAIL" or rows[normal]["status"] != "PASS":
            issues.append(seal + ":" + key + ":UNCONFIRMED")
            continue
        canonical_case = next((old for old in reg.cases.values() if identity(old) == identity(c)), c)
        need(same(rows[key], rows[canonical_case["id"]]), "NONDETERMINISTIC_DUPLICATE")
        action = dict(kind="red", run=seal, finding=key, case=canonical_case, control=normal,
                      source=current[seal, key], definition=digest(c),
                      observed=rows[key]["actual"], normal=rows[normal]["actual"])
        reg.apply(action)
        changes.append(action)
    # A changed or lost first answer must not allow even a per-finding green.
    valid = {run for run in reg.opens if reg.complete(run) and not any(
        ":" not in issue or issue.startswith(run + ":") for issue in issues)}
    for run in sorted(valid - reg.reconciled):
        action = dict(kind="reconciled", run=run, receipts=reg.receipts(run))
        reg.apply(action)
        changes.append(action)
    for pair, red in reg.red.items():
        if pair in reg.fixed or pair[0] not in valid:
            continue
        seal, key = pair
        c = red["case"]
        target = primary(suite.pins[c["adapter"]], c["adapter"])
        failed, normal = rows[c["id"]], rows[red["control"]]
        if (failed["status"] == normal["status"] == "PASS"
                and target != reg.opens[seal]["target"]):
            action = dict(kind="green", run=seal, finding=key, target=target,
                          observed=failed["actual"], normal=normal["actual"])
            reg.apply(action)
            changes.append(action)
