"""4단계-b: 전체 후보 쌍 Jev 관계 판정 (v1 문구 + other_options = 검증 배치의 v1_ctx).

이어서 실행: 완료한 쌍은 jev_full_raw.jsonl에 한 줄씩 기록하고, 다시 실행하면 건너뛴다.
재시도: jev_client.Jev가 429/529/5xx/네트워크 오류를 지수 백오프로 재시도(retry-after 존중).
재시도 후에도 실패한 쌍은 jev_full_failures.jsonl에 남기고 계속 진행 → 다시 실행하면 재시도된다.

사용법: python build_4_jev_run.py [--workers 8] [--limit N]
출력: data/interim/jev_full_raw.jsonl, jev_full_failures.jsonl, jev_full_meta.json
"""
import argparse
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from jev_client import MODEL, PRICE_PER_INPUT_TOKEN, Jev, build_payload

ROOT = Path(__file__).resolve().parents[1]
INTERIM = ROOT / "data/interim"
RAW = INTERIM / "jev_full_raw.jsonl"
FAIL = INTERIM / "jev_full_failures.jsonl"
META = INTERIM / "jev_full_meta.json"
PROMPT, WITH_OTHER_OPTIONS = "v1", True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--limit", type=int, default=None, help="시험용: 남은 쌍 중 앞에서 N개만")
    args = ap.parse_args()

    nodes = pd.read_csv(INTERIM / "option_nodes.csv", encoding="utf-8-sig", keep_default_na=False)
    by_id = nodes.set_index("node_id").to_dict("index")
    opts_by_q = nodes.groupby("qid").apply(lambda g: list(zip(g.node_id, g.option_text))).to_dict()
    others = lambda nid: [t for i, t in opts_by_q[by_id[nid]["qid"]] if i != nid]
    cand = pd.read_csv(INTERIM / "candidate_pairs.csv", encoding="utf-8-sig")

    done = set()
    if RAW.exists():
        for line in RAW.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rec = json.loads(line)
                done.add((rec["left"], rec["right"]))
    todo = [(l, r) for l, r in zip(cand.left, cand.right) if (l, r) not in done]
    if args.limit:
        todo = todo[: args.limit]

    jev = Jev()
    if jev.stub:
        print("!! TYPESAFE_API_KEY 없음 → STUB 응답으로 기록됨 (model='STUB')")
    print(f"model {MODEL}, prompt {PROMPT}+other_options; total {len(cand):,}, done {len(done):,}, "
          f"this run {len(todo):,}, workers {args.workers}", flush=True)

    lock = threading.Lock()
    stats = {"ok": 0, "fail": 0, "tokens": 0}
    t0 = time.time()

    def work(pair):
        l, r = pair
        payload = build_payload(by_id[l], by_id[r], PROMPT,
                                others(l) if WITH_OTHER_OPTIONS else None,
                                others(r) if WITH_OTHER_OPTIONS else None)
        return l, r, jev.call(payload)

    with RAW.open("a", encoding="utf-8") as fraw, FAIL.open("a", encoding="utf-8") as ffail, \
            ThreadPoolExecutor(args.workers) as ex:
        futs = {ex.submit(work, p): p for p in todo}
        for i, fut in enumerate(as_completed(futs), 1):
            l, r = futs[fut]
            try:
                _, _, resp = fut.result()
            except Exception as e:  # 재시도 후에도 실패 → 기록하고 계속
                with lock:
                    ffail.write(json.dumps({"left": l, "right": r, "error": str(e)[:500],
                                            "at": datetime.now(timezone.utc).isoformat()}, ensure_ascii=False) + "\n")
                    ffail.flush()
                    stats["fail"] += 1
                continue
            with lock:
                fraw.write(json.dumps({"left": l, "right": r, "prompt": PROMPT,
                                       "other_options": WITH_OTHER_OPTIONS, "response": resp},
                                      ensure_ascii=False) + "\n")
                fraw.flush()
                stats["ok"] += 1
                stats["tokens"] += resp["usage"]["input_tokens"]
            if i % 500 == 0 or i == len(todo):
                el = time.time() - t0
                print(f"  {i:,}/{len(todo):,}  ok {stats['ok']:,} fail {stats['fail']}  "
                      f"{i / el:.1f}/s  tokens {stats['tokens']:,} (${stats['tokens'] * PRICE_PER_INPUT_TOKEN:.2f})",
                      flush=True)

    n_done = len(done) + stats["ok"]
    META.write_text(json.dumps({
        "model": MODEL, "prompt": PROMPT, "other_options": WITH_OTHER_OPTIONS, "stub": jev.stub,
        "n_candidates": len(cand), "n_done": n_done, "last_run": {
            **stats, "seconds": round(time.time() - t0), "workers": args.workers,
            "finished_utc": datetime.now(timezone.utc).isoformat(timespec="seconds")},
    }, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"done {n_done:,}/{len(cand):,}; failures this run {stats['fail']}")


if __name__ == "__main__":
    main()
