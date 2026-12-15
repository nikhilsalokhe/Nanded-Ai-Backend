"""Run the migration's mandatory test questions against a real customer record and report, per question, what was
understood, by whom (model tool call / model JSON plan / rules), how long it took and how many model calls it used.

The customer collection is only read. Conversations go to an in-memory store, so nothing is written to the app's
conversation history. Model calls are counted against the same usage limits as the app.

    python scripts/llm_eval.py --provider openrouter --unit A-101
    python scripts/llm_eval.py --provider groq --unit A-101 --langs en
    python scripts/llm_eval.py --provider openrouter --planner always --out ../eval_gemma.json

No customer name, mobile number or e-mail is printed: answers show amounts, dates and receipt / letter numbers only.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path

BACKEND = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(BACKEND))

QUESTIONS = {
    "en": [
        ["What is my project name?"],
        ["Show my latest receipt."],
        ["Find my demand letter dated 5 January 2023."],
        ["Show all receipts from January 2023."],
        ["Calculate my total receipt amount."],
        ["What is my outstanding amount?"],
        ["Show my second receipt and download it."],
        ["Tell me my booking amount, total paid amount, and payment percentage."],
        ["What is my flat number, when was my last payment, and how many receipts do I have?"],
        ["Show my latest receipt.", "What is its date?", "What is its amount?", "Can I download it?",
         "Download that same receipt."],
        ["Show my demand letters.", "Open the second one.", "Tell me its date.", "Download this letter."],
    ],
    "mr": [
        ["माझ्या प्रकल्पाचे नाव काय आहे?"],
        ["माझी नवीनतम पावती दाखवा."],
        ["5 जानेवारी 2023 चे माझे डिमांड लेटर शोधा."],
        ["जानेवारी 2023 मधील सर्व पावत्या दाखवा."],
        ["माझ्या पावत्यांची एकूण रक्कम काढा."],
        ["माझी थकबाकी रक्कम किती आहे?"],
        ["माझी दुसरी पावती दाखवा आणि ती डाउनलोड करा."],
        ["माझी बुकिंग रक्कम, एकूण भरलेली रक्कम आणि पेमेंटची टक्केवारी सांगा."],
        ["माझा फ्लॅट नंबर काय आहे, शेवटचे पेमेंट कधी झाले आणि माझ्याकडे किती पावत्या आहेत?"],
        ["माझी नवीनतम पावती दाखवा.", "तिची तारीख काय आहे?", "तिची रक्कम किती आहे?", "मी ती डाउनलोड करू शकतो का?"],
        ["mazi latest pavti dakhva", "tyachi date kay aahe?"],
    ],
    "hi": [
        ["मेरे प्रोजेक्ट का नाम क्या है?"],
        ["मेरी नवीनतम रसीद दिखाइए।"],
        ["5 जनवरी 2023 का मेरा डिमांड लेटर ढूंढिए।"],
        ["जनवरी 2023 की सभी रसीदें दिखाइए।"],
        ["मेरी रसीदों की कुल राशि की गणना कीजिए।"],
        ["मेरी बकाया राशि कितनी है?"],
        ["मेरी दूसरी रसीद दिखाइए और उसे डाउनलोड कीजिए।"],
        ["मेरी बुकिंग राशि, कुल भुगतान राशि और भुगतान प्रतिशत बताइए।"],
        ["मेरा फ्लैट नंबर क्या है, आखिरी भुगतान कब हुआ और मेरे पास कितनी रसीदें हैं?"],
        ["मेरी नवीनतम रसीद दिखाइए।", "उसकी तारीख क्या है?", "उसकी राशि कितनी है?", "क्या मैं उसे डाउनलोड कर सकता हूँ?"],
        ["meri latest rasid dikhao", "uski date kya hai?"],
    ],
}

_EMAIL = re.compile(r"\S+@\S+")
_MOBILE = re.compile(r"(?<!\d)[6-9]\d{9}(?!\d)")


def _safe(text: str) -> str:
    return _MOBILE.sub("[mobile]", _EMAIL.sub("[email]", text or ""))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", choices=["openrouter", "groq"], default="groq", help="primary model")
    ap.add_argument("--secondary", default="openrouter", help="model for tricky questions and backup ('' = none)")
    ap.add_argument("--unit", default="A-101")
    ap.add_argument("--project", default="BAGESHREE", help="start of the project name")
    ap.add_argument("--langs", default="en,mr,hi")
    ap.add_argument("--planner", choices=["when_needed", "always"], default="when_needed")
    ap.add_argument("--sleep", type=float, default=4.0, help="seconds between messages (free tier: 20 / minute)")
    ap.add_argument("--offline", action="store_true", help="rules only, no model calls (baseline)")
    ap.add_argument("--out", help="write the results as JSON here")
    args = ap.parse_args()

    os.environ["LLM_PROVIDER"] = args.provider
    os.environ["LLM_SECONDARY_PROVIDER"] = args.secondary
    os.environ["LLM_PLANNER_MODE"] = args.planner

    import logging

    logging.basicConfig(level=logging.WARNING, format="%(name)s %(message)s")
    logging.getLogger("nanded.llm").setLevel(logging.INFO)
    import mongomock
    from pymongo import MongoClient

    from ai import llm_usage, understanding
    from ai.llm_client import LLMUnavailable
    from config import settings
    from database import mongodb
    from services import conversation_service as cs
    from services import mongo_adapter
    from services.customer_service import use_record

    customers = MongoClient(settings.mongodb_uri, serverSelectionTimeoutMS=8000)[settings.mongodb_database][
        settings.mongodb_collection]
    doc = customers.find_one({"ProjectName": {"$regex": f"^{re.escape(args.project)}"}, "UnitName": args.unit},
                             mongo_adapter.CUSTOMER_PROJECTION)
    if doc is None:
        sys.exit("No such customer record.")
    record = mongo_adapter.to_record(doc)
    mongodb.set_client(mongomock.MongoClient(tz_aware=True))  # conversations and usage log stay in memory
    llm_usage.reset_for_tests()
    if args.offline:
        async def down(*_a, **_k):
            raise LLMUnavailable("offline")
        understanding._complete_override = down

    print(f"primary={settings.llm_provider} ({settings.llm_model}) secondary={settings.llm_secondary_provider} "
          f"configured={settings.llm_configured}/{settings.llm_secondary_configured} "
          f"free_model_only={settings.llm_free_model_only} planner={settings.llm_planner_mode} "
          f"offline={args.offline}")
    results = []

    async def run() -> None:
        use_record(record)
        for lang in args.langs.split(","):
            for chain in QUESTIONS[lang]:
                conv = cs.create(0)
                for q in chain:
                    before = llm_usage.status()["requests_today"]
                    started = time.monotonic()
                    _, a = await cs.send(conv, q, "auto", None)
                    elapsed = int((time.monotonic() - started) * 1000)
                    st = llm_usage.status()
                    last = llm_usage.last_call() or {}
                    calls = st["requests_today"] - before
                    docs = [i.get("ref_no") or i.get("number") or "" for b in a["blocks"] if b["type"] == "documents"
                            for i in b["data"].get("items", [])]
                    row = {"lang": lang, "question": q, "detected": a["language"], "intent": a["intent"],
                           "source": a["source"], "cards": [b["type"] for b in a["blocks"]], "downloads": docs,
                           "model_calls": calls, "last_outcome": last.get("outcome") if calls else None,
                           "last_purpose": last.get("purpose") if calls else None,
                           "model_used": last.get("provider") if calls else None, "ms": elapsed,
                           "answer": _safe(a["content"])[:600]}
                    results.append(row)
                    print(f"\nQ [{lang}] {q}\n  -> {row['detected']} | {row['intent']} | {row['source']} | "
                          f"cards={row['cards']} downloads={docs} | calls={calls} {row['model_used'] or ''} "
                          f"{row['last_outcome'] or ''} | {elapsed} ms\n  {row['answer'][:400]}")
                    if calls and args.sleep:
                        await asyncio.sleep(args.sleep)

    asyncio.run(run())
    st = llm_usage.status()
    by_model = {}
    for r in results:
        if r["model_used"]:
            by_model[r["model_used"]] = by_model.get(r["model_used"], 0) + 1
    summary = {"primary": settings.llm_provider, "secondary": settings.llm_secondary_provider,
               "questions": len(results), "answered_by_model": by_model,
               "model_calls": st["requests_today"],
               "failed_calls": sum(1 for r in results if r["last_outcome"] not in (None, "ok")),
               "avg_ms": int(sum(r["ms"] for r in results) / max(len(results), 1))}
    print("\nSUMMARY", json.dumps(summary))
    if args.out:
        Path(args.out).write_text(json.dumps({"summary": summary, "results": results}, ensure_ascii=False, indent=1),
                                  encoding="utf-8")


if __name__ == "__main__":
    main()
