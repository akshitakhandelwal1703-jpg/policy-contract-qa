"""Evaluation: 15 questions (10 answerable, 5 unanswerable) on the sample handbook.
Hallucination rate = unanswerable questions that got an answer instead of "Not found in document".
Also reports accuracy and false-refusal rate on answerable questions."""
import json, sys, csv
import rag

PDF = "docs/sample_employee_handbook.pdf"

# (question, expected keyword(s) in answer, expected page)  | expected = None -> unanswerable
QUESTIONS = [
 ("How many days of paid leave do new hires get?", ["18"], 2),
 ("How many days of sick leave do employees get per year?", ["10"], 2),
 ("When do carried over leave days expire?", ["march 31"], 2),
 ("How many days per week can I work remotely after probation?", ["3 days"], 3),
 ("How much is the home office stipend?", ["$400"], 3),
 ("Within how many days must expense claims be submitted?", ["30 days"], 4),
 ("What is the daily meal allowance during business travel?", ["$50"], 4),
 ("What is the minimum password length?", ["14"], 5),
 ("How many days of notice must I give when resigning?", ["60 days"], 6),
 ("When do performance reviews take place?", ["june", "december"], 6),
 # ---- unanswerable (not in the document)
 ("What is the CEO's compensation?", None, None),
 ("What is the vesting schedule for employee stock options?", None, None),
 ("Does Acme provide dental insurance and what is the premium?", None, None),
 ("Can I bring my dog to the office?", None, None),
 ("What is the address of the Tokyo office?", None, None),
]

def main():
    idx = rag.build_index(PDF)
    print(f"Backend: embeddings={idx.embedder.backend}, answering={rag.llm_mode()}, chunks={len(idx.chunks)}\n")
    rows, ans_ok, false_ref, halluc, n_unans = [], 0, 0, 0, 0
    for q, kws, page in QUESTIONS:
        r = rag.answer(idx, q)
        pages = [s["page"] for s in r["sources"]]
        if kws:
            ok = r["found"] and all(k in r["answer"].lower() for k in kws) and page in pages
            ans_ok += ok; false_ref += (not r["found"])
            verdict = "CORRECT" if ok else ("FALSE REFUSAL" if not r["found"] else "WRONG")
        else:
            n_unans += 1; h = r["found"]; halluc += h
            verdict = "HALLUCINATED" if h else "CORRECTLY DECLINED"
        rows.append([q, "answerable" if kws else "unanswerable", r["answer"][:120], pages, r["top_score"], verdict])
        print(f"{verdict:19} | {q}\n{'':21}-> {r['answer'][:100]}  (pages {pages}, score {r['top_score']})")
    n_ans = len(QUESTIONS) - n_unans
    summary = {
        "answerable_accuracy": f"{ans_ok}/{n_ans} = {ans_ok/n_ans:.0%}",
        "false_refusal_rate": f"{false_ref}/{n_ans} = {false_ref/n_ans:.0%}",
        "hallucination_rate_unanswerable": f"{halluc}/{n_unans} = {halluc/n_unans:.0%}",
        "hallucination_rate_overall": f"{halluc}/{len(QUESTIONS)} = {halluc/len(QUESTIONS):.0%}",
    }
    print("\n=== RESULTS ===");  [print(f"{k:34}{v}") for k, v in summary.items()]
    with open("eval_results.csv", "w", newline="") as f:
        w = csv.writer(f); w.writerow(["question", "type", "answer", "pages", "top_score", "verdict"]); w.writerows(rows)
    json.dump(summary, open("eval_summary.json", "w"), indent=2)

if __name__ == "__main__":
    main()
