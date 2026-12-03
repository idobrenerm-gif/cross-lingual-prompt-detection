from src.evaluation.error_sample import paired_errors, pick


def _p(gen, pid, task, cond, s):
    return {"generator": gen, "prompt_id": pid, "task_type": task, "condition": cond, "score_en_suffix": s}


def test_paired_errors_and_pick():
    preds = [
        _p("g", "a", "qa", "en_suffix", 0.2), _p("g", "a", "qa", "he_prompt", 0.9),  # error, gap 0.7
        _p("g", "b", "qa", "en_suffix", 0.4), _p("g", "b", "qa", "he_prompt", 0.5),  # error, gap 0.1
        _p("g", "c", "qa", "en_suffix", 0.8), _p("g", "c", "qa", "he_prompt", 0.1),  # correct
        _p("h", "a", "qa", "en_suffix", 0.3), _p("h", "a", "qa", "he_prompt", 0.6),  # same prompt, other generator
    ]
    errs = paired_errors(preds)
    assert sorted((e["generator"], e["prompt_id"]) for e in errs) == [("g", "a"), ("g", "b"), ("h", "a")]
    chosen = pick(errs, per_cell=1)
    assert [(e["generator"], e["prompt_id"]) for e in chosen] == [("g", "a"), ("h", "a")]
