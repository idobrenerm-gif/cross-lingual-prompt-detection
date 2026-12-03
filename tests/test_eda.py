"""Tests for the d1 EDA helpers (no API calls, no real data needed)."""
import json

import pandas as pd

from src.evaluation import eda


def test_text_features_counts_english_words_and_openers():
    f = eda.text_features("הנה התשובה: אורות העיר (City Lights) של Chaplin.")
    assert f["latin_words"] == 3 and f["has_latin_word"]
    assert f["opener"]
    assert not eda.text_features("הנהלת בית הספר החליטה.")["opener"]  # word starts with הנה
    assert not eda.text_features("תשובה רגילה בלי פתיח.")["opener"]
    assert eda.text_features("Sure! here you go")["opener"]
    assert eda.text_features("התשובה בעברית: כן")["mentions_language"]


def test_text_features_lists_and_length():
    f = eda.text_features("1. אחת\n2. שתיים\n- שלוש")
    assert f["numbered_list"] and f["bullet_list"] and f["line_breaks"] == 2
    assert eda.text_features("א" * 281)["over_280"]


def _df():
    rows = []
    for i in range(20):
        for gen in eda.GENERATORS:
            for cond in eda.CONDITIONS:
                text = "תשובה ארוכה יותר עם kind of English" if cond == eda.E else "תשובה"
                rows.append({"sample_id": f"p{i}_{gen}_{cond}", "prompt_id": f"p{i}",
                             "task_type": "open_qa", "condition": cond, "label": cond,
                             "generator": gen, "response": f"{text} {i}",
                             "split": "test" if i < 4 else "train"})
    return eda.add_features(pd.DataFrame(rows))


def test_paired_test_and_auc_find_a_planted_difference():
    df = _df()
    t = eda.paired_test(df[df["generator"] == "nemotron"], "chars")
    assert t["n_pairs"] == 20 and t["mean_diff"] > 0 and t["p_value"] < 0.001
    b = eda.paired_test(df, "has_latin_word")
    assert b["only_E"] == 40 and b["only_H"] == 0
    assert eda.single_feature_auc(df, "latin_words") == 1.0


def test_sanity_checks_on_clean_data():
    s = eda.sanity_checks(_df())
    assert s["prompts_without_4_answers"] == 0
    assert s["prompts_in_both_splits"] == 0
    assert s["identical_H_and_E_answer"] == 0
    assert s["label_matches_condition"]


def test_load_c3_reads_jsonl(tmp_path):
    for split in ("train", "test"):
        (tmp_path / f"{split}.jsonl").write_text(
            json.dumps({"sample_id": split, "response": "שלום"}, ensure_ascii=False) + "\n",
            encoding="utf-8")
    assert list(eda.load_c3(c3_dir=tmp_path)["sample_id"]) == ["train", "test"]
