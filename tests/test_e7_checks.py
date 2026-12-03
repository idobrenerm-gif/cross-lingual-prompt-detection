from src.evaluation.e7_checks import length_group, paired_acc_ci


def pair(len_e, len_h, s_e, s_h):
    return {"len_en_suffix": len_e, "len_he_prompt": len_h, "s_en_suffix": s_e, "s_he_prompt": s_h}


def test_length_group():
    assert length_group(pair(100, 105, 0, 0)) == "near_equal"
    assert length_group(pair(150, 100, 0, 0)) == "E_longer"
    assert length_group(pair(100, 150, 0, 0)) == "H_longer"


def test_paired_acc_counts_ties_half():
    res = paired_acc_ci([pair(1, 1, 0.9, 0.1), pair(1, 1, 0.1, 0.9), pair(1, 1, 0.5, 0.5), pair(1, 1, 0.8, 0.2)])
    assert res["n"] == 4 and res["acc"] == 0.625
    assert res["ci95"][0] <= 0.625 <= res["ci95"][1]
    assert paired_acc_ci([])["acc"] is None
