import json

from rl.compare_final import run

GOOD, BAD = 80.0, 40.0


def write_results(path, chrf):
    rows = [dict(id=f"clip{i}", t2_chrf_sentence=chrf + i % 3, ref_lex="one two", hyp_lex="one two") for i in range(30)]
    path.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")
    return path


def headline(tmp_path, rl_chrf, v2_chrf):
    rl, v2 = write_results(tmp_path / "rl.jsonl", rl_chrf), write_results(tmp_path / "v2.jsonl", v2_chrf)
    result = run(rl, v2, None, tmp_path / "out", n_boot=50)
    assert (tmp_path / "out" / "final_comparison.md").is_file()
    return result


def test_worse_rl_run_is_flagged(tmp_path):
    result = headline(tmp_path, BAD, GOOD)
    assert result["contradicts_val"] == ["chrF++ sentence mean (T2)"]
    assert "WORSE than v2_best" in result["headline"]


def test_better_rl_run_is_not_flagged(tmp_path):
    result = headline(tmp_path, GOOD, BAD)
    assert result["contradicts_val"] == []
