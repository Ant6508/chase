"""La chaîne hors ligne d'A4 de bout en bout, par les lignes de commande, sur le gemma-4
miniature en fp32 sur CPU : exemples, cache, lien interne, lien externe, entropie croisée,
rejeu de la porte et rapport, dans l'ordre de scripts/pod/a4_offline.sh. Les données
maîtres sont un extrait de la trace d'A2 (8 seeds, 6 pas). Le test vérifie que les
commandes s'enchaînent, pas la qualité. Sauté sans torch, transformers ou GEMMA4_HF_DIR."""

from __future__ import annotations

import json
import shutil
from dataclasses import replace
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

from scripts import a4_data, a4_gate, train_links  # noqa: E402

A2 = Path(__file__).resolve().parents[1] / "results" / "jalon2_a2"


@pytest.fixture
def master(tmp_path) -> Path:
    """Un faux dossier de données maîtres : les 6 premiers pas des seeds 0 à 7 d'A2."""
    out = tmp_path / "maitre"
    (out / "trace").mkdir(parents=True)
    for name in ("system_prompt.txt", "tools.json"):
        shutil.copy(A2 / "trace" / name, out / "trace" / name)
    for seed in range(8):
        lines = (A2 / "trace" / f"seed_{seed}.jsonl").read_text(encoding="utf-8").splitlines()
        keep = [l for l in lines if json.loads(l)["step"] < 6]
        (out / "trace" / f"seed_{seed}.jsonl").write_text("\n".join(keep) + "\n", encoding="utf-8")
    journal = [l for l in (A2 / "journal.jsonl").read_text(encoding="utf-8").splitlines()
               if json.loads(l)["seed"] < 8]
    (out / "journal.jsonl").write_text("\n".join(journal) + "\n", encoding="utf-8")
    return out


@pytest.fixture
def on_cpu(tiny_gemma_dir, monkeypatch):
    """Le modèle et le moteur des commandes, ramenés sur le CPU, en fp32, et un budget de
    8 tokens par réponse."""
    from chase.llm import latent
    from chase.llm.hf_client import TransformersClient
    from chase.llm.hf_engine import HFEngine
    import scripts.run_llm as run_llm

    real = latent.load_frozen

    def cpu(model_dir, *args, **kwargs):
        return real(model_dir, device="cpu", dtype=torch.float32)

    monkeypatch.setattr(latent, "load_frozen", cpu)
    monkeypatch.setattr(train_links, "load_frozen", cpu)
    monkeypatch.setattr(run_llm, "transformers_client", lambda cfg, model_dir, batch: TransformersClient(
        replace(cfg, max_tokens=8), HFEngine.load(model_dir, device="cpu", dtype=torch.float32,
                                                  max_batch=batch)))
    return str(tiny_gemma_dir)


def test_the_offline_chain_runs_end_to_end(master, on_cpu, tmp_path, capsys):
    hf, trace, out = on_cpu, str(master / "trace"), tmp_path / "a4"
    examples, cache, links = str(out / "examples.jsonl"), str(out / "cache"), str(out / "links")
    assert a4_data.main(["examples", "--trace", trace, "--out", examples]) == 0
    assert a4_data.main(["cache", "--examples", examples, "--trace", trace, "--out", cache,
                         "--hf-model", hf]) == 0
    assert len(list(Path(cache).glob("states_*.safetensors"))) == 8
    assert train_links.main(["inner", "--trace", trace, "--out", links, "--hf-model", hf,
                             "--limit", "3"]) == 0
    assert train_links.main(["outer", "--examples", examples, "--trace", trace, "--cache", cache,
                             "--links", links, "--hf-model", hf, "--limit", "2", "--epochs", "1",
                             "--eval-every", "2"]) == 0
    meta = json.loads((Path(links) / "links.json").read_text(encoding="utf-8"))
    assert set(meta) == {"inner", "outer"} and meta["outer"]["best"] is not None
    assert a4_gate.main(["ce", "--examples", examples, "--trace", trace, "--cache", cache,
                         "--links", links, "--out", str(out / "ce.jsonl"), "--hf-model", hf,
                         "--limit", "2"]) == 0
    situations = str(out / "situations.jsonl")
    assert a4_gate.main(["select", "--out", situations]) == 0
    one = Path(situations).read_text(encoding="utf-8").splitlines()[:1]
    Path(situations).write_text(one[0] + "\n", encoding="utf-8")
    porte = str(out / "porte.jsonl")
    assert a4_gate.main(["replay", "--situations", situations, "--links", links, "--out", porte,
                         "--hf-model", hf, "--concurrency", "3"]) == 0
    assert len(Path(porte).read_text(encoding="utf-8").splitlines()) == 3
    report = str(tmp_path / "porte.md")
    assert a4_gate.main(["report", "--situations", situations, "--replay", porte,
                         "--ce", str(out / "ce.jsonl"), "--links", links, "--master", str(master),
                         "--a2", str(A2), "--out", report]) == 0
    text = Path(report).read_text(encoding="utf-8")
    assert "**Verdict" in text and "## Mesure 1" in text and "Données maîtres" in text

    # relancée après une coupure, la chaîne ne refait rien de ce qui est fait (a4_offline.sh
    # saute le lien interne dès que links.json le note)
    assert '"inner"' in (Path(links) / "links.json").read_text(encoding="utf-8")
    ce_lines = (out / "ce.jsonl").read_text(encoding="utf-8")
    porte_lines, porte_meta = (Path(porte).read_text(encoding="utf-8"),
                               Path(porte + ".meta.json").read_text(encoding="utf-8"))
    history = meta["outer"]["history"]
    capsys.readouterr()  # la sortie du premier passage
    assert a4_data.main(["cache", "--examples", examples, "--trace", trace, "--out", cache,
                         "--hf-model", hf]) == 0
    assert "0 seeds écrites" in capsys.readouterr().out
    assert train_links.main(["outer", "--examples", examples, "--trace", trace, "--cache", cache,
                             "--links", links, "--hf-model", hf, "--limit", "2", "--epochs", "1",
                             "--eval-every", "2"]) == 0
    printed = capsys.readouterr().out
    assert "reprise après" in printed and "validation à" not in printed
    again = json.loads((Path(links) / "links.json").read_text(encoding="utf-8"))
    assert again["outer"]["history"] == history
    assert a4_gate.main(["ce", "--examples", examples, "--trace", trace, "--cache", cache,
                         "--links", links, "--out", str(out / "ce.jsonl"), "--hf-model", hf,
                         "--limit", "2"]) == 0
    assert (out / "ce.jsonl").read_text(encoding="utf-8") == ce_lines
    assert a4_gate.main(["replay", "--situations", situations, "--links", links, "--out", porte,
                         "--hf-model", hf, "--concurrency", "3"]) == 0
    assert Path(porte).read_text(encoding="utf-8") == porte_lines
    assert Path(porte + ".meta.json").read_text(encoding="utf-8") == porte_meta
