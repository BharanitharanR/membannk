from membannk import app

def test_topic_key():
    assert app._topic_key("Krishna Math Progress!") == "krishna-math-progress"
    assert app._topic_key("  Spaces  ") == "spaces"

def test_chunk_id_deterministic():
    assert app._chunk_id("doc", "hello   world") == app._chunk_id("doc", "hello world")
    assert app._chunk_id("doc", "hello world") != app._chunk_id("doc", "hello there")

def test_clamp():
    assert app._clamp(999, 1, 20, 3) == 20
    assert app._clamp(0, 1, 20, 3) == 1
    assert app._clamp("x", 1, 20, 3) == 3

def test_checkpoint_roundtrip_and_delete():
    app.save_checkpoint("Test Topic", "summary one", ["d1"], [], ["next"], "test")
    app.save_checkpoint("Test Topic", "summary two", [], [], [], "test")
    topics = app.list_checkpoint_topics()
    assert any(t["topic"] == "Test Topic" and t["n"] == 2 for t in topics)
    out = app.resume_context("Test Topic")
    assert "summary two" in out
    assert app.delete_topic("Test Topic") == 2
    assert app.delete_topic("Test Topic") == 0

class FakeEmb:
    def __init__(self, rows): self.rows = list(rows); self.deleted = []
    def count(self): return len(self.rows)
    def search(self, q, limit=None, parameters=None): return self.rows[:limit] if limit else self.rows
    def delete(self, ids):
        self.deleted.extend(ids)
        self.rows = [r for r in self.rows if r["id"] not in set(ids)]
    def save(self, path): pass

def test_cleanup_dedup_and_orphans():
    app.save_checkpoint("Keep Me", "live checkpoint", [], [], [], "test")
    import sqlite3, contextlib
    with contextlib.closing(app._ctx_conn()) as conn:
        live_id = conn.execute("SELECT MAX(id) FROM contexts").fetchone()[0]
    emb = FakeEmb([
        {"id": "doc#aaa", "text": "same text"},
        {"id": "doc#bbb", "text": "same   text"},
        {"id": "doc#ccc", "text": "different"},
        {"id": f"ctx#{live_id}", "text": "Keep Me. live checkpoint"},
        {"id": "ctx#999999", "text": "orphan"},
    ])
    r = app.cleanup_kb(emb)
    assert r["duplicates_removed"] == 1
    assert r["orphans_removed"] == 1
    assert r["kept"] == 3
    app.delete_topic("Keep Me")

def test_gate_rejects_secret():
    decision, payload = app.gate_save(
        "T", "x" * 60 + " sk-1234567890abcdefghij", ["d"], [], ["n"], "test")
    assert decision == "reject"

def test_gate_elicits_missing_fields_and_submit():
    decision, payload = app.gate_save("Gate Topic", "short", None, None, None, "test")
    assert decision == "elicit"
    assert payload["status"] == "elicitation_required"
    assert payload["a2ui"]["components"]
    assert "summary" in payload["answer_schema"]["required"]
    r = app.submit_elicited(payload["elicitation_id"], {
        "summary": "A sufficiently detailed summary of where the gate topic stands now.",
        "decisions": "Use the cause gate",
        "next_steps": "Ship the prototype",
    })
    assert r["topic"] == "Gate Topic"
    app.delete_topic("Gate Topic")

def test_cause_status_shape():
    st = app.cause_status()
    assert st["gate"] in ("on", "off")
    assert "top_topics" in st and "pending_elicitations" in st

class _FakeEmb:
    def __init__(self, path=None, content=None):
        self.rows = []
    def count(self):
        return len(self.rows)
    def search(self, q, limit):
        return list(self.rows)
    def save(self, path):
        pass
    def upsert(self, docs):
        for d in docs:
            self.rows = [r for r in self.rows if r["id"] != d["id"]] + [d]
    def delete(self, ids):
        self.rows = [r for r in self.rows if r["id"] not in ids]

def test_nuke_requires_exact_phrase():
    import pytest
    with pytest.raises(ValueError):
        app.nuke_all("yes please")

def test_nuke_wipes_everything_with_backup(monkeypatch):
    app.save_checkpoint("Nuke Topic", "A checkpoint that will be nuked in the test run.",
                        ["d"], [], ["n"], "test")
    fake = _FakeEmb(); fake.rows = [{"id": "doc#x", "text": "hello"}]
    app.shared_state["embeddings"] = fake
    monkeypatch.setattr(app, "_new_embeddings", lambda: _FakeEmb())
    r = app.nuke_all("NUKE MEMBANNK")
    assert r["checkpoints_deleted"] >= 1
    assert r["backup_path"] and app.os.path.exists(r["backup_path"])
    assert app.list_checkpoint_topics(5) == []
    assert app.shared_state["embeddings"].count() == 0


def test_heal_reindexes_orphaned_checkpoint():
    app.save_checkpoint("Heal Topic", "A checkpoint orphaned from the index by drift.",
                        ["d"], [], ["n"], "test")
    fake = _FakeEmb()
    fake.rows = [{"id": "ctx#999999", "text": "orphan entry"}]
    app.shared_state["embeddings"] = fake
    r = app.heal_kb()
    assert r["checkpoints_reindexed"] >= 1
    assert r["orphans_removed"] == 1
    assert any(row["id"].startswith("ctx#") and "Heal Topic" in row["text"]
               for row in fake.rows)
    app.delete_topic("Heal Topic")
