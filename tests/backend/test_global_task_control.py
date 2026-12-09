"""Tests for supreme-authority global task pause/resume control."""
from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select

from app import models as m
from app.core.config import Settings
from app.main import create_app
from app.services.global_task_control import is_globally_paused


def _make_app(tmp_path):
    settings = Settings(
        database_url=f"sqlite:///{(tmp_path / 'test.db').as_posix()}",
        media_root=tmp_path / "media",
        h3_demo_mode=True,
        seed_demo_data=False,
        seed_local_model_services=False,
    )
    app = create_app(settings)
    return app, settings


def _seed_tasks(session):
    project = m.Project(name="Test Project", status="script_approved")
    session.add(project)
    session.flush()

    script_rev = m.ScriptRevision(project_id=project.id, revision=1, raw_text="test", status="approved")
    session.add(script_rev)
    session.flush()

    shot1 = m.StoryboardShot(project_id=project.id, order=1, scene_title="S1", visual_prompt="Shot 1", duration_seconds=3.0)
    shot2 = m.StoryboardShot(project_id=project.id, order=2, scene_title="S2", visual_prompt="Shot 2", duration_seconds=3.0)
    session.add_all([shot1, shot2])
    session.flush()

    gjob_running = m.GenerationJob(
        project_id=project.id,
        shot_id=shot2.id,
        provider="comfyui_h3",
        provider_job_id="prompt-123",
        prompt="Shot 2 prompt",
        status="running",
    )
    gjob_completed = m.GenerationJob(
        project_id=project.id,
        shot_id=shot1.id,
        provider="comfyui_h3",
        prompt="Shot 1 prompt",
        status="generated",
    )
    session.add_all([gjob_running, gjob_completed])
    session.flush()

    vid1 = m.VideoRevision(
        project_id=project.id,
        shot_id=shot1.id,
        generation_job_id=gjob_completed.id,
        relative_path="videos/v1.mp4",
        revision=1,
    )
    session.add(vid1)
    session.flush()

    char = m.Character(slug="hero-test", display_name="Hero", status="active")
    session.add(char)
    session.flush()
    cver = m.CharacterVersion(character_id=char.id, version=1)
    session.add(cver)
    session.flush()

    run_active = m.StudioRun(
        project_id=project.id,
        status="running",
        nodes_json=[
            {"id": f"video:{shot1.id}", "kind": "video", "target_id": shot1.id, "status": "succeeded", "child_id": gjob_completed.id},
            {"id": f"video:{shot2.id}", "kind": "video", "target_id": shot2.id, "status": "running", "child_id": gjob_running.id},
        ],
    )
    run_rendering = m.StudioRun(
        project_id=project.id,
        status="rendering",
        nodes_json=[],
        result_json={"render_id": "ar_1", "automatic_final": {"status": "queued"}},
    )
    run_exception = m.StudioRun(
        project_id=project.id,
        status="exceptions",
        nodes_json=[
            {"id": f"video:{shot1.id}", "kind": "video", "target_id": shot1.id, "status": "exception", "child_id": "old_child", "error": "boom"},
        ],
    )
    run_cancelled = m.StudioRun(
        project_id=project.id,
        status="cancelled",
        nodes_json=[],
    )
    run_failed = m.StudioRun(
        project_id=project.id,
        status="failed",
        nodes_json=[
            {"id": f"video:{shot1.id}", "kind": "video", "target_id": shot1.id, "status": "failed", "child_id": "dead_child", "error": "err"},
        ],
    )
    session.add_all([run_active, run_rendering, run_exception, run_cancelled, run_failed])

    qr = m.QualityRender(
        source_video_id=vid1.id,
        status="queued",
        snapshot_json={},
    )
    pr = m.ProductionRun(project_id=project.id, script_revision_id=script_rev.id, status="running")
    cb = m.CharacterBatch(
        character_id=char.id,
        character_version_id=cver.id,
        kind="turnaround",
        status="running",
        paused=False,
        snapshot_json={},
    )
    sp = m.ScreenplayGenerationJob(
        idempotency_key="idem-global-test-1",
        request_sha256="a" * 64,
        project_name="SP Project",
        input_mode="prompt",
        creative_prompt="test prompt",
        status="running",
    )
    session.add_all([qr, pr, cb, sp])
    session.flush()

    feishu_ids = {}
    if hasattr(m, "FeishuGenerationBatch"):
        sync_rec = m.FeishuSyncRecord(
            feishu_app_token="app1",
            feishu_table_id="tbl1",
            feishu_record_id="rec1",
            product_name="P1",
            task_name="P1",
        )
        batch_active = m.FeishuGenerationBatch(status="running", total_items=2, completed_items=0, failed_items=0)
        batch_cancelled = m.FeishuGenerationBatch(status="cancelled", total_items=1, completed_items=0, failed_items=0)
        session.add_all([sync_rec, batch_active, batch_cancelled])
        session.flush()

        item_running = m.FeishuGenerationQueueItem(
            batch_id=batch_active.id,
            sync_record_id=sync_rec.id,
            feishu_record_id="rec1",
            product_name="P1",
            task_name="P1",
            script_index=1,
            script_column="脚本1",
            script_text="text",
            status="running",
            project_id=project.id,
            studio_run_id=run_active.id,
            order_index=1,
        )
        item_queued = m.FeishuGenerationQueueItem(
            batch_id=batch_active.id,
            sync_record_id=sync_rec.id,
            feishu_record_id="rec1",
            product_name="P1",
            task_name="P1",
            script_index=2,
            script_column="脚本2",
            script_text="text2",
            status="queued",
            order_index=2,
        )
        run_ghost_cancelled = m.StudioRun(project_id=project.id, status="paused", nodes_json=[])
        session.add(run_ghost_cancelled)
        session.flush()
        item_cancelled_ghost = m.FeishuGenerationQueueItem(
            batch_id=batch_cancelled.id,
            sync_record_id=sync_rec.id,
            feishu_record_id="rec1",
            product_name="P1",
            task_name="P1",
            script_index=3,
            script_column="脚本3",
            script_text="text3",
            status="cancelled",
            project_id=project.id,
            studio_run_id=run_ghost_cancelled.id,
            order_index=1,
        )
        session.add_all([item_running, item_queued, item_cancelled_ghost])
        session.flush()
        rep_queued = m.FeishuRepairItem(
            batch_id=batch_active.id,
            queue_item_id=item_running.id,
            project_id=project.id,
            status="queued",
        )
        feishu_svc = m.AIService(module="feishu_sync", name="Feishu Test", provider="feishu")
        session.add(feishu_svc)
        session.flush()
        sync_job = m.FeishuSyncJob(service_id=feishu_svc.id, status="analyzing", engine="antigravity")
        session.add_all([rep_queued, sync_job])
        session.flush()
        feishu_ids = {
            "batch_active": batch_active.id,
            "batch_cancelled": batch_cancelled.id,
            "item_running": item_running.id,
            "item_queued": item_queued.id,
            "rep_queued": rep_queued.id,
            "sync_job": sync_job.id,
            "run_ghost_cancelled": run_ghost_cancelled.id,
        }

    session.commit()
    return {
        "run_active": run_active.id,
        "run_rendering": run_rendering.id,
        "run_exception": run_exception.id,
        "run_cancelled": run_cancelled.id,
        "run_failed": run_failed.id,
        "gjob_running": gjob_running.id,
        "gjob_completed": gjob_completed.id,
        "qr": qr.id,
        "pr": pr.id,
        "cb": cb.id,
        "sp": sp.id,
        "feishu": feishu_ids,
    }


def test_global_pause_and_resume_all_states(tmp_path):
    app, settings = _make_app(tmp_path)
    with TestClient(app) as client:
        with app.state.session_factory() as session:
            ids = _seed_tasks(session)

        # Initial status
        r0 = client.get("/api/system/tasks/control")
        assert r0.status_code == 200
        d0 = r0.json()
        assert d0["paused"] is False
        assert d0["counts"]["active"] >= 4
        assert is_globally_paused(settings) is False

        # Supreme pause-all
        r1 = client.post("/api/system/tasks/pause-all", json={"reason": "manual_stop"})
        assert r1.status_code == 200
        d1 = r1.json()
        assert d1["paused"] is True
        assert d1["total_affected"] >= 8
        assert is_globally_paused(settings) is True

        # Idempotent second pause-all must preserve original snapshot
        r1b = client.post("/api/system/tasks/pause-all", json={})
        assert r1b.status_code == 200
        assert r1b.json()["paused"] is True

        with app.state.session_factory() as session:
            assert session.get(m.StudioRun, ids["run_active"]).status == "paused"
            assert session.get(m.StudioRun, ids["run_rendering"]).status == "paused"
            assert session.get(m.StudioRun, ids["run_exception"]).status == "paused"
            # Historical cancelled & completed remain untouched
            assert session.get(m.StudioRun, ids["run_cancelled"]).status == "cancelled"
            assert session.get(m.GenerationJob, ids["gjob_running"]).status == "paused"
            assert session.get(m.GenerationJob, ids["gjob_completed"]).status == "generated"
            assert session.get(m.QualityRender, ids["qr"]).status == "paused"
            assert session.get(m.ProductionRun, ids["pr"]).status == "paused"
            cb = session.get(m.CharacterBatch, ids["cb"])
            assert cb.paused is True and cb.status == "paused"
            assert session.get(m.ScreenplayGenerationJob, ids["sp"]).status == "paused"
            if ids["feishu"]:
                assert session.get(m.FeishuGenerationBatch, ids["feishu"]["batch_active"]).status == "paused"
                assert session.get(m.FeishuGenerationBatch, ids["feishu"]["batch_cancelled"]).status == "cancelled"
                assert session.get(m.FeishuGenerationQueueItem, ids["feishu"]["item_running"]).status == "paused"
                assert session.get(m.FeishuGenerationQueueItem, ids["feishu"]["item_queued"]).status == "paused"
                assert session.get(m.FeishuRepairItem, ids["feishu"]["rep_queued"]).status == "paused"
                # Local Feishu sync jobs must NOT be paused by global GPU pause
                assert session.get(m.FeishuSyncJob, ids["feishu"]["sync_job"]).status == "analyzing"

        # Supreme resume-all (default: preserve failed/cancelled history, restore paused + exceptions)
        r2 = client.post("/api/system/tasks/resume-all", json={"include_failed": False})
        assert r2.status_code == 200
        d2 = r2.json()
        assert d2["paused"] is False
        assert d2["total_affected"] >= (11 if ids["feishu"] else 7)
        assert is_globally_paused(settings) is False

        with app.state.session_factory() as session:
            run_active = session.get(m.StudioRun, ids["run_active"])
            assert run_active.status == "queued"
            # Shot 1 stayed succeeded; interrupted Shot 2 cleanly reset to pending and dead job cancelled
            assert run_active.nodes_json[0]["status"] == "succeeded"
            assert run_active.nodes_json[1]["status"] == "pending"
            assert run_active.nodes_json[1]["child_id"] is None
            assert session.get(m.GenerationJob, ids["gjob_running"]).status == "cancelled"

            assert session.get(m.StudioRun, ids["run_rendering"]).status == "rendering"
            run_exc = session.get(m.StudioRun, ids["run_exception"])
            assert run_exc.status == "queued"
            assert run_exc.nodes_json[0]["status"] == "pending"

            # Cancelled & failed remain untouched when include_failed=False
            assert session.get(m.StudioRun, ids["run_cancelled"]).status == "cancelled"
            assert session.get(m.StudioRun, ids["run_failed"]).status == "failed"

            assert session.get(m.QualityRender, ids["qr"]).status == "queued"
            assert session.get(m.ProductionRun, ids["pr"]).status == "running"
            cb = session.get(m.CharacterBatch, ids["cb"])
            assert cb.paused is False and cb.status == "running"
            assert session.get(m.ScreenplayGenerationJob, ids["sp"]).status == "queued"

            if ids["feishu"]:
                assert session.get(m.FeishuGenerationBatch, ids["feishu"]["batch_active"]).status == "running"
                assert session.get(m.FeishuGenerationBatch, ids["feishu"]["batch_cancelled"]).status == "cancelled"
                assert session.get(m.FeishuGenerationQueueItem, ids["feishu"]["item_running"]).status == "running"
                assert session.get(m.FeishuGenerationQueueItem, ids["feishu"]["item_queued"]).status == "queued"
                assert session.get(m.FeishuRepairItem, ids["feishu"]["rep_queued"]).status == "queued"
                assert session.get(m.FeishuSyncJob, ids["feishu"]["sync_job"]).status == "analyzing"
                assert session.get(m.StudioRun, ids["feishu"]["run_ghost_cancelled"]).status == "paused"

        # Optional include_failed=True also revives failed StudioRuns while keeping cancelled untouched
        r3 = client.post("/api/system/tasks/resume-all", json={"include_failed": True})
        assert r3.status_code == 200
        with app.state.session_factory() as session:
            run_f = session.get(m.StudioRun, ids["run_failed"])
            assert run_f.status == "queued"
            assert run_f.nodes_json[0]["status"] == "pending"
            assert session.get(m.StudioRun, ids["run_cancelled"]).status == "cancelled"


def test_enqueue_new_feishu_batch_releases_gate_without_resuming_paused_batches(tmp_path):
    app, settings = _make_app(tmp_path)
    with TestClient(app) as client:
        if not hasattr(m, "FeishuGenerationBatch"):
            return
        with app.state.session_factory() as session:
            rec = m.FeishuSyncRecord(
                feishu_app_token="app_new",
                feishu_table_id="tbl_new",
                feishu_record_id="rec_new",
                product_name="NewProd",
                task_name="NewProd",
                scripts_json=[{"index": 1, "column": "脚本1", "text": "镜头1（0-3秒）\n- 画面内容：测试产品展示"}],
            )
            old_batch = m.FeishuGenerationBatch(status="running", total_items=1, completed_items=0, failed_items=0)
            session.add_all([rec, old_batch])
            session.flush()
            old_item = m.FeishuGenerationQueueItem(
                batch_id=old_batch.id,
                sync_record_id=rec.id,
                feishu_record_id="rec_new",
                product_name="OldProd",
                task_name="OldProd",
                script_index=1,
                script_column="脚本1",
                script_text="old",
                status="running",
                order_index=1,
            )
            session.add(old_item)
            session.commit()
            rec_id, old_batch_id, old_item_id = rec.id, old_batch.id, old_item.id

        # 1. Global pause freezes old batch
        rp = client.post("/api/system/tasks/pause-all", json={})
        assert rp.status_code == 200 and rp.json()["paused"] is True
        assert is_globally_paused(settings) is True

        # 2. Enqueueing a new Feishu generation batch lifts the global worker gate
        #    while keeping the old paused batch paused!
        rg = client.post(
            "/api/feishu/generate",
            json={
                "selections": [{"sync_record_id": rec_id, "script_index": 1}],
                "include_already_generated": True,
                "refresh_from_feishu": False,
            },
        )
        assert rg.status_code == 201
        new_batch_id = rg.json()["id"]
        assert is_globally_paused(settings) is False

        with app.state.session_factory() as session:
            assert session.get(m.FeishuGenerationBatch, old_batch_id).status == "paused"
            assert session.get(m.FeishuGenerationQueueItem, old_item_id).status == "paused"
            assert session.get(m.FeishuGenerationBatch, new_batch_id).status == "queued"

        # 3. Later clicking resume-all still resumes the previously paused old batch!
        rr = client.post("/api/system/tasks/resume-all", json={})
        assert rr.status_code == 200
        with app.state.session_factory() as session:
            assert session.get(m.FeishuGenerationBatch, old_batch_id).status == "running"
