"""Phase 1.4 tests: Email/WhatsApp drafts, contact ambiguity, bound confirmations, productivity, Hinglish intents."""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

from korusuke.comms.engine import CommunicationEngine
from korusuke.comms.models import DraftStatus
from korusuke.comms.providers import (
    ClickToChatWhatsAppProvider,
    GmailOAuthProviderInterface,
    OfflineEmailDraftProvider,
    OfficialMessagingProviderInterface,
)
from korusuke.config import ConfigManager
from korusuke.controller import RobotController
from korusuke.intents import OfflineIntentEngine
from korusuke.memory import MemoryManager
from korusuke.models import Emotion
from korusuke.productivity import ProductivityEngine, parse_task_deadline


# --- Email & WhatsApp Drafts, Contact Ambiguity, Providers ---

def test_email_and_whatsapp_drafts_ambiguity_and_providers() -> None:
    opened_urls: list[str] = []
    mem = MemoryManager(":memory:")
    email_prov = OfflineEmailDraftProvider(real_send_enabled=False, url_opener=lambda u: (opened_urls.append(u), True)[1])
    wa_prov = ClickToChatWhatsAppProvider(url_opener=lambda u: (opened_urls.append(u), True)[1])
    comms = CommunicationEngine(memory=mem, email_provider=email_prov, whatsapp_provider=wa_prov)

    try:
        # Invalid email/phone rejected.
        assert comms.add_contact("Bad", email="not-an-email")[0] is False
        assert comms.add_contact("Bad", phone="123")[0] is False

        # Valid contacts.
        assert comms.add_contact("Dr. Sharma", role="professor", email="sharma@uni.edu")[0] is True
        assert comms.add_contact("Rahul Verma", phone="9876543210")[0] is True
        assert comms.add_contact("Rahul Kumar", phone="9123456789")[0] is True

        # Ambiguous contact triggers clarification instead of guessing.
        ok_amb, msg_amb, d_amb = comms.compose_whatsapp_draft("Rahul", "main late aaunga")
        assert not ok_amb and d_amb is None and "Multiple whatsapp contacts" in msg_amb

        # Unambiguous role resolution for email.
        ok_em, _, draft_em = comms.compose_email_draft("professor", "my project")
        assert ok_em and draft_em is not None and draft_em.recipient_address == "sharma@uni.edu"

        # Tone rewrite updates draft body.
        ok_tone, _, draft_prof = comms.rewrite_active_draft("professional")
        assert ok_tone and draft_prof is not None and "Warm regards" in draft_prof.body

        # Real send disabled by default even after confirmation.
        ok_req, _, conf_send = comms.request_confirmation(draft_prof.id, action="send")
        assert ok_req and conf_send is not None
        ok_sent, msg_sent = comms.confirm_and_execute(conf_send.id, draft_prof.id)
        assert not ok_sent and "disabled by default" in msg_sent.lower()

        # Explicit confirmation opens mailto: draft for manual sending.
        ok_req2, _, conf_open = comms.request_confirmation(draft_prof.id, action="open")
        assert ok_req2 and conf_open is not None
        ok_open, _ = comms.confirm_and_execute(conf_open.id, draft_prof.id)
        assert ok_open and opened_urls[-1].startswith("mailto:sharma%40uni.edu")

        # WhatsApp unambiguous contact creates wa.me click-to-chat URL.
        ok_wa, _, draft_wa = comms.compose_whatsapp_draft("Rahul Verma", "main late aaunga")
        assert ok_wa and draft_wa is not None and draft_wa.recipient_address == "919876543210"
        _, _, wa_conf = comms.request_confirmation(draft_wa.id, action="open")
        assert wa_conf is not None
        ok_wa_open, _ = comms.confirm_and_execute(wa_conf.id, draft_wa.id)
        assert ok_wa_open and opened_urls[-1].startswith("https://wa.me/919876543210?text=")

        # Optional/future provider interfaces honestly report unconfigured.
        gmail = GmailOAuthProviderInterface(token_path="nonexistent_token.json")
        assert gmail.is_configured() is False
        assert "not configured" in gmail.status_message().lower()
        official = OfficialMessagingProviderInterface()
        assert official.is_configured() is False
    finally:
        mem.close()


# --- Confirmation Expiry, Tamper Binding, Duplicate Delivery & Emergency Stop ---

def test_confirmation_expiry_binding_dedup_and_estop() -> None:
    fake_now = [100.0]
    estop = [False]
    opened: list[str] = []
    mem = MemoryManager(":memory:")
    wa_prov = ClickToChatWhatsAppProvider(url_opener=lambda u: (opened.append(u), True)[1])
    comms = CommunicationEngine(
        memory=mem,
        whatsapp_provider=wa_prov,
        confirmation_ttl_seconds=60.0,
        clock=lambda: fake_now[0],
        emergency_check=lambda: estop[0],
    )
    try:
        comms.add_contact("Aman", phone="9876500000")
        _, _, draft = comms.compose_whatsapp_draft("Aman", "On my way")
        assert draft is not None

        # 1. Expired confirmation rejected.
        _, _, c_exp = comms.request_confirmation(draft.id, action="open")
        assert c_exp is not None
        fake_now[0] = 200.0
        ok_exp, msg_exp = comms.confirm_and_execute(c_exp.id, draft.id)
        assert not ok_exp and "expired" in msg_exp.lower()

        # 2. Editing draft after confirmation invalidates binding.
        _, _, c_tamper = comms.request_confirmation(draft.id, action="open")
        assert c_tamper is not None
        comms.edit_draft(draft.id, body="Changed message!")
        ok_t, msg_t = comms.confirm_and_execute(c_tamper.id, draft.id)
        assert not ok_t and ("modified" in msg_t.lower() or "expired" in msg_t.lower())

        # 3. Valid confirm works ONCE; duplicate delivery blocked.
        _, _, c_ok = comms.request_confirmation(draft.id, action="open")
        assert c_ok is not None
        assert comms.confirm_and_execute(c_ok.id, draft.id)[0] is True
        _, _, c_dup = comms.request_confirmation(draft.id, action="open")
        assert c_dup is not None
        ok_dup, msg_dup = comms.confirm_and_execute(c_dup.id, draft.id)
        assert not ok_dup and "duplicate" in msg_dup.lower()
        assert len(opened) == 1

        # 4. Emergency stop blocks communication confirmations.
        estop[0] = True
        assert not comms.request_confirmation(draft.id, action="open")[0]

        # 5. Cancel draft marks cancelled.
        estop[0] = False
        _, _, d2 = comms.compose_whatsapp_draft("Aman", "Second draft")
        assert d2 is not None
        assert comms.cancel_active_draft(d2.id)[0] is True
        assert mem.get_draft(d2.id).status == DraftStatus.CANCELLED  # type: ignore[union-attr]
    finally:
        mem.close()


# --- Failure Recovery when Mail/Browser Opener Fails ---

def test_failure_recovery_when_client_unavailable() -> None:
    mem = MemoryManager(":memory:")

    def broken_opener(url: str) -> bool:
        raise RuntimeError("No mail app installed")

    comms = CommunicationEngine(memory=mem, email_provider=OfflineEmailDraftProvider(url_opener=broken_opener))
    try:
        _, _, draft = comms.compose_email_draft("prof@uni.edu", "status update")
        assert draft is not None
        _, _, conf = comms.request_confirmation(draft.id, action="open")
        assert conf is not None
        ok, msg = comms.confirm_and_execute(conf.id, draft.id)
        assert not ok and "saved locally" in msg.lower()
        assert mem.get_draft(draft.id) is not None  # draft preserved!
    finally:
        mem.close()


# --- Productivity Persistence, Deadlines, Briefing & Study Timer ---

def test_productivity_tasks_notes_briefing_and_study_timer(tmp_path: Path) -> None:
    now = datetime(2026, 12, 21, 10, 0, 0)
    t1, d1, p1 = parse_task_deadline("DBMS revision urgent today", now=now)
    assert t1 == "DBMS revision" and d1 == "2026-12-21T23:59:00" and p1 == "high"
    t2, d2, p2 = parse_task_deadline("Submit lab kal", now=now)
    assert t2 == "Submit lab" and d2 == "2026-12-22T23:59:00" and p2 == "medium"
    _, d3, _ = parse_task_deadline("Demo prep 2026-12-30", now=now)
    assert d3 == "2026-12-30T23:59:00"

    db_path = tmp_path / "prod.db"
    fake_clock = [0.0]
    mem1 = MemoryManager(db_path)
    prod1 = ProductivityEngine(mem1, clock=lambda: fake_clock[0])
    task = prod1.add_task("DBMS revision urgent today", now=now)
    mem1.add_reminder("Buy notebook", due_at="2026-12-21T18:00:00")
    note, redacted = prod1.add_note("WiFi", "password=secretpass")
    assert redacted is True and "secretpass" not in note.content
    mem1.close()

    # Reopen DB to confirm persistence.
    mem2 = MemoryManager(db_path)
    try:
        prod2 = ProductivityEngine(mem2, clock=lambda: fake_clock[0])
        assert len(prod2.list_tasks()) == 1
        briefing = prod2.daily_briefing(now=now)
        assert "DBMS revision" in briefing and "Buy notebook" in briefing and "Good morning" in briefing

        # Study timer lifecycle.
        prod2.study_timer.start(1, "DBMS")
        assert prod2.study_timer.snapshot() is not None
        fake_clock[0] = 20.0
        assert prod2.study_timer.pause()[0] is True
        fake_clock[0] = 50.0  # paused -> time doesn't advance
        assert prod2.study_timer.check_completed() is None
        assert prod2.study_timer.resume()[0] is True
        fake_clock[0] = 95.0
        done_msg = prod2.study_timer.check_completed()
        assert done_msg is not None and "complete" in done_msg.lower()

        assert prod2.complete_task(task.id) is True
        assert prod2.list_tasks() == []
    finally:
        mem2.close()


# --- English & Hinglish Intents + Controller Integration ---

def test_phase1_4_intents_and_controller_integration(tmp_path: Path) -> None:
    ie = OfflineIntentEngine(approved_apps=["calculator"])
    assert ie.match("Compose an email to my professor about my project.").intent == "compose_email"  # type: ignore[union-attr]
    assert ie.match("Rahul ko message likho ki main late aaunga.").intent == "compose_whatsapp"  # type: ignore[union-attr]
    assert ie.match("Make this email more professional.").intent == "rewrite_draft"  # type: ignore[union-attr]
    assert ie.match("Read my email draft.").intent == "read_draft"  # type: ignore[union-attr]
    assert ie.match("Cancel this message.").intent == "cancel_draft"  # type: ignore[union-attr]
    assert ie.match("Add DBMS revision to my tasks.").intent == "todo_add"  # type: ignore[union-attr]
    assert ie.match("What do I have to do today?").intent == "daily_agenda"  # type: ignore[union-attr]
    assert ie.match("Start a 45-minute study session.").intent == "study_start"  # type: ignore[union-attr]
    assert ie.match("Show my pending tasks.").intent == "todo_list"  # type: ignore[union-attr]

    cm = ConfigManager(config_path=tmp_path / "settings.yaml", project_root=tmp_path)
    cm.config.memory.db_path = ":memory:"
    ctrl = RobotController(cm, start_worker=False)
    try:
        r_add = ctrl.handle_input_sync("Add DBMS revision to my tasks.")
        assert r_add.emotion == Emotion.HAPPY and "DBMS revision" in r_add.reply

        r_list = ctrl.handle_input_sync("Show my pending tasks.")
        assert "DBMS revision" in r_list.reply

        r_st = ctrl.handle_input_sync("Start a 45-minute study session.")
        assert "45-minute" in r_st.reply and ctrl.status_snapshot["study"] != ""

        r_c = ctrl.handle_input_sync("/contact add name=Rahul phone=9876543210")
        assert "Saved contact" in r_c.reply

        r_wa = ctrl.handle_input_sync("Rahul ko message likho ki main late aaunga.")
        assert "WHATSAPP" in r_wa.reply and "main late aaunga" in r_wa.reply.lower()

        r_cancel = ctrl.handle_input_sync("Cancel this message.")
        assert "Cancelled" in r_cancel.reply
    finally:
        ctrl.close()
