from types import SimpleNamespace
import unittest
from unittest.mock import patch

from server import provisional_app as p
from server.app import load_ood_component


class PublicProvisionalTests(unittest.TestCase):
    def config(self):
        return {
            "SPEECHSENSE_RELEASE_PROFILE": p.PROFILE,
            "RAILWAY_SERVICE_NAME": "server",
            "RAILWAY_PRIVATE_DOMAIN": "server.railway.internal",
            "SPEECHSENSE_ASR_ONLY_ENABLED": "0",
            "SPEECHSENSE_ASR_BACKEND": "ct2-int8",
            "SPEECHSENSE_ASR_DIR": "/models/whisper-ct2",
            "SPEECHSENSE_ASR_MANIFEST_SHA256": "a" * 64,
            "SPEECHSENSE_ASR_SOURCE_MANIFEST_SHA256": "b" * 64,
            "SPEECHSENSE_OOD_FORMAT": "portable-v1",
            "SPEECHSENSE_OOD_PATH": p.ROOT + "/ood-char-c8.json",
            "SPEECHSENSE_OOD_SHA256": p.OOD_SHA,
            "SPEECHSENSE_MODEL_DIR": p.ROOT + "/sentiment",
            "SPEECHSENSE_MODEL_VERSION": p.SENTIMENT_VERSION,
            "SPEECHSENSE_MODEL_MANIFEST_SHA256": p.SENTIMENT_MANIFEST,
        }

    def test_exact_private_railway_service(self):
        p.validate_profile(self.config())
        for variable, value in {
            "SPEECHSENSE_RELEASE_PROFILE": "",
            "RAILWAY_SERVICE_NAME": "speechsense-demo",
            "RAILWAY_PRIVATE_DOMAIN": "speechsense-demo.railway.internal",
            "RAILWAY_PUBLIC_DOMAIN": "public.example",
            "SPEECHSENSE_BACKEND_DEMO_MODE": "1",
            "SPEECHSENSE_ASR_ONLY_ENABLED": "1",
            "SPEECHSENSE_ASR_MANIFEST_SHA256": "",
            "SPEECHSENSE_MODEL_VERSION": "not-approved",
            "SPEECHSENSE_MODEL_MANIFEST_SHA256": "c" * 64,
            "SPEECHSENSE_OOD_SHA256": "c" * 64,
            "SPEECHSENSE_OOD_FORMAT": "legacy-pickle",
            "SPEECHSENSE_OOD_PATH": "/models/other.json",
        }.items():
            with self.subTest(variable=variable), self.assertRaises(ValueError):
                p.validate_profile(self.config() | {variable: value})

    def test_exact_ood_and_default_research_gate(self):
        reason = lambda _: None
        artifact = SimpleNamespace(production_eligible=False, policy="model_only",
                                   threshold=p.OOD_THRESHOLD, reason=reason)
        with patch.object(p.PortableOOD, "load", return_value=artifact) as loader:
            self.assertIs(p.load_provisional_ood("ood.json", p.OOD_SHA, "portable-v1"), reason)
            loader.assert_called_once_with("ood.json", p.OOD_SHA)
            with self.assertRaisesRegex(ValueError, "no production approval"):
                load_ood_component("ood.json", p.OOD_SHA, "portable-v1")
            with self.assertRaises(ValueError):
                p.load_provisional_ood("ood.json", "a" * 64, "portable-v1")
            with self.assertRaises(ValueError):
                p.load_provisional_ood("ood.json", p.OOD_SHA, "legacy-pickle")
            artifact.threshold = .5
            with self.assertRaises(ValueError):
                p.load_provisional_ood("ood.json", p.OOD_SHA, "portable-v1")

    def test_missing_models_refuse_startup(self):
        from fastapi.testclient import TestClient
        with patch.dict("os.environ", self.config(), clear=True), patch.object(p, "load_runtime", return_value=None):
            with self.assertRaisesRegex(RuntimeError, "failed all-model readiness"):
                with TestClient(p.create_provisional_app()):
                    pass

    def test_matching_runtime_is_labelled_and_ready(self):
        from fastapi.testclient import TestClient
        runtime = SimpleNamespace(asr=None, mood=None, model_version=p.SENTIMENT_VERSION,
                                  sentiment_artifact_sha=p.SENTIMENT_MANIFEST, ood_artifact_sha=p.OOD_SHA,
                                  ood_artifact_version="portable-v1-char-c8")
        def asr(_):
            return "sample"
        asr.loaded_identity = (p.ASR_VERSION, "a" * 64)
        with (patch.dict("os.environ", self.config(), clear=True),
              patch.object(p, "load_runtime", return_value=runtime),
              patch.object(p, "load_asr", return_value=asr)):
            with TestClient(p.create_provisional_app()) as client:
                ready = client.get("/ready")
                self.assertEqual(200, ready.status_code)
                self.assertEqual(p.PROFILE, ready.headers[p.HEADER])
                self.assertIs(ready.json()["asr_only_available"], False)

    def test_telegram_does_not_repeat_backend_profile_in_visible_output(self):
        from telegram_bot.bot import result_for_route
        result = {"status": "ood", "text": "код"}
        self.assertEqual(result_for_route(result, demo=False, profile=None),
                         result_for_route(result, demo=False, profile=p.PROFILE))
        self.assertNotIn("Предварительная версия анализа",
                         result_for_route(result, demo=False, profile=p.PROFILE))
        self.assertIn("📝 Текст: код", result_for_route(result, demo=False, profile=p.PROFILE))
        self.assertNotIn("Предварительная версия анализа",
                         result_for_route({"status": "timeout"}, demo=False, profile=p.PROFILE))

    def test_existing_voice_loop_and_count_guards_are_preserved(self):
        from server.demo_app import demo_voice_guard
        from server.voice_guard import guarded_voice_transcript
        self.assertIs(demo_voice_guard, guarded_voice_transcript)
        for text, expected in {
            "один два три четыре": "ood",
            "два три четыре четыре четыре четыре четыре четыре": "asr_error",
            "раз два раз два раз два раз два": "asr_error",
            "три раза обращалась в поддержку и каждый раз отвечали быстро": None,
        }.items():
            with self.subTest(text=text):
                self.assertEqual(expected, guarded_voice_transcript(text))

    def test_only_exact_coherent_private_image_paths(self):
        image = {"SPEECHSENSE_PROVISIONAL_ARTIFACT_ROOT": p.IMAGE_ROOT,
                 "SPEECHSENSE_MODEL_DIR": p.IMAGE_ROOT + "/sentiment",
                 "SPEECHSENSE_OOD_PATH": p.IMAGE_ROOT + "/ood-char-c8.json"}
        p.validate_profile(self.config() | image)
        for replacement in [
            {"SPEECHSENSE_PROVISIONAL_ARTIFACT_ROOT": "/app/arbitrary"},
            {"SPEECHSENSE_MODEL_DIR": p.ROOT + "/sentiment"},
            {"SPEECHSENSE_OOD_PATH": p.IMAGE_ROOT + "/../ood-char-c8.json"},
        ]:
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                p.validate_profile(self.config() | image | replacement)

    def test_stage_exact_service_and_disjoint_authenticated_marker(self):
        from fastapi.testclient import TestClient
        from server import provisional_stage as stage

        secret = "1" * 64
        cfg = stage.EXACT_SERVICE | {"SPEECHSENSE_DEMO_API_KEY": secret}
        stage.validate_staging(cfg)
        for override in [
            {"RAILWAY_SERVICE_ID": "other"},
            {"RAILWAY_SERVICE_NAME": "server"},
            {"RAILWAY_PUBLIC_DOMAIN": "example.invalid"},
            {"BOT_TOKEN": "unexpected"},
            {"SPEECHSENSE_ASR_MANIFEST_SHA256": "a" * 64},
        ]:
            with self.subTest(override=override), self.assertRaises(ValueError):
                stage.validate_staging(cfg | override)
        runtime = SimpleNamespace(asr=None, model_version=p.SENTIMENT_VERSION,
                                  sentiment_artifact_sha=p.SENTIMENT_MANIFEST, ood_artifact_sha=p.OOD_SHA,
                                  ood_artifact_version="portable-v1-char-c8")
        def asr(_):
            return "sample"
        asr.loaded_identity = (p.ASR_VERSION, stage.CT2_SHA)
        with (patch.dict("os.environ", cfg, clear=True),
              patch.object(stage, "verify_ct2") as verified,
              patch.object(p, "load_runtime", return_value=runtime),
              patch.object(p, "load_asr", return_value=asr)):
            with TestClient(stage.create_staging_app()) as client:
                self.assertEqual(200, client.get("/health").status_code)
                self.assertEqual(404, client.get("/ready").status_code)
                self.assertEqual(404, client.get("/metrics", headers={"X-SpeechSense-Demo-Key": secret}).status_code)
                reply = client.get("/ready", headers={"X-SpeechSense-Stage-Key": secret})
                self.assertEqual(200, reply.status_code)
                self.assertEqual(stage.STAGE_MODE, reply.headers[p.HEADER])
                self.assertNotEqual(p.PROFILE, reply.headers[p.HEADER])
            verified.assert_called_once()

    def test_existing_demo_command_compatibility_is_stage_only(self):
        from server import provisional_stage
        from server.stage_provisional_build import stage_compat_source

        self.assertIsNone(stage_compat_source("public"))
        source = stage_compat_source("staging")
        with self.assertRaises(ValueError):
            stage_compat_source("production")
        sentinel = object()
        with (patch.object(provisional_stage, "create_staging_app", return_value=sentinel) as factory,
              patch.object(p, "serve_app") as serve):
            exec(compile(source, "server/demo_verified_launcher.py", "exec"), {"__name__": "__main__"})
            factory.assert_called_once_with()
            serve.assert_called_once_with(sentinel)

    def test_public_upload_source_changes_only_exact_final_binding(self):
        from server.stage_provisional_build import public_app_source

        src = "def create_app():\n    return 'standard'\n\napp=create_app()\n"
        self.assertIn("return 'standard'", public_app_source(src))
        with self.assertRaises(ValueError):
            public_app_source(src.replace("app=create_app()", "other=create_app()"))
        with self.assertRaises(ValueError):
            public_app_source(src + "unexpected = True\n")

        # Existing Railway Uvicorn resolves exactly server.app:app;
        # use its real import resolver against the in-memory packaged binding.
        import importlib
        from uvicorn.importer import import_from_string
        from server import provisional_public_boot as boot
        marker = object()
        original_app = importlib.import_module("server.app")
        with patch.object(boot, "create_public_upload_app", return_value=marker) as start:
            scope = {"__name__": "server.app"}
            exec(compile(public_app_source(src), "server/app.py", "exec"), scope)
            with patch.object(original_app, "app", scope["app"]):
                self.assertIs(marker, import_from_string("server.app:app"))
            start.assert_called_once_with()

    def test_public_upload_validates_existing_asr_before_process_local_changes(self):
        import os
        from pathlib import Path
        from server import provisional_public_boot as boot

        config = boot.EXACT_PUBLIC | {"SPEECHSENSE_ASR_DIR": "/models/whisper-ct2"}
        self.assertEqual(Path("/models/whisper-ct2"), boot.validate_public_image(config, 10001))
        for changed in [
            {"RAILWAY_SERVICE_ID": "other"},
            {"RAILWAY_PRIVATE_DOMAIN": "speechsense-demo.railway.internal"},
            {"RAILWAY_PUBLIC_DOMAIN": "outside.invalid"},
            {"SPEECHSENSE_ASR_DIR": "/models/../outside"},
            {"SPEECHSENSE_ASR_ONLY_ENABLED": "0"},
            {"SPEECHSENSE_ASR_MANIFEST_SHA256": "a" * 64},
        ]:
            with self.subTest(changed=changed), self.assertRaises(ValueError):
                boot.validate_public_image(config | changed, 10001)
        with self.assertRaises(ValueError):
            boot.validate_public_image(config, 0)
        sentinel = object()
        with (patch.dict("os.environ", config, clear=True),
              patch("os.geteuid", return_value=10001),
              patch.object(Path, "read_text", return_value=boot.PUBLIC_COMPAT_MARKER),
              patch.object(Path, "resolve", autospec=True, side_effect=lambda path, **kwargs: path),
              patch("server.asr_cpu.verify_ct2") as verify,
              patch.object(p, "create_provisional_app", return_value=sentinel)):
            self.assertIs(sentinel, boot.create_public_upload_app())
            verify.assert_called_once_with(Path(config["SPEECHSENSE_ASR_DIR"]), boot.ASR_CT2_SHA, boot.ASR_SOURCE_SHA)
            self.assertEqual("0", os.environ["SPEECHSENSE_ASR_ONLY_ENABLED"])
            self.assertEqual(config["SPEECHSENSE_ASR_DIR"], os.environ["SPEECHSENSE_ASR_DIR"])
            self.assertEqual(p.IMAGE_ROOT + "/ood-char-c8.json", os.environ["SPEECHSENSE_OOD_PATH"])
