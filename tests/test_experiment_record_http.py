"""A downloaded run stays readable without its original session or journal."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

from platform_core.risk_control.dnn_mpc import model, mpc
from platform_core.risk_control.session import Session
from web_backend.services.experiment_records import RecordStore, routes


class RecordHttpTests(unittest.TestCase):
    def setUp(self):
        app = FastAPI()
        app.include_router(routes(RecordStore()))
        self.client = TestClient(app)
        self.addCleanup(self.client.close)
        self.path = "/api/cstr/records/dnn"
        with TemporaryDirectory() as folder:
            session = Session(Path(folder), model.load(), mpc.Settings(), auto_start=False)
            try:
                self.report = session.export()
            finally:
                session.close()

    def test_reopen_without_source_and_release_only_one_reader(self):
        content = json.dumps(self.report, ensure_ascii=False).encode("utf-8-sig")
        opened = self.client.post(self.path, content=content)
        self.assertEqual(opened.status_code, 200, opened.text)
        handle = opened.json()
        self.assertEqual((handle["first"], handle["last"], handle["count"]), (0, 0, 1))
        other = self.client.post(self.path, json=self.report).json()
        self.assertNotEqual(handle["id"], other["id"])
        url = self.path + "/" + handle["id"]
        selected = self.client.get(url + "/frame?at=0")
        self.assertEqual(selected.status_code, 200, selected.text)
        row = next(row for row in self.report["records"] if row["kind"] == "sample")
        frame = selected.json()
        self.assertEqual((frame["seq"], frame["process"]["T"], frame["process"]["flow"]), (0, row["T"], row["Qc"]))
        self.assertEqual(frame["charts"][0]["rows"][0][1], row["T"])
        self.assertEqual(self.client.get(url.replace("/dnn/", "/healing/") + "/frame").status_code, 404)
        self.assertEqual(self.client.delete(url).status_code, 204)
        self.assertEqual(self.client.get(url + "/frame").status_code, 404)
        self.assertEqual(self.client.get(self.path + "/" + other["id"] + "/frame").status_code, 200)

    def test_invalid_or_wrong_module_file_is_rejected_at_open(self):
        for path, data in ((self.path, b"{"), (self.path, b"[]"),
                           ("/api/cstr/records/fdi_measurement", json.dumps(self.report).encode())):
            with self.subTest(path=path, size=len(data)):
                response = self.client.post(path, content=data)
                self.assertEqual(response.status_code, 400, response.text)
                self.assertTrue(response.json()["detail"])
