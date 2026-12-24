"""Small offline tests for the local user interface and form contract."""

from http.client import HTTPConnection
from pathlib import Path
from sqlite3 import DatabaseError
from threading import Thread
from types import SimpleNamespace
from unittest import TestCase
from unittest.mock import Mock, patch
from zipfile import BadZipFile

from ai_router.app import WalkServer, main, parse_request, report

FORM = b"start=Watlington&km=8&parking=any&max_ascent=300&prefer=offroad&prefer=woodland&prefer=viewpoint"


class FormTests(TestCase):
    def test_inputs(self):
        r = parse_request(
            FORM + b"&max_road_m=0&require=viewpoint&require=viewpoint&avoid=steps"
        )
        self.assertTrue(r.parking)
        self.assertEqual(r.max_road_m, 0)
        self.assertEqual(r.require, {"viewpoint": 2})
        self.assertEqual(r.prefer, ("offroad", "woodland", "viewpoint"))
        self.assertEqual(r.avoid, ("steps",))
        self.assertEqual(r.radius_km, 1.2)
        self.assertEqual(r.limit, 40)
        self.assertIsNone(
            parse_request(b"start=Watlington&kind=point-to-point&end=Pyrton").km
        )

    def test_invalid_or_oversized_inputs(self):
        for body in [
            b"",
            b"start=X&km=nan",
            b"start=X&km=99",
            b"start=X&kind=point-to-point",
            b"start=91,23&km=2",
            FORM + b"&start=Y",
            FORM + b"&require=unknown",
            FORM + b"&max_road_m=-1",
        ]:
            with self.subTest(body=body), self.assertRaises(ValueError):
                parse_request(body)

    def test_stop_count_bounds(self):
        r = parse_request(FORM + b"&require=viewpoint" * 5 + b"&require=bench" * 2)
        self.assertEqual(r.require, {"viewpoint": 5, "bench": 2})
        with self.assertRaisesRegex(ValueError, "five stops"):
            parse_request(FORM + b"&require=viewpoint" * 6)

    @patch("ai_router.app.connect")
    def test_same_location(self, connect):
        planner = Mock()
        with self.assertRaisesRegex(ValueError, "circular walk"):
            report(planner, b"start=51.64,-1&kind=point-to-point&end=51.640,-1.00")
        planner.plan.assert_not_called()
        planner.plan.return_value = SimpleNamespace(walks=[], rejections={}, searched=0)
        with self.assertRaisesRegex(ValueError, "No route found"):
            report(
                planner,
                b"start=51.64,-1&kind=point-to-point&end=51.640,-1.00&parking=any",
            )
        planner.plan.assert_called_once()

    @patch("ai_router.app.Path.is_file", return_value=True)
    @patch("ai_router.app.place_names", return_value=[])
    @patch("ai_router.app.Planner")
    def test_launch_errors(self, planner, names, exists):
        planner.side_effect = BadZipFile("unreadable")
        with self.assertRaisesRegex(SystemExit, "terrain.zip"):
            main()
        names.side_effect = DatabaseError("unreadable")
        with self.assertRaisesRegex(SystemExit, "county.sqlite"):
            main()

    def test_guidance(self):
        planner = Mock()
        planner.plan.return_value = SimpleNamespace(
            walks=[], rejections={"max_road_m": 3}, searched=3, alternatives={}
        )
        with self.assertRaisesRegex(ValueError, "continuous road walking"):
            report(planner, FORM)

    @patch("ai_router.app.connect")
    def test_long_open_walk_stopped_before_graph_build(self, connect):
        planner = Mock()
        with self.assertRaisesRegex(ValueError, "8.5 km"):
            report(planner, b"start=51.64,-1&kind=point-to-point&end=51.8,-1.1")
        planner.plan.assert_not_called()


class ServerTests(TestCase):
    def setUp(self):
        self.planner = Mock()
        self.server = WalkServer(self.planner, ["A <B>"])
        self.addCleanup(self.server.server_close)
        worker = Thread(target=self.server.serve_forever, args=(0.02,), daemon=True)
        worker.start()
        self.addCleanup(self.server.shutdown)
        self.headers = {
            "Origin": "http://" + self.server.host,
            "Content-Type": "application/x-www-form-urlencoded",
        }

    def call(self, method="POST", path="/plan", body=FORM, **headers):
        conn = HTTPConnection(self.server.host, timeout=2)
        self.addCleanup(conn.close)
        conn.request(method, path, body, headers={**self.headers, **headers})
        r = conn.getresponse()
        return r.status, r.read()

    def test_local_form(self):
        status, body = self.call("GET", "/", None)
        self.assertEqual(status, 200)
        self.assertIn(b"A &lt;B&gt;", body)
        self.assertNotIn(b"@@PLACES@@", body)
        self.assertEqual(self.call("GET", "/foo", None)[0], 404)
        self.assertEqual(self.call(Origin="https://example.org")[0], 403)
        self.assertEqual(self.call(Host="localhost")[0], 403)
        self.assertEqual(self.call(body=b"a" * 9000)[0], 400)
        self.planner.plan.assert_not_called()

    def test_bad_data_responses(self):
        for failure in (BadZipFile(), DatabaseError()):
            self.planner.plan.side_effect = failure
            code, body = self.call()
            self.assertEqual(code, 500)
            self.assertIn(b"prepare", body)

    def test_retry_options(self):
        self.planner.plan.return_value = SimpleNamespace(
            walks=[],
            rejections={"max_road_m": 1},
            searched=1,
            alternatives={"max_road_m": 612},
        )
        code, body = self.call()
        self.assertEqual(code, 422)
        self.assertIn(b'"alternatives": {"max_road_m": 612}', body)

    def test_result_cleanup_and_recovery(self):
        paths = []

        def export(folder):
            path = Path(folder) / "walks.html"
            paths.append(path)
            path.write_text("<html>walk</html>")
            return path

        self.planner.plan.return_value = SimpleNamespace(walks=[1], export=export)
        with self.server.busy:
            self.assertEqual(self.call()[0], 409)
        self.assertEqual(self.call(body=b"start=X")[0], 422)
        self.assertEqual(self.call(), (200, b"<html>walk</html>"))
        self.assertFalse(paths[0].exists())
